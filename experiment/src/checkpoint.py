# src/checkpoint.py
"""训练断点管理模块: 周期性保存/恢复仿真器全量状态快照.

设计（自包含代际快照）:
  - 落盘位置: <result_dir>/checkpoint/
        gen_<idx>/                     单一"代"目录, 自包含以下三者
          checkpoint.pt                本代唯一快照文件 (torch.save dict, 原子覆盖写)
          inflight/                    在途 MODEL_ARRIVE 事件的内存模型 state_dict
          mailbox/                     各客户端信箱当前被引用的邻居模型 .pt (随快照物化)
      - 每次保存写入一个递增的 gen_<idx>/ 目录; 仅保留最近 keep_generations 代
        (默认 2), 超出窗口的最旧代整体回收 (shutil.rmtree), 磁盘占用有界.
      - 关键改进: 信箱模型 .pt 不再只保存"路径元数据", 而是随快照**复制/硬链**进
        本代 mailbox/ 子目录, 使断点不再依赖易变的 cache/mailbox_<uuid>/ 存活文件
        (训练主循环会在聚合时删除 cache/ 中的旧模型, 导致原方案恢复时文件已丢失).
  - 保存触发: 墙钟固定间隔 (checkpoint.interval_seconds, 可用 CLI 覆盖),
      由仿真器主循环调用 maybe_save() 节流; force=True 时立即保存 (异常中断场景).
  - 清理策略: cleanup() 删除整个 checkpoint/ 目录 — 仅训练正常结束时调用;
      异常中断 (KeyboardInterrupt/进程被杀) 不清理, 保留最新代供 --resume 恢复.
  - 恢复: restore() 选取最新且校验通过的代; 若最新代损坏/版本不符, 自动回退上一
      可用代 (代际保留带来的免费容错).
  - 异步写 (可选): async_write=True 时, torch.save + 原子替换在后台线程完成,
      主循环不被序列化阻塞 (重叠保存时跳过本次, 由节流保证不会过频).
  - 状态序列化/反序列化由仿真器实现 (AsyncDFLSimulator.get/load_checkpoint_state),
      本模块负责代际目录管理、信箱物化、原子写、回收与回退.

状态清单详见 experiment/CHECKPOINT.md.
"""

import os
import time
import shutil
import glob
import logging
import threading
from typing import Optional, List

import torch


class CheckpointIncompatibleError(ValueError):
    """断点配置/拓扑与当前运行不兼容: 应直接上报, 不应尝试回退代际.

    与"代际损坏 (文件缺失/反序列化失败)"不同, 这类错误源于运行环境本身与断点
    不匹配, 回退到更早的代也无济于事, 因此 restore() 捕获后应立即重新抛出.
    """


class CheckpointManager:
    """断点快照管理器 (单结果目录一个实例)."""

    CHECKPOINT_VERSION = 1
    CHECKPOINT_FILENAME = "checkpoint.pt"
    GEN_PREFIX = "gen_"

    def __init__(self, result_dir: str, interval_seconds: float = 600.0,
                 enabled: bool = True, logger: Optional[logging.Logger] = None,
                 keep_generations: int = 2, async_write: bool = False):
        """
        Args:
            result_dir: 输出目录 (断点写入其 checkpoint/ 子目录)
            interval_seconds: 周期性保存的墙钟间隔 (秒); <=0 表示关闭周期保存
            enabled: 是否启用断点功能 (false 时 save/cleanup 均为 no-op)
            logger: 日志器 (carry_logger)
            keep_generations: 保留最近几代检查点 (K); 超出窗口的旧代整体回收
            async_write: 是否启用异步写 (后台线程序列化, 降低主循环阻塞)
        """
        self.result_dir = result_dir
        self.dir = os.path.join(result_dir, "checkpoint")
        self.interval = float(interval_seconds or 0.0)
        self.enabled = bool(enabled)
        self._logger = logger
        self.keep_generations = max(1, int(keep_generations))
        self.async_write = bool(async_write)
        self._last_save_wall: Optional[float] = None
        self.save_count = 0
        # 代际索引: 从已存在的代之后继续, 避免覆盖既有代
        self._gen_index = self._scan_gen_index()
        self._async_lock = threading.Lock()
        self._async_thread: Optional[threading.Thread] = None

    # ---------- 日志 ----------
    def _log(self, level: str, msg: str):
        if self._logger is None:
            return
        getattr(self._logger, level)(msg, extra={"tag": "断点恢复"})

    # ---------- 代际目录管理 ----------
    def _scan_gen_index(self) -> int:
        """扫描已有代目录, 返回下一可用代索引 (max(idx)+1, 无则 0)."""
        if not os.path.isdir(self.dir):
            return 0
        max_idx = -1
        for name in os.listdir(self.dir):
            if name.startswith(self.GEN_PREFIX):
                try:
                    idx = int(name[len(self.GEN_PREFIX):])
                    max_idx = max(max_idx, idx)
                except ValueError:
                    pass
        return max_idx + 1

    @classmethod
    def _gen_index_of(cls, gen_dir: str) -> int:
        name = os.path.basename(gen_dir.rstrip(os.sep))
        try:
            return int(name[len(cls.GEN_PREFIX):])
        except ValueError:
            return -1

    def _list_generations(self) -> List[str]:
        """返回代目录绝对路径列表, 按代索引降序 (最新在前)."""
        if not os.path.isdir(self.dir):
            return []
        gens = []
        for name in os.listdir(self.dir):
            if name.startswith(self.GEN_PREFIX):
                gens.append(os.path.join(self.dir, name))
        gens.sort(key=self._gen_index_of, reverse=True)
        return gens

    def _prune_generations(self):
        """保留最近 keep_generations 代, 删除其余最旧代 (整体 rmtree)."""
        gens = self._list_generations()  # 降序
        # 保留前 keep_generations 个, 其余 (更旧的) 删除
        for old in gens[self.keep_generations:]:
            try:
                shutil.rmtree(old, ignore_errors=True)
            except OSError:
                pass

    # ---------- 查询 ----------
    @classmethod
    def has_checkpoint(cls, result_dir: str) -> bool:
        """指定输出目录下是否存在可用的断点快照 (任一 gen_*/checkpoint.pt)."""
        ckpt_dir = os.path.join(result_dir, "checkpoint")
        if not os.path.isdir(ckpt_dir):
            return False
        for name in os.listdir(ckpt_dir):
            if name.startswith(cls.GEN_PREFIX) and os.path.isfile(
                    os.path.join(ckpt_dir, name, cls.CHECKPOINT_FILENAME)):
                return True
        return False

    @classmethod
    def checkpoint_path(cls, result_dir: str) -> str:
        """返回断点目录路径 (恢复时用于错误提示)."""
        return os.path.join(result_dir, "checkpoint")

    # ---------- 保存 ----------
    def should_save(self, now_wall: Optional[float] = None) -> bool:
        """距上次保存是否已超过配置间隔 (周期保存节流判定)."""
        if not self.enabled or self.interval <= 0:
            return False
        if self._last_save_wall is None:
            return True
        now = time.monotonic() if now_wall is None else now_wall
        return (now - self._last_save_wall) >= self.interval

    def maybe_save(self, simulator, now_wall: Optional[float] = None) -> bool:
        """到达间隔则保存 (供仿真器主循环每次事件后调用).

        Returns:
            是否执行了保存
        """
        if not self.should_save(now_wall):
            return False
        self.save(simulator)
        return True

    def save(self, simulator, force: bool = False):
        """保存仿真器全量状态快照 (自包含代际目录, 原子覆盖写).

        一致性协议 (保存中途被杀也不会损坏快照):
          1. 在 gen_<idx>/ 下写 inflight/ (在途模型) 与 mailbox/ (信箱模型物化);
          2. 写 checkpoint.pt 临时文件并 os.replace 原子替换 (同盘);
          3. 提交代索引并回收超出窗口的最旧代.
        任一时刻磁盘上总存在"某代 pt + 其 inflight/mailbox 文件齐全"的组合,
        恢复不会读到半截快照; 最新代损坏时可回退上一可用代.

        Args:
            simulator: AsyncDFLSimulator 实例 (需实现 get_checkpoint_state)
            force: enabled=False 时是否强制保存 (异常中断场景仍建议保存)
        """
        if not self.enabled and not force:
            return None

        gen_idx = self._gen_index
        gen_dir = os.path.join(self.dir, f"{self.GEN_PREFIX}{gen_idx:04d}")
        inflight_dir = os.path.join(gen_dir, "inflight")
        mailbox_dir = os.path.join(gen_dir, "mailbox")
        os.makedirs(inflight_dir, exist_ok=True)
        os.makedirs(mailbox_dir, exist_ok=True)

        # 主线程构建状态快照 (物化信箱模型到 mailbox_dir, 改写 model_path)
        state = simulator.get_checkpoint_state(
            inflight_dir=inflight_dir, mailbox_dir=mailbox_dir)
        state["meta"] = {
            "version": self.CHECKPOINT_VERSION,
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "saved_wall": time.time(),
            "gen_index": gen_idx,
            "sim_time": state.get("sim_time", None),
        }

        final_path = os.path.join(gen_dir, self.CHECKPOINT_FILENAME)

        # 提交代索引 (保证后续保存写到新代, 旧代可被安全回收)
        self._gen_index = gen_idx + 1
        self.save_count += 1
        self._last_save_wall = time.monotonic()

        if self.async_write and self._async_lock.acquire(blocking=False):
            # 后台线程执行序列化 + 原子替换; 若上一保存仍在进行则跳过 (节流)
            if self._async_thread is not None and self._async_thread.is_alive():
                self._async_lock.release()
                self._prune_generations()
                self._log("info",
                          f"断点已提交 (代际 gen_{gen_idx:04d}, 异步写进行中跳过重叠保存)")
                return final_path
            self._async_thread = threading.Thread(
                target=self._write_state_worker,
                args=(state, final_path, gen_dir), daemon=True)
            self._async_thread.start()
            self._log("info",
                      f"断点已提交 | 第 {self.save_count} 次 | 代际 gen_{gen_idx:04d} "
                      f"| 仿真时间 {state['meta']['sim_time']}s | 异步写中")
            self._prune_generations()
            return final_path

        # 同步写 (默认, 行为可预测)
        self._write_state_worker(state, final_path, gen_dir)
        self._prune_generations()
        return final_path

    def _write_state_worker(self, state: dict, final_path: str, gen_dir: str):
        """执行 torch.save + 原子替换 (可在主线程或后台线程调用)."""
        try:
            tmp_path = final_path + ".tmp"
            torch.save(state, tmp_path)
            os.replace(tmp_path, final_path)
        except Exception as e:  # 极端情况下保存失败不应中断主训练
            self._log("warning", f"断点写入失败 (代际 {gen_dir}): {e}")
        finally:
            if self.async_write:
                try:
                    self._async_lock.release()
                except Exception:
                    pass

    # ---------- 恢复 ----------
    def restore(self, simulator):
        """从最新且校验通过的代恢复仿真器状态; 失败则回退上一可用代.

        Args:
            simulator: 已完成 __init__ 的 AsyncDFLSimulator 实例
                        (需实现 load_checkpoint_state)

        Returns:
            快照 state dict (含 meta, 供调用方校验)
        """
        gens = self._list_generations()
        if not gens:
            raise FileNotFoundError(
                f"断点文件不存在: {os.path.join(self.dir, self.CHECKPOINT_FILENAME)}")
        last_err: Optional[Exception] = None
        for gen_dir in gens:
            final_path = os.path.join(gen_dir, self.CHECKPOINT_FILENAME)
            if not os.path.isfile(final_path):
                continue
            try:
                state = torch.load(final_path, map_location="cpu",
                                   weights_only=False)
                version = state.get("meta", {}).get("version")
                if version != self.CHECKPOINT_VERSION:
                    raise ValueError(
                        f"断点版本不匹配: 文件 version={version}, "
                        f"当前支持 version={self.CHECKPOINT_VERSION}")
                inflight_dir = os.path.join(gen_dir, "inflight")
                mailbox_dir = os.path.join(gen_dir, "mailbox")
                simulator.load_checkpoint_state(
                    state, inflight_dir=inflight_dir, mailbox_dir=mailbox_dir)
                # 续跑代索引从该代之后开始
                self._gen_index = self._gen_index_of(gen_dir) + 1
                self._last_save_wall = None  # 恢复后允许立即首个周期保存
                self._log("info",
                          f"断点已恢复 | 代际 {os.path.basename(gen_dir)} | "
                          f"保存于 {state['meta'].get('saved_at', 'N/A')} | "
                          f"仿真时间 {state['meta'].get('sim_time')}s | "
                          f"事件数 {state.get('event_count', 'N/A')} | 文件 {final_path}")
                return state
            except CheckpointIncompatibleError:
                # 配置/拓扑不兼容: 回退到更早的代也无济于事, 直接上报
                raise
            except Exception as e:  # 该代损坏 (文件缺失/反序列化失败等): 尝试上一可用代
                last_err = e
                self._log("warning",
                          f"断点代际 {os.path.basename(gen_dir)} 恢复失败, "
                          f"尝试上一可用代: {e}")
                continue
        raise FileNotFoundError(
            f"断点文件存在但均无法恢复 (最新错误: {last_err}); "
            f"请从更早的完好断点恢复, 或删除该断点重新运行. 目录: {self.dir}")

    # ---------- 清理 ----------
    def cleanup(self):
        """删除断点目录 (训练正常结束后调用, 缓存式清理)."""
        if not os.path.isdir(self.dir):
            return
        shutil.rmtree(self.dir, ignore_errors=True)
        self._log("info", f"训练正常结束, 断点状态文件已清理: {self.dir}")
