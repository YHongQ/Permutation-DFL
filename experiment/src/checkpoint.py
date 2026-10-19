# src/checkpoint.py
"""训练断点管理模块: 周期性保存/恢复仿真器全量状态快照.

设计:
  - 落盘位置: <result_dir>/checkpoint/
      checkpoint.pt            唯一快照文件 (torch.save dict, 原子覆盖写, 控制磁盘占用)
      inflight/payload_*.pt    在途 MODEL_ARRIVE 事件的内存模型 state_dict
                                (每次保存前清空该目录, 防止无限增长)
  - 保存触发: 墙钟固定间隔 (checkpoint.interval_seconds, 可用 CLI --checkpoint-interval 覆盖),
      由仿真器主循环调用 maybe_save() 节流; force=True 时立即保存 (异常中断场景).
  - 清理策略: cleanup() 删除整个 checkpoint 目录 — 仅训练正常结束时调用;
      异常中断 (KeyboardInterrupt/进程被杀) 不清理, 保留最新快照供 --resume 恢复.
  - 状态序列化/反序列化由仿真器 (AsyncDFLSimulator.get/load_checkpoint_state) 实现,
      本模块只负责路径管理、原子写与节流, 避免与私有状态深耦合.

状态清单详见 experiment/CHECKPOINT.md.
"""

import os
import time
import shutil
import logging
from typing import Optional

import torch


class CheckpointManager:
    """断点快照管理器 (单结果目录一个实例)."""

    CHECKPOINT_VERSION = 1
    CHECKPOINT_FILENAME = "checkpoint.pt"

    def __init__(self, result_dir: str, interval_seconds: float = 600.0,
                 enabled: bool = True, logger: Optional[logging.Logger] = None):
        """
        Args:
            result_dir: 输出目录 (断点写入其 checkpoint/ 子目录)
            interval_seconds: 周期性保存的墙钟间隔 (秒); <=0 表示关闭周期保存
            enabled: 是否启用断点功能 (false 时 save/cleanup 均为 no-op)
            logger: 日志器 (carry_logger)
        """
        self.result_dir = result_dir
        self.dir = os.path.join(result_dir, "checkpoint")
        self.path = os.path.join(self.dir, self.CHECKPOINT_FILENAME)
        self.inflight_dir = os.path.join(self.dir, "inflight")
        self.interval = float(interval_seconds or 0.0)
        self.enabled = bool(enabled)
        self._logger = logger
        self._last_save_wall: Optional[float] = None
        self.save_count = 0

    # ---------- 日志 ----------
    def _log(self, level: str, msg: str):
        if self._logger is None:
            return
        getattr(self._logger, level)(msg, extra={"tag": "断点恢复"})

    # ---------- 查询 ----------
    @classmethod
    def has_checkpoint(cls, result_dir: str) -> bool:
        """指定输出目录下是否存在可用的断点快照."""
        return os.path.exists(os.path.join(result_dir, "checkpoint",
                                           cls.CHECKPOINT_FILENAME))

    @classmethod
    def checkpoint_path(cls, result_dir: str) -> str:
        return os.path.join(result_dir, "checkpoint", cls.CHECKPOINT_FILENAME)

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
        """保存仿真器全量状态快照 (原子覆盖写).

        一致性协议 (保存中途被杀也不会损坏快照):
          1. 先在 inflight/ 写入在途模型文件 (按事件 seq 命名, 不主动清空);
          2. 写 checkpoint.pt 临时文件并 os.replace 原子替换;
          3. 替换成功后, 再删除 inflight/ 中本次快照未引用的陈旧文件.
        任意时刻磁盘上要么是"旧 ckpt + 其引用的文件齐全", 要么是
        "新 ckpt + 其引用的文件齐全", 恢复不会读到缺失的在途模型.

        Args:
            simulator: AsyncDFLSimulator 实例 (需实现 get_checkpoint_state)
            force: enabled=False 时是否强制保存 (异常中断场景仍建议保存)
        """
        if not self.enabled and not force:
            return None
        os.makedirs(self.dir, exist_ok=True)
        os.makedirs(self.inflight_dir, exist_ok=True)

        state = simulator.get_checkpoint_state(inflight_dir=self.inflight_dir)
        state["meta"] = {
            "version": self.CHECKPOINT_VERSION,
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "saved_wall": time.time(),
            "sim_time": state.get("sim_time", None),
        }

        tmp_path = self.path + ".tmp"
        torch.save(state, tmp_path)
        os.replace(tmp_path, self.path)  # 同盘原子替换

        # 清理本次快照未引用的陈旧在途模型文件 (替换成功后才清理, 保证一致性)
        referenced = self._referenced_inflight_files(state)
        try:
            for name in os.listdir(self.inflight_dir):
                if name not in referenced:
                    os.remove(os.path.join(self.inflight_dir, name))
        except OSError:
            pass  # 删除失败不影响快照可用性

        self._last_save_wall = time.monotonic()
        self.save_count += 1
        self._log("info",
                  f"断点已保存 | 第 {self.save_count} 次 | 仿真时间 "
                  f"{state['meta']['sim_time'] if state['meta']['sim_time'] is not None else 'N/A'}s "
                  f"| 事件数 {state.get('event_count', 'N/A')} | 文件 {self.path}")
        return self.path

    @staticmethod
    def _referenced_inflight_files(state: dict) -> set:
        """收集本次快照引用的 inflight 文件名 (payload_<seq>.pt)."""
        referenced = set()
        for item in state.get("events", []):
            payload = item.get("payload")
            if payload and payload.get("model_state_file"):
                referenced.add(os.path.basename(payload["model_state_file"]))
        return referenced

    # ---------- 恢复 ----------
    def restore(self, simulator):
        """从快照恢复仿真器状态.

        Args:
            simulator: 已完成 __init__ 的 AsyncDFLSimulator 实例
                        (需实现 load_checkpoint_state)

        Returns:
            快照 state dict (含 meta, 供调用方校验)
        """
        if not os.path.exists(self.path):
            raise FileNotFoundError(f"断点文件不存在: {self.path}")
        state = torch.load(self.path, map_location="cpu", weights_only=False)
        version = state.get("meta", {}).get("version")
        if version != self.CHECKPOINT_VERSION:
            raise ValueError(
                f"断点版本不匹配: 文件 version={version}, "
                f"当前支持 version={self.CHECKPOINT_VERSION}")
        simulator.load_checkpoint_state(state, inflight_dir=self.inflight_dir)
        self._log("info",
                  f"断点已恢复 | 保存于 {state['meta'].get('saved_at', 'N/A')} | "
                  f"仿真时间 {state['meta'].get('sim_time')}s | "
                  f"事件数 {state.get('event_count', 'N/A')} | 文件 {self.path}")
        return state

    # ---------- 清理 ----------
    def cleanup(self):
        """删除断点目录 (训练正常结束后调用, 缓存式清理)."""
        if not os.path.isdir(self.dir):
            return
        shutil.rmtree(self.dir, ignore_errors=True)
        self._log("info", f"训练正常结束, 断点状态文件已清理: {self.dir}")
