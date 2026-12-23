# src/communication.py
"""信箱机制: 邻居模型缓存在磁盘上 (避免 GPU 显存和 CPU 内存占用).

设计:
  - 存储: dict[sender_id -> list[NeighborInfo]], 每个邻居可缓存多个版本
  - NeighborInfo 不持有 model, 仅持有 model_path (磁盘路径)
  - 模型在传输时保存到磁盘, 聚合时从磁盘加载到 GPU, 用完立即释放并删除文件
  - 每个 Mailbox 实例有独立的缓存目录 (uuid), 避免多实例并发冲突
  - 仿真结束时清理整个缓存目录

磁盘缓存目录结构:
  {result_dir}/cache/mailbox_{uuid}/
    ├── neighbor_{sid}_t{recv_time:.6f}.pt
    └── ...
"""

import os
import shutil
import glob
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

# 是否保留 mailbox 磁盘缓存文件 (不删除).
# 默认 False (原有行为: 聚合后清理旧版本, 有界磁盘占用).
# 设为 "1"/"true" 时, release_model/clear_all 不再删除文件 — 用于运行环境存在
# 文件删除保护 (批量删除拦截) 的场景; 缓存文件事后由使用者统一清理.
MAILBOX_KEEP_FILES = str(os.environ.get("DFL_MAILBOX_KEEP_FILES", "")).strip().lower() in ("1", "true", "yes", "on")


@dataclass
class NeighborInfo:
    """邻居发送的模型数据包 (模型存储在磁盘上).

    sender_id/data_num/recv_time/comm_round: 元数据
    model: nn.Module (CPU) — 发送端使用, 接收端保存到磁盘后丢弃
    model_path: 磁盘上 .pt 文件的路径, 模型仅在使用时加载到 GPU
    prototypes: Optional[torch.Tensor] (K, d) — 发送端本地语义原型, 子集构造用
    subset_num: Optional[int] — 本轮实际训练的子集样本数 D(t), 用于聚合权重 (None=使用 data_num)
    """
    sender_id: int
    data_num: int
    recv_time: float
    comm_round: int
    model: Optional[nn.Module] = field(compare=False, default=None)
    model_path: str = ""
    prototypes: Optional[torch.Tensor] = field(compare=False, default=None)
    subset_num: Optional[int] = field(compare=False, default=None)
    # SVD 方法: 发送的因子 dict (接收后落盘并置 None), 以及落盘路径
    svd_factors: Optional[dict] = field(compare=False, default=None)
    svd_factor_path: str = ""
    # PruneGrow 方法: 发送端当前等级与达到该等级的通信轮 (用于交集切片/继承门槛)
    prunegrow_level: Optional[int] = field(compare=False, default=None)
    prunegrow_level_since_round: Optional[int] = field(compare=False, default=None)

    def __post_init__(self):
        if self.data_num <= 0:
            raise ValueError(f"Client {self.sender_id} data_num must be positive")
        # model 是可选的 (发送端有, 接收端从磁盘加载)

    def get_state(self) -> dict:
        """序列化元数据 (断点保存用; 模型本体在磁盘 .pt 文件中, 不随快照重写)."""
        return {
            "sender_id": self.sender_id,
            "data_num": self.data_num,
            "recv_time": self.recv_time,
            "comm_round": self.comm_round,
            "model_path": self.model_path,
            "prototypes": (self.prototypes.cpu() if self.prototypes is not None else None),
            "subset_num": self.subset_num,
            "svd_factor_path": self.svd_factor_path,
            "prunegrow_level": self.prunegrow_level,
            "prunegrow_level_since_round": self.prunegrow_level_since_round,
        }

    @classmethod
    def from_state(cls, state: dict) -> "NeighborInfo":
        """从 get_state() 字典重建 (model 惰性从磁盘加载, model_path 须仍有效)."""
        info = cls(
            sender_id=int(state["sender_id"]),
            data_num=int(state["data_num"]),
            recv_time=float(state["recv_time"]),
            comm_round=int(state["comm_round"]),
            model_path=str(state.get("model_path", "")),
            prototypes=state.get("prototypes"),
            subset_num=state.get("subset_num"),
            svd_factor_path=str(state.get("svd_factor_path", "")),
            prunegrow_level=(int(state["prunegrow_level"])
                             if state.get("prunegrow_level") is not None else None),
            prunegrow_level_since_round=(
                int(state["prunegrow_level_since_round"])
                if state.get("prunegrow_level_since_round") is not None else None),
        )
        return info

    def load_model(self) -> nn.Module:
        """从磁盘加载模型到 CPU (调用方负责 .to(device)).

        信箱为纯落盘缓存: 模型仅在磁盘上存取, 不存在内存持有形式
        (与原始建模一致, 避免破坏异步信箱的磁盘语义).
        """
        if not self.model_path or not os.path.exists(self.model_path):
            raise FileNotFoundError(f"模型缓存文件不存在: {self.model_path}")
        model = torch.load(self.model_path, map_location='cpu', weights_only=False)
        if not isinstance(model, nn.Module):
            raise TypeError(f"缓存文件不是 nn.Module: {type(model)}")
        return model

    def load_svd_factors(self) -> Optional[dict]:
        """从伴随 .pt 文件加载 SVD 因子 (CPU)."""
        if not self.svd_factor_path or not os.path.exists(self.svd_factor_path):
            return None
        return torch.load(self.svd_factor_path, map_location='cpu', weights_only=True)

    def release_model(self):
        """删除磁盘上的模型文件, 释放磁盘空间.

        DFL_MAILBOX_KEEP_FILES=1 时保留文件 (运行环境存在删除保护时使用).
        """
        if MAILBOX_KEEP_FILES:
            return
        if self.model_path and os.path.exists(self.model_path):
            try:
                os.remove(self.model_path)
            except OSError:
                pass  # 权限不足时忽略, 由 clear_all 兜底
        if self.svd_factor_path and os.path.exists(self.svd_factor_path):
            try:
                os.remove(self.svd_factor_path)
            except OSError:
                pass


class Mailbox:
    """信箱: 磁盘缓存邻居模型.

    清理机制:
      - 聚合时 get_valid_neighbor_info(): 对每个邻居取 recv_time <= t 中最新的一个,
        较旧的模型文件直接删除
      - 聚合后调用方负责 release_model() 删除已使用的模型文件
      - clear_all() 删除整个缓存目录

    并发安全:
      - 每个 Mailbox 实例使用唯一的 uuid 子目录, 多实例不冲突
      - 权限检查: __init__ 时验证目录可写 (纯落盘缓存, 无内存回退形式)
    """

    def __init__(self, cache_root: str):
        """初始化信箱.

        Args:
            cache_root: 缓存根目录 (如 results/xxx/cache/), 会在其下创建唯一子目录
        """
        # 生成唯一子目录, 避免多实例冲突
        unique_id = uuid.uuid4().hex[:8]
        self._cache_dir = os.path.join(cache_root, f"mailbox_{unique_id}")
        self._disk_ok = False

        # 尝试创建缓存目录并验证权限
        try:
            os.makedirs(self._cache_dir, exist_ok=True)
            # 权限测试: 写入并删除一个小文件
            test_file = os.path.join(self._cache_dir, ".write_test")
            with open(test_file, 'w') as f:
                f.write('ok')
            try:
                os.remove(test_file)
            except OSError:
                # 删除被拦截 (如运行环境存在文件删除保护) 不影响可写判定,
                # 遗留的测试文件由 clear_all/外部清理处理
                pass
            self._disk_ok = True
        except (OSError, PermissionError, IOError) as e:
            # 磁盘不可写, 回退到 CPU 内存模式
            import logging
            self._disk_ok = False
            self._fallback_msg = f"缓存目录不可写 ({self._cache_dir}): {e}, 回退到 CPU 内存模式"

        self._storage: Dict[int, List[NeighborInfo]] = {}
        # 去重: 记录已接收的 (sender_id, comm_round), 防止同一模型被重复存入
        self._received_rounds: set = set()

    @property
    def cache_dir(self) -> str:
        return self._cache_dir

    def receive(self, info: NeighborInfo):
        """接收邻居模型, 保存到磁盘, 追加到邻居列表.

        去重: 如果 (sender_id, comm_round) 已存在, 跳过本次接收.

        Args:
            info: 包含 model (nn.Module, CPU) 的邻居信息.
                  保存后 model 被置为 None, 释放 CPU 内存.
        """
        # 去重检查: 同一发送者的同一轮次模型只接收一次
        dedup_key = (info.sender_id, info.comm_round)
        if dedup_key in self._received_rounds:
            # 重复模型, 释放 model/因子引用后跳过
            info.model = None
            info.svd_factors = None
            return
        self._received_rounds.add(dedup_key)

        # 保存模型到磁盘, 然后释放 CPU 内存
        if info.model is not None and self._disk_ok:
            filepath = self._make_path(info.sender_id, info.recv_time)
            try:
                # 确保模型在 CPU 上
                info.model = info.model.cpu()
                torch.save(info.model, filepath)
                info.model_path = filepath
            except (OSError, IOError):
                info.model_path = ""
        # SVD 因子落盘 (伴随模型文件的 .svd.pt), 与模型一样不在内存持有
        if info.svd_factors is not None and self._disk_ok:
            base = info.model_path or self._make_path(info.sender_id, info.recv_time)
            factor_path = base + ".svd.pt"
            try:
                torch.save(info.svd_factors, factor_path)
                info.svd_factor_path = factor_path
            except (OSError, IOError):
                info.svd_factor_path = ""
        info.svd_factors = None

        # 无论是否保存成功, 释放 model 对象 (CPU 内存) — 信箱为纯落盘缓存
        info.model = None
        self._storage.setdefault(info.sender_id, []).append(info)

    def _make_path(self, sender_id: int, recv_time: float) -> str:
        """生成唯一文件名: neighbor_{sid}_t{time}.pt."""
        return os.path.join(
            self._cache_dir,
            f"neighbor_{sender_id}_t{recv_time:.6f}.pt",
        )

    def get_valid_neighbor_info(self, local_start_time: float) -> List[NeighborInfo]:
        """对每个邻居, 获取 recv_time <= local_start_time 中最新的一个模型.

        清理规则:
          - 仅使用在本轮训练开始之前到达的模型
          - 每个邻居只取最新一个, 较旧的模型文件直接删除
          - recv_time > local_start_time 的模型保留, 留给下一轮

        Args:
            local_start_time: 本轮训练开始时间

        Returns:
            每个邻居至多一个 NeighborInfo (最新可用版本, model_path 指向磁盘文件)
        """
        valid = []
        for sid in list(self._storage.keys()):
            buf = self._storage[sid]
            ready = [info for info in buf if info.recv_time <= local_start_time]
            future = [info for info in buf if info.recv_time > local_start_time]
            # Debug logging
            if buf or ready:
                import logging as _logging
                _logger = _logging.getLogger("mailbox")
                _logger.debug(f"get_valid: sid={sid}, local_start={local_start_time:.6f}, "
                            f"buf={[f'r={i.recv_time:.6f},round={i.comm_round}' for i in buf]}, "
                            f"ready={len(ready)}, future={len(future)}")
            if ready:
                # 取已到达中最新的一个 (按 comm_round 排序, 而非 recv_time)
                latest = max(ready, key=lambda x: (x.comm_round, x.recv_time))
                valid.append(latest)
                # 较旧的 ready 模型: 删除磁盘文件 + 清理去重记录
                for old in ready:
                    if old is not latest:
                        # 只有当文件路径与 latest 不同时才删除
                        # (避免相同 recv_time 导致的文件名冲突)
                        if old.model_path and old.model_path != latest.model_path:
                            old.release_model()
                        self._received_rounds.discard((old.sender_id, old.comm_round))

                # future 保留
                if future:
                    self._storage[sid] = future
                else:
                    del self._storage[sid]
            else:
                if not future:
                    del self._storage[sid]
        return valid

    def clear_all(self):
        """清空所有缓存: 删除磁盘目录 + 清空内存 + 去重记录.

        DFL_MAILBOX_KEEP_FILES=1 时保留磁盘目录 (仅清空内存), 文件由使用者
        事后统一清理.
        """
        self._storage.clear()
        self._received_rounds.clear()
        if MAILBOX_KEEP_FILES:
            return
        if self._disk_ok and os.path.exists(self._cache_dir):
            try:
                shutil.rmtree(self._cache_dir, ignore_errors=True)
            except OSError:
                pass

    def restore_cache_dir(self, cache_dir: str):
        """恢复时绑定已保存的 uuid 缓存目录 (断点恢复用).

        信箱磁盘缓存目录 (result_dir/cache/mailbox_{uuid}) 及其中的 .pt 文件
        随结果目录保留, 恢复时直接复用原目录, 避免重写大文件.

        Args:
            cache_dir: 断点中保存的缓存目录绝对路径
        """
        self._cache_dir = cache_dir
        self._disk_ok = False
        try:
            os.makedirs(self._cache_dir, exist_ok=True)
            test_file = os.path.join(self._cache_dir, ".write_test")
            with open(test_file, 'w') as f:
                f.write('ok')
            try:
                os.remove(test_file)
            except OSError:
                pass
            self._disk_ok = True
        except (OSError, PermissionError, IOError):
            self._disk_ok = False

    def snapshot_into(self, dest_dir: str) -> Dict[str, str]:
        """将当前信箱中被引用的邻居模型 .pt 物化 (复制/硬链) 到 dest_dir.

        用于断点自包含: 检查点保存时, 把信箱缓存随快照一起落盘, 使恢复不再依赖
        易变的 cache/mailbox_<uuid>/ (训练主循环会在聚合时删除其中的旧模型).

        优先使用硬链接 (零拷贝、零额外 GPU/CPU 内存); 跨文件系统或权限不足时
        回退到 shutil.copy2.

        Args:
            dest_dir: 目标目录 (本代 checkpoint/gen_<idx>/mailbox/)

        Returns:
            old_path -> new_path 的映射, 供 get_state(path_map=...) 改写元数据.
        """
        os.makedirs(dest_dir, exist_ok=True)
        mapping: Dict[str, str] = {}
        for sid, buf in self._storage.items():
            for info in buf:
                old = info.model_path
                if not old or not os.path.isfile(old):
                    continue
                base = f"mb_{int(sid)}_r{int(info.comm_round)}_t{info.recv_time:.6f}.pt"
                new = os.path.join(dest_dir, base)
                # 极端情况下同 (sender, round, recv_time) 文件名冲突: 追加短随机后缀
                if os.path.exists(new):
                    new = os.path.join(
                        dest_dir,
                        f"mb_{int(sid)}_r{int(info.comm_round)}_"
                        f"t{info.recv_time:.6f}_{uuid.uuid4().hex[:4]}.pt")
                try:
                    os.link(old, new)
                except OSError:
                    try:
                        shutil.copy2(old, new)
                    except OSError:
                        continue  # 复制失败: 该文件不参与本次物化, 恢复时 best-effort 处理
                mapping[old] = new
        return mapping

    def get_state(self, path_map: Optional[Dict[str, str]] = None) -> dict:
        """序列化信箱状态 (断点保存用).

        若提供 path_map (snapshot_into 返回), 则把 NeighborInfo 的 model_path
        改写为物化后的代内路径, 使快照自包含; 否则保留原 cache/ 路径.

        Returns:
            {"cache_dir", "disk_ok", "storage", "received_rounds"}
        """
        storage = {}
        for sid, buf in self._storage.items():
            items = []
            for info in buf:
                s = info.get_state()
                if path_map and s.get("model_path") in path_map:
                    s["model_path"] = path_map[s["model_path"]]
                items.append(s)
            storage[int(sid)] = items
        return {
            "cache_dir": self._cache_dir,
            "disk_ok": self._disk_ok,
            "storage": storage,
            "received_rounds": [list(key) for key in self._received_rounds],
        }

    def _try_relink(self, info: "NeighborInfo", search_dirs) -> bool:
        """best-effort: 在 search_dirs 中寻找同发送者的任一模型文件作为替代.

        快照元数据引用的精确文件缺失时 (如被外部清理), 退而求其次用同发送者
        的最近可用模型继续 (语义上等价于一次普通丢包后的重传), 避免恢复硬失败.
        仅用于恢复路径, 不影响正常训练.
        """
        for d in search_dirs:
            if not d or not os.path.isdir(d):
                continue
            cands = glob.glob(os.path.join(d, f"neighbor_{int(info.sender_id)}_*.pt"))
            if not cands:
                cands = glob.glob(os.path.join(d, f"mb_{int(info.sender_id)}_*.pt"))
            if cands:
                best = max(cands, key=os.path.getmtime)
                info.model_path = best
                return True
        return False

    def load_state(self, state: dict, mailbox_dir: Optional[str] = None,
                   logger=None):
        """从 get_state() 字典恢复信箱 (断点恢复用), 并做 best-effort 校验.

        行为:
          - 优先绑定到快照代际的 mailbox_dir (本代 checkpoint/gen_<idx>/mailbox/),
            使恢复后的信箱与快照自包含文件一致; 未提供时回退到快照中的 cache_dir.
          - 逐 NeighborInfo 校验 model_path 是否存在: 缺失则先尝试就近重链
            (同发送者替代), 彻底缺失则将该邻居视为本轮丢包跳过 (框架已容忍丢包),
            仅告警不崩溃, 保证恢复必能续跑.

        Args:
            state: get_state() 产生的字典
            mailbox_dir: 快照代际的 mailbox 目录绝对路径 (恢复时由 CheckpointManager 传入)
            logger: 可选日志器 (carry_logger), 用于输出降级告警
        """
        # 恢复时绑定到 __init__ 创建的 *稳定* 工作缓存目录 (cache/mailbox_<uuid>/),
        # 而 *不* 绑定到可被代际回收删除的 mailbox_dir (checkpoint/gen_<idx>/mailbox/).
        # 否则恢复后继续训练时发生新 MODEL_ARRIVE, 写盘到已被回收的代际目录会崩溃.
        # 代际 mailbox 目录仅作为恢复时的"只读源" (已物化的模型在此处, 按绝对路径加载).
        auto_dir = self._cache_dir
        if auto_dir and not os.path.isdir(auto_dir):
            self.restore_cache_dir(auto_dir)

        # 重链搜索目录: 代际 mailbox 目录 (物化副本) + 原始 cache 目录 + 当前工作缓存
        orig_cache = state.get("cache_dir")
        search_dirs = [mailbox_dir, orig_cache, auto_dir]

        self._storage = {}
        dropped = []  # [(sender_id, comm_round, path)]
        for sid, buf in state.get("storage", {}).items():
            valid = []
            for s in buf:
                info = NeighborInfo.from_state(s)
                if info.model_path and not os.path.exists(info.model_path):
                    # 缺失: 先就近重链, 失败则丢弃 (视为丢包)
                    if self._try_relink(info, search_dirs):
                        valid.append(info)
                    else:
                        dropped.append((int(sid), int(info.comm_round),
                                       info.model_path))
                        continue
                valid.append(info)
            if valid:
                self._storage[int(sid)] = valid

        # 被丢弃的邻居同步从去重记录中移除, 避免后续重复接收判定错乱
        self._received_rounds = {
            (int(s), int(r)) for s, r in state.get("received_rounds", [])
        }
        for sid, rnd, _ in dropped:
            self._received_rounds.discard((sid, rnd))

        if dropped and logger is not None:
            summary = ", ".join(f"C{sid:05d}/r{rnd}" for sid, rnd, _ in dropped)
            logger.warning(
                f"信箱恢复: {len(dropped)} 个邻居模型文件缺失, 视为丢包跳过 "
                f"(best-effort 降级, 不影响续跑): {summary}",
                extra={"tag": "断点恢复"})

    def get_latest_model(self, sender_id: int) -> Optional[NeighborInfo]:
        """获取指定 sender 的最新模型 (recv_time 最大), 不删除其他模型.

        用于 BFS 树对齐: 获取父节点的最新缓存模型作为对齐目标.
        与 get_valid_neighbor_info 不同, 此方法不清理旧模型, 不影响后续聚合.

        Args:
            sender_id: 发送方 ID

        Returns:
            NeighborInfo 或 None (无该 sender 的模型)
        """
        buf = self._storage.get(sender_id, [])
        if not buf:
            return None
        return max(buf, key=lambda x: x.recv_time)

    def get_storage_summary(self) -> Dict[int, int]:
        """返回 {sender_id: count} 摘要."""
        return {sid: len(buf) for sid, buf in self._storage.items()}

    def is_empty(self) -> bool:
        return sum(len(buf) for buf in self._storage.values()) == 0