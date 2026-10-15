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

    def __post_init__(self):
        if self.data_num <= 0:
            raise ValueError(f"Client {self.sender_id} data_num must be positive")
        # model 是可选的 (发送端有, 接收端从磁盘加载)

    def load_model(self) -> nn.Module:
        """从磁盘加载模型到 CPU (调用方负责 .to(device)).

        磁盘不可用 (内存回退模式) 时直接返回内存中的模型对象.
        """
        if self.model is not None and (not self.model_path or not os.path.exists(self.model_path)):
            return self.model
        if not self.model_path or not os.path.exists(self.model_path):
            raise FileNotFoundError(f"模型缓存文件不存在: {self.model_path}")
        model = torch.load(self.model_path, map_location='cpu', weights_only=False)
        if not isinstance(model, nn.Module):
            raise TypeError(f"缓存文件不是 nn.Module: {type(model)}")
        return model

    def release_model(self):
        """删除磁盘上的模型文件, 释放磁盘空间.

        DFL_MAILBOX_KEEP_FILES=1 时保留文件 (运行环境存在删除保护时使用).
        内存回退模式下同时释放内存中的模型对象.
        """
        if MAILBOX_KEEP_FILES:
            self.model = None
            return
        if self.model_path and os.path.exists(self.model_path):
            try:
                os.remove(self.model_path)
            except OSError:
                pass  # 权限不足时忽略, 由 clear_all 兜底
        self.model = None


class Mailbox:
    """信箱: 磁盘缓存邻居模型.

    清理机制:
      - 聚合时 get_valid_neighbor_info(): 对每个邻居取 recv_time <= t 中最新的一个,
        较旧的模型文件直接删除
      - 聚合后调用方负责 release_model() 删除已使用的模型文件
      - clear_all() 删除整个缓存目录

    并发安全:
      - 每个 Mailbox 实例使用唯一的 uuid 子目录, 多实例不冲突
      - 权限检查: __init__ 时验证目录可写, 不可写则回退到 CPU 内存模式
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
            # 重复模型, 释放 model 引用后跳过
            info.model = None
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
                info.model = None  # 已落盘, 释放 CPU 内存
            except (OSError, IOError):
                # 落盘失败: 保留内存中的模型 (内存回退), model_path 为空
                info.model_path = ""
        # 磁盘不可用时保留内存模型 (info.model 不为 None, load_model 回退读取)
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