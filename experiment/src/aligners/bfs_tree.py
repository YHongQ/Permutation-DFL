# src/aligners/bfs_tree.py
"""固定中心节点 BFS 树对齐协调器.

机制:
  1. 初始化时构建一次 BFS 树 (基于拓扑最短路径), 中心节点固定
  2. parent[i] = i 的父节点 ID (根节点为 None)
  3. 聚合时, 非父邻居对齐到 parent 的最新缓存模型
     若 client_id 是根 (无父节点) 或信箱无父节点模型, 跳过对齐
"""
from typing import List, Optional, Dict
import numpy as np
import torch
import torch.nn as nn
from collections import deque

from .activation_matcher import LayerwiseActivationAligner


class BFSTreeAligner:
    """BFS 树对齐协调器 (固定中心, 一次构建)."""

    def __init__(self, adj: np.ndarray, center: int,
                 train_sizes: List[int],
                 device: torch.device = torch.device("cpu"),
                 probe_input: Optional[torch.Tensor] = None):
        """
        Args:
            adj: 邻接矩阵 (n, n)
            center: 中心节点 ID (根)
            train_sizes: 各客户端训练集大小 (用于日志)
            device: 计算设备
            probe_input: 探针输入 (n, C, H, W), 用于激活提取
        """
        self.adj = adj
        self.n = adj.shape[0]
        self.center = center
        self.train_sizes = train_sizes
        self.device = device
        self.probe_input = probe_input
        self._matcher = LayerwiseActivationAligner(device=device)
        # 构建 BFS 树 (基于拓扑最短路径, 以 center 为根)
        self.parent: List[Optional[int]] = self._build_bfs_tree()

    def _build_bfs_tree(self) -> List[Optional[int]]:
        """以 center 为根构建 BFS 树, 返回 parent 映射.

        parent[i] = i 的父节点 ID; parent[center] = None (根)
        """
        parent: List[Optional[int]] = [None] * self.n
        visited = [False] * self.n
        visited[self.center] = True
        q = deque([self.center])
        while q:
            u = q.popleft()
            for v in range(self.n):
                if self.adj[u, v] > 0 and not visited[v]:
                    visited[v] = True
                    parent[v] = u
                    q.append(v)
        return parent

    def get_parent_id(self, client_id: int) -> Optional[int]:
        """返回客户端的父节点 ID (根节点返回 None)."""
        return self.parent[client_id]

    def align_neighbor(self, client_id: int,
                       neighbor_model: nn.Module,
                       prune_mask: Optional[Dict[str, torch.Tensor]],
                       mailbox) -> Optional[nn.Module]:
        """对齐邻居模型到 client_id 的父节点模型.

        若 client_id 是根 (无父节点) 或信箱无父节点模型, 返回 None 表示跳过对齐.

        Args:
            client_id: 当前客户端 ID
            neighbor_model: 待对齐的邻居模型 (不修改)
            prune_mask: 邻居的剪枝掩码
            mailbox: 客户端的信箱 (用于获取父节点最新模型)

        Returns:
            aligned_model: 对齐后的新模型; None=跳过对齐
        """
        parent_id = self.parent[client_id]
        if parent_id is None:
            return None  # 根节点不对齐

        # 从信箱获取父节点最新模型 (不删除其他模型)
        parent_nb = mailbox.get_latest_model(parent_id)
        if parent_nb is None:
            return None  # 无父模型, 跳过

        try:
            parent_model = parent_nb.load_model()
            aligned = self._matcher.align(
                target_model=parent_model,
                source_model=neighbor_model,
                prune_mask=prune_mask,
                probe_input=self.probe_input)
            parent_model.cpu()
            del parent_model
            return aligned
        finally:
            # 注意: 不释放 parent_nb (它仍可能被聚合使用)
            pass
