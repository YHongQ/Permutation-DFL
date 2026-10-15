# src/aligners/center_selector.py
"""固定中心节点选取.

选取标准: 接近中心性 (距离和) + 样本丰富度 (训练集大小) 归一化加权.
公式:
  norm_hops = total_hops / max_total_hops          # 距离归一化 [0,1], 越小越中心
  norm_size = 1 - train_size / max_train_size       # 样本归一化 [0,1], 越小越丰富
  score = w_hops * norm_hops + w_size * norm_size   # 加权分数
  center = argmin(score)

默认权重: w_hops=0.7 (距离主导), w_size=0.3 (样本辅助)
"""
from typing import List
import numpy as np
from collections import deque


def bfs_hop_distances(adj: np.ndarray, src: int) -> np.ndarray:
    """从 src 做 BFS, 返回到所有节点的最短跳数 (不可达=inf)."""
    n = adj.shape[0]
    dist = np.full(n, np.inf)
    dist[src] = 0
    q = deque([src])
    while q:
        u = q.popleft()
        for v in range(n):
            if adj[u, v] > 0 and dist[v] == np.inf:
                dist[v] = dist[u] + 1
                q.append(v)
    return dist


def select_center(adj: np.ndarray, train_sizes: List[int],
                  w_hops: float = 0.7, w_size: float = 0.3) -> int:
    """选取固定中心节点.

    Args:
        adj: 邻接矩阵 (n, n)
        train_sizes: 每个客户端的训练集大小
        w_hops: 距离权重 (主导)
        w_size: 样本数权重 (辅助)

    Returns:
        center_id: 中心节点 ID
    """
    n = adj.shape[0]
    total_hops = np.zeros(n)
    for i in range(n):
        hops = bfs_hop_distances(adj, i)
        total_hops[i] = np.sum(hops[hops < np.inf])

    # 归一化
    max_hops = total_hops.max() if total_hops.max() > 0 else 1.0
    sizes = np.array(train_sizes, dtype=float)
    max_size = sizes.max() if sizes.max() > 0 else 1.0

    norm_hops = total_hops / max_hops               # 越小越中心
    norm_size = 1.0 - sizes / max_size              # 越小样本越丰富

    scores = w_hops * norm_hops + w_size * norm_size
    return int(np.argmin(scores))
