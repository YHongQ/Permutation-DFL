"""
连接矩阵构建模块
================
支持多种拓扑结构：
  1. 全连接 (fully_connected)
  2. 环形 (ring)
  3. 星形 (star)
  4. 网格 (grid)
  5. 随机 (random) —— 保证连通性
  6. 指数型 (exp) —— 节点i连接i+2^k (k=0,1,2,...)
  7. 指定谱隙 (spectral_gap) —— 二分搜索随机图密度达到目标谱隙
  8. 自定义 (custom)

所有拓扑均保证图连通，随机拓扑通过生成最小生成树确保连通性。
"""

import os
import sys
import math
import numpy as np
import random
from typing import List, Dict, Optional, Tuple
from enum import Enum


class TopologyType(Enum):
    """拓扑类型枚举"""
    FULLY_CONNECTED = "fully_connected"
    RING = "ring"
    STAR = "star"
    GRID = "grid"
    RANDOM = "random"
    EXP = "exp"
    SPECTRAL_GAP = "spectral_gap"
    CUSTOM = "custom"


def _compute_spectral_gap_for_adj(adj_matrix: np.ndarray) -> float:
    """
    计算给定邻接矩阵的 Metropolis-Hastings 混合矩阵谱隙
    
    :param adj_matrix: 邻接矩阵 (N×N)
    :return: 谱隙 ρ ∈ [0, 1]
    """
    N = adj_matrix.shape[0]
    degrees = np.sum(adj_matrix, axis=1)
    W = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if i != j and adj_matrix[i, j] == 1:
                W[i, j] = 1.0 / (max(degrees[i], degrees[j]) + 1)
    for i in range(N):
        W[i, i] = 1.0 - np.sum(W[i, :])
    eigvals = np.real(np.linalg.eigvals(W))
    eigvals = np.sort(eigvals)[::-1]
    lambda_2 = eigvals[1] if len(eigvals) > 1 else 0.0
    lambda_N = eigvals[-1]
    rho = 1.0 - max(abs(lambda_2), abs(lambda_N))
    return float(rho)


class ConnectivityMatrix:
    """
    连接矩阵构建器

    功能：
    - 构建无向图的邻接矩阵
    - 获取指定节点的邻居列表
    - 支持多种拓扑类型
    - 保证随机拓扑连通性
    """

    def __init__(self, num_clients: int, topology_type: str = "random",
                 connected_matrix_density: float = 0.2,
                 grid_rows: Optional[int] = None, grid_cols: Optional[int] = None,
                 target_spectral_gap: Optional[float] = None,
                 seed: Optional[int] = None):
        """
        初始化连接矩阵

        :param num_clients: 客户端数量
        :param topology_type: 拓扑类型
        :param connected_matrix_density: 连接密度（仅用于random拓扑）
        :param grid_rows: 网格行数（仅用于grid拓扑）
        :param grid_cols: 网格列数（仅用于grid拓扑）
        :param target_spectral_gap: 目标谱隙（仅用于spectral_gap拓扑）
        :param seed: 随机种子
        """
        self._num_clients = num_clients
        self._topology_type = topology_type
        self._density = connected_matrix_density
        self._grid_rows = grid_rows
        self._grid_cols = grid_cols
        self._target_spectral_gap = target_spectral_gap

        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        # 构建邻接矩阵
        self._adj_matrix = self._build_adjacency_matrix()

    def _build_adjacency_matrix(self) -> np.ndarray:
        """根据拓扑类型构建邻接矩阵"""
        if self._topology_type == TopologyType.FULLY_CONNECTED.value:
            return self._create_fully_connected()
        elif self._topology_type == TopologyType.RING.value:
            return self._create_ring()
        elif self._topology_type == TopologyType.STAR.value:
            return self._create_star()
        elif self._topology_type == TopologyType.GRID.value:
            return self._create_grid()
        elif self._topology_type == TopologyType.RANDOM.value:
            return self._create_random()
        elif self._topology_type == TopologyType.EXP.value:
            return self._create_exp()
        elif self._topology_type == TopologyType.SPECTRAL_GAP.value:
            return self._create_spectral_gap()
        elif self._topology_type == TopologyType.CUSTOM.value:
            return self._create_fully_connected()
        else:
            raise ValueError(f"不支持的拓扑类型: {self._topology_type}")

    def _create_fully_connected(self) -> np.ndarray:
        """创建全连接拓扑"""
        adj = np.ones((self._num_clients, self._num_clients), dtype=int)
        np.fill_diagonal(adj, 0)
        return adj

    def _create_ring(self) -> np.ndarray:
        """创建环形拓扑（每个节点连接前后两个邻居）"""
        adj = np.zeros((self._num_clients, self._num_clients), dtype=int)
        for i in range(self._num_clients):
            adj[i, (i + 1) % self._num_clients] = 1
            adj[i, (i - 1) % self._num_clients] = 1
        return adj

    def _create_star(self) -> np.ndarray:
        """创建星形拓扑（中心节点0连接所有其他节点）"""
        adj = np.zeros((self._num_clients, self._num_clients), dtype=int)
        for i in range(1, self._num_clients):
            adj[0, i] = 1
            adj[i, 0] = 1
        return adj

    def _create_grid(self) -> np.ndarray:
        """
        创建网格拓扑

        自动计算最佳网格尺寸（如果未指定rows/cols）
        每个节点连接上下左右四个邻居
        """
        if self._grid_rows is None or self._grid_cols is None:
            # 自动计算最接近方形的网格
            self._grid_cols = int(math.ceil(math.sqrt(self._num_clients)))
            self._grid_rows = int(math.ceil(self._num_clients / self._grid_cols))

        adj = np.zeros((self._num_clients, self._num_clients), dtype=int)
        rows, cols = self._grid_rows, self._grid_cols

        for r in range(rows):
            for c in range(cols):
                node_id = r * cols + c
                if node_id >= self._num_clients:
                    continue

                # 上邻居
                if r > 0:
                    up_id = (r - 1) * cols + c
                    if up_id < self._num_clients:
                        adj[node_id, up_id] = 1
                        adj[up_id, node_id] = 1

                # 下邻居
                if r < rows - 1:
                    down_id = (r + 1) * cols + c
                    if down_id < self._num_clients:
                        adj[node_id, down_id] = 1
                        adj[down_id, node_id] = 1

                # 左邻居
                if c > 0:
                    left_id = r * cols + (c - 1)
                    if left_id < self._num_clients:
                        adj[node_id, left_id] = 1
                        adj[left_id, node_id] = 1

                # 右邻居
                if c < cols - 1:
                    right_id = r * cols + (c + 1)
                    if right_id < self._num_clients:
                        adj[node_id, right_id] = 1
                        adj[right_id, node_id] = 1

        return adj

    def _create_random(self) -> np.ndarray:
        """
        创建随机拓扑，保证连通性

        策略：
        1. 先生成随机生成树（保证连通性）
        2. 再按密度随机添加额外边
        3. 最低密度保证所有客户端连通
        """
        adj = np.zeros((self._num_clients, self._num_clients), dtype=int)

        # 1. 生成随机生成树（保证连通性）
        # 使用 Prim 算法变体：随机选择下一个节点
        visited = [False] * self._num_clients
        visited[0] = True
        edges_added = 0

        while edges_added < self._num_clients - 1:
            # 随机选择一个已访问节点和一个未访问节点
            visited_nodes = [i for i, v in enumerate(visited) if v]
            unvisited_nodes = [i for i, v in enumerate(visited) if not v]

            if not unvisited_nodes:
                break

            v1 = random.choice(visited_nodes)
            v2 = random.choice(unvisited_nodes)

            adj[v1, v2] = 1
            adj[v2, v1] = 1
            visited[v2] = True
            edges_added += 1

        # 2. 按密度添加额外随机边
        max_edges = self._num_clients * (self._num_clients - 1) // 2
        # 密度至少保证生成树连接（最低密度 = (N-1) / max_edges）
        min_density = (self._num_clients - 1) / max(max_edges, 1)
        effective_density = max(self._density, min_density)
        target_edges = int(max_edges * effective_density)
        target_edges = max(target_edges, edges_added)  # 至少保证生成树

        attempts = 0
        max_attempts = (target_edges - edges_added) * 10  # 防止死循环
        while edges_added < target_edges and attempts < max_attempts:
            v1 = random.randint(0, self._num_clients - 1)
            v2 = random.randint(0, self._num_clients - 1)
            if v1 != v2 and adj[v1, v2] == 0:
                adj[v1, v2] = 1
                adj[v2, v1] = 1
                edges_added += 1
            attempts += 1

        return adj

    def _create_exp(self) -> np.ndarray:
        """
        创建指数型拓扑（Exponential Graph）
        
        每个节点 i 连接节点 i+1, i+2, i+4, i+8, ... (2的幂次步长)
        模 N 取余，确保所有节点都在范围内。
        这种拓扑在分布式计算中具有良好的扩展性（O(N log N) 边数）。
        """
        adj = np.zeros((self._num_clients, self._num_clients), dtype=int)
        for i in range(self._num_clients):
            k = 0
            while True:
                step = 1 << k  # 2^k
                j = (i + step) % self._num_clients
                if j == i:
                    break
                adj[i, j] = 1
                adj[j, i] = 1
                k += 1
                if step >= self._num_clients:
                    break
        return adj

    def _create_spectral_gap(self) -> np.ndarray:
        """
        创建指定谱隙的拓扑
        
        通过二分搜索随机图密度，找到使谱隙最接近目标值的拓扑。
        保留随机种子以保证可复现性。
        
        :return: 邻接矩阵
        """
        target = self._target_spectral_gap
        if target is None:
            target = 0.5  # 默认目标谱隙
        
        # 保存当前随机状态以便复现
        rng_state = random.getstate()
        np_rng_state = np.random.get_state()
        
        best_adj = None
        best_gap = -1.0
        best_diff = float('inf')
        
        # 二分搜索密度
        lo, hi = 0.01, 1.0
        for _ in range(20):  # 最多20次迭代
            mid = (lo + hi) / 2.0
            
            # 恢复随机状态，确保每次构建拓扑时有相同的随机性基础
            random.setstate(rng_state)
            np.random.set_state(np_rng_state)
            
            # 用当前密度构建随机拓扑
            adj = self._create_random_with_density(mid)
            gap = _compute_spectral_gap_for_adj(adj)
            
            diff = abs(gap - target)
            if diff < best_diff:
                best_diff = diff
                best_gap = gap
                best_adj = adj.copy()
            
            if gap < target:
                lo = mid  # 谱隙太小，需要增加密度
            else:
                hi = mid  # 谱隙太大，需要减小密度
            
            if hi - lo < 0.001:
                break
        
        print(f"  [谱隙拓扑] 目标谱隙={target:.4f}, 实际谱隙={best_gap:.4f}, "
              f"密度={np.sum(best_adj)/(self._num_clients*(self._num_clients-1)):.3f}")
        return best_adj

    def _create_random_with_density(self, density: float) -> np.ndarray:
        """
        按指定密度创建随机拓扑（保证连通性）
        
        :param density: 连接密度
        :return: 邻接矩阵
        """
        adj = np.zeros((self._num_clients, self._num_clients), dtype=int)
        visited = [False] * self._num_clients
        visited[0] = True
        edges_added = 0

        # 生成随机生成树（保证连通性）
        while edges_added < self._num_clients - 1:
            visited_nodes = [i for i, v in enumerate(visited) if v]
            unvisited_nodes = [i for i, v in enumerate(visited) if not v]
            if not unvisited_nodes:
                break
            v1 = random.choice(visited_nodes)
            v2 = random.choice(unvisited_nodes)
            adj[v1, v2] = 1
            adj[v2, v1] = 1
            visited[v2] = True
            edges_added += 1

        # 按密度添加额外随机边
        max_edges = self._num_clients * (self._num_clients - 1) // 2
        min_density = (self._num_clients - 1) / max(max_edges, 1)
        effective_density = max(density, min_density)
        target_edges = int(max_edges * effective_density)
        target_edges = max(target_edges, edges_added)

        attempts = 0
        max_attempts = (target_edges - edges_added) * 10
        while edges_added < target_edges and attempts < max_attempts:
            v1 = random.randint(0, self._num_clients - 1)
            v2 = random.randint(0, self._num_clients - 1)
            if v1 != v2 and adj[v1, v2] == 0:
                adj[v1, v2] = 1
                adj[v2, v1] = 1
                edges_added += 1
            attempts += 1

        return adj

    def get_neighbors(self, client_id: int) -> list:
        """
        获取指定客户端的邻居列表

        :param client_id: 客户端ID
        :return: 邻居ID列表
        """
        adj = self._adj_matrix
        return [i for i in range(self._num_clients) if adj[client_id, i] == 1]

    def get_adjacency_matrix(self) -> np.ndarray:
        """获取邻接矩阵"""
        return self._adj_matrix.copy()

    def get_num_clients(self) -> int:
        """获取客户端数量"""
        return self._num_clients

    def get_topology_type(self) -> str:
        """获取拓扑类型"""
        return self._topology_type

    def print_topology(self):
        """打印拓扑信息"""
        spectral_gap = _compute_spectral_gap_for_adj(self._adj_matrix)
        print(f"\n{'='*60}")
        print(f"通信拓扑: {self._topology_type}")
        print(f"客户端数量: {self._num_clients}")
        print(f"总边数: {np.sum(self._adj_matrix) // 2}")
        print(f"连接密度: {np.sum(self._adj_matrix) / (self._num_clients * (self._num_clients - 1)):.3f}")
        print(f"谱隙 (ρ): {spectral_gap:.4f}")
        print(f"{'='*60}")

        # 打印每个节点的邻居
        for i in range(self._num_clients):
            neighbors = self.get_neighbors(i)
            print(f"  Client {i}: {len(neighbors)}邻居 -> {neighbors}")
        print()

    def get_edge_list(self) -> List[Tuple[int, int]]:
        """获取边列表（无重复）"""
        edges = []
        for i in range(self._num_clients):
            for j in range(i + 1, self._num_clients):
                if self._adj_matrix[i, j] == 1:
                    edges.append((i, j))
        return edges

    def visualize(self, save_path: str):
        """
        可视化连接矩阵拓扑图

        :param save_path: 保存路径
        """
        import networkx as nx
        import matplotlib.pyplot as plt

        G = nx.Graph()
        G.add_nodes_from(range(self._num_clients))
        for i in range(self._num_clients):
            for j in range(i + 1, self._num_clients):
                if self._adj_matrix[i, j] == 1:
                    G.add_edge(i, j)

        plt.figure(figsize=(10, 8))
        pos = nx.spring_layout(G, seed=42)
        nx.draw_networkx_nodes(G, pos, node_color='#4488FF',
                               node_size=800, alpha=0.9)
        nx.draw_networkx_edges(G, pos, edge_color='#666666', width=2)
        nx.draw_networkx_labels(G, pos,
                                labels={i: f"Client {i}" for i in range(self._num_clients)},
                                font_size=8, font_weight='bold')
        plt.title(f"Topology: {self._topology_type} ({self._num_clients} clients)", fontsize=14)
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Topology saved at: {save_path}")


def SelectLeader(adj_matrix: np.ndarray, strategy: str = "degree",
                 leader_id: Optional[int] = None) -> int:
    """
    选举 Leader 客户端

    :param adj_matrix: 邻接矩阵
    :param strategy: 选举策略 ("degree" 最大度 / "random" 随机 / "manual" 手动指定)
    :param leader_id: 手动指定的 Leader ID（strategy="manual" 时使用）
    :return: Leader 客户端ID
    """
    num_clients = adj_matrix.shape[0]

    if strategy == "manual" and leader_id is not None:
        if 0 <= leader_id < num_clients:
            return leader_id
        else:
            raise ValueError(f"Leader ID {leader_id} 超出范围 [0, {num_clients})")

    elif strategy == "degree":
        # 选择度数最大的节点
        degrees = np.sum(adj_matrix, axis=1)
        return int(np.argmax(degrees))

    elif strategy == "random":
        return random.randint(0, num_clients - 1)

    else:
        # 默认返回0
        return 0


def SelectLeaderByDegree(adj_matrix: np.ndarray) -> int:
    """
    根据度数自动选择 Leader 客户端（度数最大的节点作为中心）

    如果多个节点度数相同，选择第一个（ID最小的）

    :param adj_matrix: 邻接矩阵
    :return: 度数最大的客户端 ID
    """
    degrees = np.sum(adj_matrix, axis=1)
    return int(np.argmax(degrees))