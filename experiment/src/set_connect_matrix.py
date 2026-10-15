# src/set_connect_matrix.py
"""邻接矩阵构建模块（迁移自 Energy_DFL，去除 Leader 选举）.

支持拓扑类型:
  fully_connected / ring / star / grid / random / exp / spectral_gap / custom
所有拓扑保证图连通.
"""

import math
import random
import numpy as np
from typing import List, Optional, Tuple


def _compute_spectral_gap_for_adj(adj_matrix: np.ndarray) -> float:
    """计算 Metropolis-Hastings 混合矩阵谱隙."""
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
    return float(1.0 - max(abs(lambda_2), abs(lambda_N)))


class ConnectivityMatrix:
    """邻接矩阵构建器."""

    def __init__(self, num_clients: int, topology_type: str = "random",
                 connected_matrix_density: float = 0.2,
                 grid_rows: Optional[int] = None, grid_cols: Optional[int] = None,
                 target_spectral_gap: Optional[float] = None,
                 seed: Optional[int] = None):
        self._num_clients = num_clients
        self._topology_type = topology_type
        self._density = connected_matrix_density
        self._grid_rows = grid_rows
        self._grid_cols = grid_cols
        self._target_spectral_gap = target_spectral_gap
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        self._adj_matrix = self._build_adjacency_matrix()

    def _build_adjacency_matrix(self) -> np.ndarray:
        t = self._topology_type
        if t == "fully_connected": return self._create_fully_connected()
        if t == "ring":            return self._create_ring()
        if t == "star":            return self._create_star()
        if t == "grid":            return self._create_grid()
        if t == "random":          return self._create_random()
        if t == "exp":             return self._create_exp()
        if t == "spectral_gap":    return self._create_spectral_gap()
        if t == "custom":          return self._create_fully_connected()
        raise ValueError(f"不支持的拓扑类型: {t}")

    def _create_fully_connected(self) -> np.ndarray:
        adj = np.ones((self._num_clients, self._num_clients), dtype=int)
        np.fill_diagonal(adj, 0)
        return adj

    def _create_ring(self) -> np.ndarray:
        adj = np.zeros((self._num_clients, self._num_clients), dtype=int)
        for i in range(self._num_clients):
            adj[i, (i + 1) % self._num_clients] = 1
            adj[i, (i - 1) % self._num_clients] = 1
        return adj

    def _create_star(self) -> np.ndarray:
        adj = np.zeros((self._num_clients, self._num_clients), dtype=int)
        for i in range(1, self._num_clients):
            adj[0, i] = 1
            adj[i, 0] = 1
        return adj

    def _create_grid(self) -> np.ndarray:
        if self._grid_rows is None or self._grid_cols is None:
            self._grid_cols = int(math.ceil(math.sqrt(self._num_clients)))
            self._grid_rows = int(math.ceil(self._num_clients / self._grid_cols))
        adj = np.zeros((self._num_clients, self._num_clients), dtype=int)
        rows, cols = self._grid_rows, self._grid_cols
        for r in range(rows):
            for c in range(cols):
                node = r * cols + c
                if node >= self._num_clients: continue
                if r > 0:
                    up = (r - 1) * cols + c
                    if up < self._num_clients:
                        adj[node, up] = adj[up, node] = 1
                if r < rows - 1:
                    down = (r + 1) * cols + c
                    if down < self._num_clients:
                        adj[node, down] = adj[down, node] = 1
                if c > 0:
                    left = r * cols + (c - 1)
                    if left < self._num_clients:
                        adj[node, left] = adj[left, node] = 1
                if c < cols - 1:
                    right = r * cols + (c + 1)
                    if right < self._num_clients:
                        adj[node, right] = adj[right, node] = 1
        return adj

    def _create_random(self) -> np.ndarray:
        adj = np.zeros((self._num_clients, self._num_clients), dtype=int)
        visited = [False] * self._num_clients
        visited[0] = True
        edges_added = 0
        # 生成树
        while edges_added < self._num_clients - 1:
            vs = [i for i, v in enumerate(visited) if v]
            us = [i for i, v in enumerate(visited) if not v]
            if not us: break
            v1 = random.choice(vs); v2 = random.choice(us)
            adj[v1, v2] = adj[v2, v1] = 1
            visited[v2] = True
            edges_added += 1
        # 加额外边
        max_edges = self._num_clients * (self._num_clients - 1) // 2
        min_density = (self._num_clients - 1) / max(max_edges, 1)
        eff = max(self._density, min_density)
        target = max(int(max_edges * eff), edges_added)
        attempts = 0
        while edges_added < target and attempts < (target - edges_added) * 10:
            v1 = random.randint(0, self._num_clients - 1)
            v2 = random.randint(0, self._num_clients - 1)
            if v1 != v2 and adj[v1, v2] == 0:
                adj[v1, v2] = adj[v2, v1] = 1
                edges_added += 1
            attempts += 1
        # 确保非二分图（生成树必为二分图，需在同分区内加一条边以形成奇环）
        # 否则 matrix_power(adj, n-1) 在同分区顶点间为 0（连通性检查会失败）
        self._ensure_non_bipartite(adj)
        return adj

    def _ensure_non_bipartite(self, adj: np.ndarray):
        """若图为二分图，则在同分区内加一条边以破坏二分性（形成奇环）."""
        n = self._num_clients
        # BFS 二着色
        color = [-1] * n
        color[0] = 0
        queue = [0]
        is_bipartite = True
        while queue and is_bipartite:
            u = queue.pop(0)
            for v in range(n):
                if adj[u, v] == 1:
                    if color[v] == -1:
                        color[v] = 1 - color[u]
                        queue.append(v)
                    elif color[v] == color[u]:
                        is_bipartite = False
                        break
        if not is_bipartite:
            return  # 已含奇环
        # 在同分区内找一对未连接顶点加边
        partition_a = [i for i in range(n) if color[i] == 0]
        partition_b = [i for i in range(n) if color[i] == 1]
        for partition in (partition_a, partition_b):
            for i in range(len(partition)):
                for j in range(i + 1, len(partition)):
                    u, v = partition[i], partition[j]
                    if adj[u, v] == 0:
                        adj[u, v] = adj[v, u] = 1
                        return

    def _create_exp(self) -> np.ndarray:
        adj = np.zeros((self._num_clients, self._num_clients), dtype=int)
        for i in range(self._num_clients):
            k = 0
            while True:
                step = 1 << k
                j = (i + step) % self._num_clients
                if j == i: break
                adj[i, j] = adj[j, i] = 1
                k += 1
                if step >= self._num_clients: break
        return adj

    def _create_spectral_gap(self) -> np.ndarray:
        target = self._target_spectral_gap or 0.5
        rng_state = random.getstate()
        np_rng = np.random.get_state()
        best_adj, best_diff = None, float('inf')
        lo, hi = 0.01, 1.0
        for _ in range(20):
            mid = (lo + hi) / 2
            random.setstate(rng_state); np.random.set_state(np_rng)
            adj = self._create_random_with_density(mid)
            gap = _compute_spectral_gap_for_adj(adj)
            diff = abs(gap - target)
            if diff < best_diff:
                best_diff, best_adj = diff, adj.copy()
            if gap < target: lo = mid
            else: hi = mid
            if hi - lo < 0.001: break
        return best_adj

    def _create_random_with_density(self, density: float) -> np.ndarray:
        adj = np.zeros((self._num_clients, self._num_clients), dtype=int)
        visited = [False] * self._num_clients
        visited[0] = True
        edges_added = 0
        while edges_added < self._num_clients - 1:
            vs = [i for i, v in enumerate(visited) if v]
            us = [i for i, v in enumerate(visited) if not v]
            if not us: break
            v1 = random.choice(vs); v2 = random.choice(us)
            adj[v1, v2] = adj[v2, v1] = 1
            visited[v2] = True
            edges_added += 1
        max_edges = self._num_clients * (self._num_clients - 1) // 2
        min_density = (self._num_clients - 1) / max(max_edges, 1)
        eff = max(density, min_density)
        target = max(int(max_edges * eff), edges_added)
        attempts = 0
        while edges_added < target and attempts < (target - edges_added) * 10:
            v1 = random.randint(0, self._num_clients - 1)
            v2 = random.randint(0, self._num_clients - 1)
            if v1 != v2 and adj[v1, v2] == 0:
                adj[v1, v2] = adj[v2, v1] = 1
                edges_added += 1
            attempts += 1
        return adj

    def get_neighbors(self, client_id: int) -> list:
        return [i for i in range(self._num_clients) if self._adj_matrix[client_id, i] == 1]

    def get_adjacency_matrix(self) -> np.ndarray:
        return self._adj_matrix.copy()

    def get_num_clients(self) -> int:
        return self._num_clients

    def get_topology_type(self) -> str:
        return self._topology_type

    def get_edge_list(self) -> List[Tuple[int, int]]:
        edges = []
        for i in range(self._num_clients):
            for j in range(i + 1, self._num_clients):
                if self._adj_matrix[i, j] == 1:
                    edges.append((i, j))
        return edges

    def print_topology(self):
        gap = _compute_spectral_gap_for_adj(self._adj_matrix)
        print(f"\n{'='*60}")
        print(f"通信拓扑: {self._topology_type}")
        print(f"客户端数量: {self._num_clients}")
        print(f"总边数: {np.sum(self._adj_matrix) // 2}")
        print(f"谱隙 (ρ): {gap:.4f}")
        print(f"{'='*60}")
        for i in range(self._num_clients):
            print(f"  Client {i}: {len(self.get_neighbors(i))} 邻居 -> {self.get_neighbors(i)}")

    def visualize(self, save_path: str):
        """可视化拓扑图."""
        import networkx as nx
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        G = nx.Graph()
        G.add_nodes_from(range(self._num_clients))
        for i in range(self._num_clients):
            for j in range(i + 1, self._num_clients):
                if self._adj_matrix[i, j] == 1:
                    G.add_edge(i, j)
        plt.figure(figsize=(10, 8))
        pos = nx.spring_layout(G, seed=42)
        nx.draw_networkx_nodes(G, pos, node_color='#4488FF', node_size=800, alpha=0.9)
        nx.draw_networkx_edges(G, pos, edge_color='#666666', width=2)
        nx.draw_networkx_labels(G, pos,
                                labels={i: f"C{i}" for i in range(self._num_clients)},
                                font_size=8, font_weight='bold')
        plt.title(f"Topology: {self._topology_type} ({self._num_clients} clients)", fontsize=14)
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Topology saved at: {save_path}")
