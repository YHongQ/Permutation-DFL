"""
BFS 树构建模块
==============
从通信拓扑图中选举一个 Leader 客户端，基于 BFS 构建最短路径树。
每个客户端通过 BFS 树找到其父节点，用于模型对齐操作。

功能：
  1. Leader 选举（随机或指定）
  2. BFS 最短路径树构建
  3. 树结构可视化（标注 Leader 和父子关系）
  4. 获取每个客户端的父节点
"""

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from typing import List, Dict, Optional, Tuple
import os
import logging


class BFSTreeBuilder:
    """
    BFS 树构建器

    从邻接矩阵构建以 Leader 为根的 BFS 最短路径树。
    用于置换对齐和 L2 对齐损失中的父子关系确定。
    """

    def __init__(self, adjacency_matrix: np.ndarray, leader_id: int = 0,
                 output_dir: str = "./", logger: Optional[logging.Logger] = None):
        """
        初始化 BFS 树构建器

        :param adjacency_matrix: 邻接矩阵 (N x N)，无向图
        :param leader_id: Leader 客户端ID（根节点），默认0
        :param output_dir: 可视化输出目录
        :param logger: 日志记录器
        """
        self._adj_matrix = adjacency_matrix.copy()
        self._num_clients = adjacency_matrix.shape[0]
        self._leader_id = leader_id
        self._output_dir = output_dir
        self._logger = logger or logging.getLogger("BFSTree")

        # BFS 树结构
        self._parent: Dict[int, int] = {}           # {child_id: parent_id}
        self._children: Dict[int, List[int]] = {}   # {parent_id: [child_id, ...]}
        self._depth: Dict[int, int] = {}            # {node_id: depth_from_leader}
        self._bfs_order: List[int] = []             # BFS 遍历顺序

        # 构建树
        self._build_bfs_tree()

    def _build_bfs_tree(self):
        """
        从 Leader 出发，使用 BFS 构建最短路径树

        算法：
        1. 从 Leader 开始，访问所有邻居
        2. 对于每个邻居，如果未访问过，则将其父节点设为当前节点
        3. 递归直到所有连通节点都被访问
        """
        visited = [False] * self._num_clients
        from collections import deque

        queue = deque([self._leader_id])
        visited[self._leader_id] = True
        self._depth[self._leader_id] = 0
        self._parent[self._leader_id] = -1  # Leader 没有父节点
        self._children[self._leader_id] = []

        while queue:
            current = queue.popleft()
            self._bfs_order.append(current)

            if current not in self._children:
                self._children[current] = []

            for neighbor in range(self._num_clients):
                if self._adj_matrix[current, neighbor] == 1 and not visited[neighbor]:
                    visited[neighbor] = True
                    self._parent[neighbor] = current
                    self._children[current].append(neighbor)
                    self._depth[neighbor] = self._depth[current] + 1
                    queue.append(neighbor)

        # 检查未访问节点（孤立节点）
        unvisited = [i for i in range(self._num_clients) if not visited[i]]
        if unvisited:
            self._logger.warning(
                f"BFS树构建：{len(unvisited)}个节点无法从Leader到达: {unvisited}"
            )

    def get_parent(self, client_id: int) -> int:
        """
        获取指定客户端在 BFS 树中的父节点

        :param client_id: 客户端ID
        :return: 父节点ID（Leader 返回 -1）
        """
        return self._parent.get(client_id, -1)

    def get_children(self, client_id: int) -> List[int]:
        """
        获取指定客户端在 BFS 树中的子节点列表

        :param client_id: 客户端ID
        :return: 子节点ID列表
        """
        return self._children.get(client_id, [])

    def get_depth(self, client_id: int) -> int:
        """
        获取指定客户端在 BFS 树中的深度

        :param client_id: 客户端ID
        :return: 深度值（Leader深度为0）
        """
        return self._depth.get(client_id, -1)

    def get_leader_id(self) -> int:
        """获取 Leader 客户端ID"""
        return self._leader_id

    def get_num_clients(self) -> int:
        """获取客户端数量"""
        return self._num_clients

    def get_parent_map(self) -> Dict[int, int]:
        """获取父子关系映射 {child: parent}"""
        return self._parent.copy()

    def get_bfs_order(self) -> List[int]:
        """获取 BFS 遍历顺序"""
        return self._bfs_order.copy()

    def print_tree(self):
        """打印树结构到控制台"""
        print(f"\n{'='*60}")
        print(f"BFS 树结构 (Leader: Client {self._leader_id})")
        print(f"{'='*60}")

        def _print_node(node_id: int, indent: int = 0):
            prefix = "  " * indent
            if node_id == self._leader_id:
                print(f"{prefix}[Leader] Client {node_id} (depth=0)")
            else:
                parent = self._parent.get(node_id, -1)
                print(f"{prefix}Client {node_id} (depth={self._depth[node_id]}, "
                      f"parent=Client {parent})")
            for child in self._children.get(node_id, []):
                _print_node(child, indent + 1)

        _print_node(self._leader_id)
        print(f"{'='*60}\n")

    def visualize(self, save_name: str = "bfs_tree.png",
                  client_names: Optional[List[str]] = None):
        """
        可视化 BFS 树结构

        :param save_name: 保存文件名
        :param client_names: 客户端名称列表（可选，用于节点标签）
        """
        G = nx.DiGraph()  # 有向图，从父节点指向子节点
        G.add_nodes_from(range(self._num_clients))

        # 添加边（父节点 → 子节点）
        for child, parent in self._parent.items():
            if parent >= 0:  # 排除 Leader 自身
                G.add_edge(parent, child)

        # 使用层级布局
        pos = self._hierarchical_layout()

        plt.figure(figsize=(14, 8))

        # 节点颜色：Leader 为红色，其他为蓝色
        node_colors = ['#FF4444' if i == self._leader_id else '#4488FF'
                       for i in range(self._num_clients)]

        # 节点标签
        if client_names:
            labels = {i: client_names[i] for i in range(self._num_clients)}
        else:
            labels = {i: f"Client {i}" for i in range(self._num_clients)}
        # 标注 Leader
        labels[self._leader_id] = f"[Leader]\n{labels[self._leader_id]}"

        nx.draw_networkx_nodes(G, pos, node_color=node_colors,
                               node_size=1200, alpha=0.9)
        nx.draw_networkx_edges(G, pos, edge_color='#666666',
                               width=2, arrows=True, arrowsize=20,
                               arrowstyle='-|>')
        nx.draw_networkx_labels(G, pos, labels=labels,
                                font_size=8, font_weight='bold')

        plt.title(f"BFS Tree (Leader: Client {self._leader_id})", fontsize=14)
        plt.axis('off')
        plt.tight_layout()

        save_path = os.path.join(self._output_dir, save_name)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"BFS Tree saved at: {save_path}")

    def _hierarchical_layout(self) -> Dict[int, Tuple[float, float]]:
        """
        生成层级布局坐标

        :return: {node_id: (x, y)} 坐标字典
        """
        pos = {}
        # 按深度分组
        depth_nodes: Dict[int, List[int]] = {}
        for node_id in range(self._num_clients):
            d = self._depth.get(node_id, -1)
            if d >= 0:
                depth_nodes.setdefault(d, []).append(node_id)

        max_depth = max(depth_nodes.keys()) if depth_nodes else 0
        for depth, nodes in depth_nodes.items():
            y = -depth  # 深度越大，越靠下
            n = len(nodes)
            for i, node in enumerate(nodes):
                x = (i - (n - 1) / 2) * 1.5 / max(1, n)
                pos[node] = (x, y)

        return pos


def visualize_bfs_tree(adj_matrix: np.ndarray, leader_id: int,
                       output_dir: str, save_name: str = "bfs_tree.png",
                       client_names: Optional[List[str]] = None):
    """
    便捷函数：构建并可视化 BFS 树

    :param adj_matrix: 邻接矩阵
    :param leader_id: Leader 客户端ID
    :param output_dir: 输出目录
    :param save_name: 保存文件名
    :param client_names: 客户端名称列表
    :return: BFSTreeBuilder 实例
    """
    builder = BFSTreeBuilder(adj_matrix, leader_id, output_dir)
    builder.visualize(save_name, client_names)
    builder.print_tree()
    return builder