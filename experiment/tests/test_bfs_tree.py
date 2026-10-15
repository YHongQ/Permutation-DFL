# tests/test_bfs_tree.py
"""BFS 树构建测试."""
import numpy as np
from src.aligners.bfs_tree import BFSTreeAligner


def test_star_tree_parent():
    """星形拓扑, 中心 0, 其他节点父节点应为 0."""
    adj = np.array([
        [0, 1, 1, 1],
        [1, 0, 0, 0],
        [1, 0, 0, 0],
        [1, 0, 0, 0],
    ])
    aligner = BFSTreeAligner(adj, center=0, train_sizes=[100]*4)
    parent = aligner.parent
    assert parent[0] is None  # 根
    assert parent[1] == 0
    assert parent[2] == 0
    assert parent[3] == 0


def test_chain_tree_parent():
    """链式拓扑 0-1-2-3, 中心 2, 树应为 2→1, 2→3, 1→0."""
    adj = np.array([
        [0, 1, 0, 0],
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [0, 0, 1, 0],
    ])
    aligner = BFSTreeAligner(adj, center=2, train_sizes=[100]*4)
    parent = aligner.parent
    assert parent[2] is None
    assert parent[1] == 2
    assert parent[3] == 2
    assert parent[0] == 1


def test_get_parent_id_root():
    """根节点的 parent 为 None."""
    adj = np.array([[0, 1], [1, 0]])
    aligner = BFSTreeAligner(adj, center=0, train_sizes=[100, 100])
    assert aligner.get_parent_id(0) is None
    assert aligner.get_parent_id(1) == 0


def test_align_neighbor_root_returns_none():
    """根节点对齐邻居应返回 None (跳过)."""
    adj = np.array([[0, 1], [1, 0]])
    aligner = BFSTreeAligner(adj, center=0, train_sizes=[100, 100])
    import torch
    from src.models import init_model
    model = init_model("AlexCifarNet", 10, 3)
    result = aligner.align_neighbor(
        client_id=0,  # 根节点
        neighbor_model=model,
        prune_mask=None,
        mailbox=None)
    assert result is None
