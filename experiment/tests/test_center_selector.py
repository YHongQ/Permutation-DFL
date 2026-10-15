# tests/test_center_selector.py
"""中心节点选取测试."""
import numpy as np
from src.aligners.center_selector import select_center


def test_star_center_is_hub():
    """星形拓扑的中心应选到 hub (节点 0)."""
    adj = np.array([
        [0, 1, 1, 1, 1],
        [1, 0, 0, 0, 0],
        [1, 0, 0, 0, 0],
        [1, 0, 0, 0, 0],
        [1, 0, 0, 0, 0],
    ])
    train_sizes = [100, 200, 200, 200, 200]
    center = select_center(adj, train_sizes)
    assert center == 0


def test_chain_center_is_middle():
    """链式拓扑的中心应选到中间节点."""
    adj = np.array([
        [0, 1, 0, 0, 0],
        [1, 0, 1, 0, 0],
        [0, 1, 0, 1, 0],
        [0, 0, 1, 0, 1],
        [0, 0, 0, 1, 0],
    ])
    train_sizes = [100] * 5
    center = select_center(adj, train_sizes)
    assert center == 2  # 中间节点


def test_tie_break_by_train_size():
    """距离相同时, 样本数大的优先."""
    adj = np.array([
        [0, 1, 0, 0],
        [1, 0, 1, 0],
        [0, 1, 0, 1],
        [0, 0, 1, 0],
    ])
    train_sizes = [100, 500, 100, 100]  # 节点 1 样本最大
    center = select_center(adj, train_sizes)
    assert center == 1
