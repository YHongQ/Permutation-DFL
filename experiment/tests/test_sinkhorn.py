# tests/test_sinkhorn.py
"""Sinkhorn OT 求解器单元测试."""
import torch
from src.aligners.sinkhorn import sinkhorn_assignment, sinkhorn_to_permutation


def test_sinkhorn_identity_square():
    d = 5
    C = -torch.eye(d) * 10  # 对角线代价最小
    T = sinkhorn_assignment(C, n_iter=200, eps=0.5)
    assert T.shape == (d, d)
    # 对角线应为该行最大值
    for i in range(d):
        assert T[i, i] >= T[i].max() - 0.1


def test_sinkhorn_rectangular():
    C = torch.randn(4, 6)
    T = sinkhorn_assignment(C, n_iter=100, eps=0.05)
    assert T.shape == (4, 6)
    row_sums = T.sum(dim=1)
    assert torch.all(row_sums <= 1.0)


def test_sinkhorn_to_permutation():
    T = torch.tensor([[0.9, 0.05, 0.05],
                      [0.05, 0.9, 0.05],
                      [0.05, 0.05, 0.9]])
    match = sinkhorn_to_permutation(T)
    assert match.tolist() == [0, 1, 2]


def test_sinkhorn_to_permutation_partial():
    T = torch.tensor([[0.1, 0.8],
                      [0.7, 0.2]])
    match = sinkhorn_to_permutation(T)
    assert match[0] == 1
    assert match[1] == 0
