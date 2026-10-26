"""AnchorSelector 单元测试: local / random / medoid / bfs 选取逻辑."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
import pytest

import src.aligners.target_selector as ts
from src.aligners.target_selector import (
    LocalSelector, RandomSelector, MedoidSelector, BFSSelector,
    build_anchor_selector, pairwise_alignment_cost,
)


# ----------------------------------------------------------------------
# Local / Random
# ----------------------------------------------------------------------
def test_local_selector_always_local():
    sel = LocalSelector()
    m = nn.Linear(2, 2)
    assert sel.select(m, [nn.Linear(2, 2) for _ in range(3)], torch.zeros(1, 1)) == -1
    # 无邻居时也返回 -1
    assert sel.select(m, [], torch.zeros(1, 1)) == -1


def test_random_selector_range_and_reproducible():
    sel = RandomSelector()
    m = nn.Linear(2, 2)
    nbs = [nn.Linear(2, 2) for _ in range(4)]
    x = torch.zeros(1, 1)
    # 区间内合法
    for _ in range(50):
        idx = sel.select(m, nbs, x, rng_state=12345)
        assert -1 <= idx < len(nbs)
    # 同种子可复现
    a = [sel.select(m, nbs, x, rng_state=777 + r) for r in range(5)]
    b = [sel.select(m, nbs, x, rng_state=777 + r) for r in range(5)]
    assert a == b
    # 无邻居时回退 -1
    assert sel.select(m, [], x, rng_state=1) == -1


def test_build_anchor_selector_dispatch():
    class Cfg:
        align_target = "local"
        bfs_root_node = -1
    assert isinstance(build_anchor_selector(Cfg()), LocalSelector)
    Cfg.align_target = "random"
    assert isinstance(build_anchor_selector(Cfg()), RandomSelector)
    Cfg.align_target = "medoid"
    assert isinstance(build_anchor_selector(Cfg()), MedoidSelector)
    Cfg.align_target = "bfs"
    assert isinstance(build_anchor_selector(Cfg()), BFSSelector)
    Cfg.align_target = "unknown"
    with pytest.raises(ValueError):
        build_anchor_selector(Cfg())


# ----------------------------------------------------------------------
# pairwise_alignment_cost 基本性质
# ----------------------------------------------------------------------
def test_pairwise_cost_symmetric_and_self():
    torch.manual_seed(0)
    m1 = nn.Sequential(nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, 3))
    m2 = nn.Sequential(nn.Linear(4, 6), nn.ReLU(), nn.Linear(6, 3))
    with torch.no_grad():
        for p in m2.parameters():
            p.copy_(p + 0.1 * torch.randn_like(p))
    x = torch.randn(32, 4)
    a1 = ts.extract_layer_activations(m1, x)
    a2 = ts.extract_layer_activations(m2, x)
    c12 = pairwise_alignment_cost(a1, a2)
    c21 = pairwise_alignment_cost(a2, a1)
    assert np.isclose(c12, c21, atol=1e-5), "代价应方向对称"
    # 自代价 (matched_sum 最大) 应比异模型代价更负 (更相似)
    c11 = pairwise_alignment_cost(a1, a1)
    assert c11 < c12, "自相似代价应小于异模型代价"


# ----------------------------------------------------------------------
# Medoid 选中"最中心"候选 (控制代价矩阵)
# ----------------------------------------------------------------------
def test_medoid_selector_picks_central(monkeypatch):
    # 4 候选; 候选 2 为几何中位数 (到其余距离最小); 候选 0 为离群点
    C = np.array([
        [0.0, 9.0, 8.0, 9.0],
        [9.0, 0.0, 2.0, 3.0],
        [8.0, 2.0, 0.0, 1.0],
        [9.0, 3.0, 1.0, 0.0],
    ])
    models = [nn.Linear(2, 2) for _ in range(4)]
    idmap = {id(m): i for i, m in enumerate(models)}

    def fake_extract(model, x):
        return {"__i__": id(model)}

    def fake_cost(act_i, act_j):
        i = idmap[act_i["__i__"]]
        j = idmap[act_j["__i__"]]
        return float(C[i, j])

    monkeypatch.setattr(ts, "extract_layer_activations", fake_extract)
    monkeypatch.setattr(ts, "pairwise_alignment_cost", fake_cost)

    sel = MedoidSelector(device=torch.device("cpu"))
    # cands = [local=models[0], models[1], models[2], models[3]]
    # 候选 2 (中心) 对应邻居下标 1
    out = sel.select(models[0], models[1:4], torch.zeros(1, 1))
    assert out == 1, f"medoid 应选中最中心候选 (邻居下标 1), 实际: {out}"


def test_medoid_selector_no_neighbors():
    sel = MedoidSelector(device=torch.device("cpu"))
    m = nn.Linear(2, 2)
    assert sel.select(m, [], torch.zeros(1, 1)) == -1


# ----------------------------------------------------------------------
# BFS 根节点映射
# ----------------------------------------------------------------------
def test_bfs_selector_root_mapping():
    # 指定根 = 邻居 2
    sel = BFSSelector(bfs_root_node=2)
    m = nn.Linear(2, 2)
    nbs = [nn.Linear(2, 2) for _ in range(4)]
    x = torch.zeros(1, 1)
    out = sel.select(m, nbs, x, client_id=0, neighbor_ids=[1, 2, 3, 4])
    assert out == 1, "根=邻居2 应映射到邻居下标 1"

    # 根 = 本地
    sel2 = BFSSelector(bfs_root_node=5)
    out2 = sel2.select(m, nbs, x, client_id=5, neighbor_ids=[1, 2, 3, 4])
    assert out2 == -1

    # 根未提供(-1) + 样本最多者 = 邻居下标 2 (client_id=3, size 100)
    sel3 = BFSSelector(bfs_root_node=-1)
    sc = {0: 10, 1: 20, 2: 30, 3: 100, 4: 40}
    out3 = sel3.select(m, nbs, x, client_id=0, neighbor_ids=[1, 2, 3, 4],
                       sample_counts=sc)
    assert out3 == 2, "样本最多者 client_id=3 在 neighbor_ids[2], 应映射到邻居下标 2"

    # 根不可达 -> 回退本地
    sel4 = BFSSelector(bfs_root_node=99)
    out4 = sel4.select(m, nbs, x, client_id=0, neighbor_ids=[1, 2, 3, 4])
    assert out4 == -1
