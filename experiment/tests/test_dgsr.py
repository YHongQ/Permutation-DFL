"""DGSR（聚合后重置敏感神经元）单元测试（CPU 可跑）。

覆盖：5 个超参的 roundtrip、重置比例与衰减曲线、神经元切片、种子确定性、
重置只触碰目标神经元、一批前向的激活变化、按邻居分布偏差调整初始比例。

运行: conda run --no-capture-output -n Py310 python -m pytest tests/test_dgsr.py -v
"""
import os

import numpy as np
import pytest
import torch

from src.client import AsyncDFLClient
from src.config_loader import load_config, resolve_method
from src.dgsr import (
    DGSRConfig, activation_changes, build_probe, build_reset_plan, derive_seed,
    reset_unit, sensitive_units,
)
from src.dgsr.config import DEFAULT_DGSR_CONFIG_PATH, D_REF
from src.models import init_model

EXPERIMENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def small_cfg():
    return DGSRConfig.from_dict({
        "r_sub": 4, "reset_ratio_max": 0.2, "decay_power": 2.0,
        "probe_size": 8, "sensitive_threshold": 0.02,
    })


def test_config_yaml_roundtrip(small_cfg):
    assert os.path.exists(DEFAULT_DGSR_CONFIG_PATH)
    full = DGSRConfig.from_yaml()
    assert 0.0 < full.reset_ratio_max <= 1.0
    assert full.r_sub >= 1 and full.decay_power > 0
    assert set(small_cfg.to_dict()) == {
        "r_sub", "reset_ratio_max", "decay_power", "probe_size",
        "sensitive_threshold"}
    assert DGSRConfig.from_dict(small_cfg.to_dict()).to_dict() == small_cfg.to_dict()


def test_ratio_and_decay_curve(small_cfg):
    # 初始比例 = 上限 × min(1, 偏差/0.5)，始终落在 0~1
    assert small_cfg.initial_ratio(0.0) == 0.0
    assert np.isclose(small_cfg.initial_ratio(D_REF), small_cfg.reset_ratio_max)
    assert np.isclose(small_cfg.initial_ratio(1.0), small_cfg.reset_ratio_max)
    assert 0.0 <= small_cfg.initial_ratio(0.2) <= small_cfg.reset_ratio_max

    # gamma(t) = (1 - t/r_sub)^2：前期快、后期慢，t>=r_sub 时为 0
    assert np.isclose(small_cfg.decay_factor(0), 1.0)
    g1, g2, g3 = (small_cfg.decay_factor(t) for t in (1, 2, 3))
    assert g1 > g2 > g3 > 0.0
    # 前半段绝对下降 > 后半段（前期缩减快、后期缩减慢）
    assert (1.0 - g2) > (g2 - small_cfg.decay_factor(4))
    assert small_cfg.decay_factor(4) == 0.0
    assert small_cfg.decay_factor(100) == 0.0


def test_reset_units_and_reader_slices():
    model = init_model("AlexCifarNet", 10, 3, image_dim=32)
    plan = build_reset_plan(model)
    # 输出层 classifier.4 被排除；其余 4 层可重置
    assert [(l.layer_name, l.n_units) for l in plan.layers] == [
        ("features.0", 64), ("features.4", 64),
        ("classifier.0", 384), ("classifier.2", 192),
    ]
    assert [l.units[0].in_cost for l in plan.layers] == [76, 1601, 4097, 385]
    first = plan.layers[0].units[3]
    roles = {role for _, _, role in first.slices}
    assert roles == {"row", "col"}
    col_key, col_slice, role = next(s for s in first.slices if s[2] == "col")
    assert col_key == "features.4.weight" and role == "col"
    assert col_slice[1] == slice(3, 4)
    assert plan.total_params == sum(p.numel() for p in model.parameters())


def test_seed_determinism():
    a = derive_seed(1114, 5, 2, 3)
    assert a == derive_seed(1114, 5, 2, 3)
    assert a != derive_seed(1114, 6, 2, 3)   # 轮次不同 → 新随机特征
    assert a != derive_seed(1114, 5, 2, 4)   # 神经元不同
    assert 0 <= a < 2 ** 64


def test_reset_unit_only_touches_target():
    model = init_model("AlexCifarNet", 10, 3, image_dim=32)
    plan = build_reset_plan(model)
    before_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    before_w = model.state_dict()["classifier.0.weight"].detach().clone()
    before_reader = model.state_dict()["classifier.2.weight"].detach().clone()
    unit = plan.layers[2].units[3]

    written = reset_unit(model, unit, derive_seed(1114, 5, 2, 3))
    assert written == 4097
    assert not torch.equal(before_w[3], model.state_dict()["classifier.0.weight"][3])
    assert torch.equal(before_w[4], model.state_dict()["classifier.0.weight"][4])
    assert torch.count_nonzero(model.state_dict()["classifier.0.bias"][3]) == 0
    assert torch.count_nonzero(model.state_dict()["classifier.2.weight"][:, 3]) == 0
    assert torch.equal(before_reader[:, 4], model.state_dict()["classifier.2.weight"][:, 4])

    # 同一 (基准种子, 轮次, 层, 神经元) 在另一客户端得到逐比特相同参数
    other = init_model("AlexCifarNet", 10, 3, image_dim=32)
    other.load_state_dict(before_state)
    other_plan = build_reset_plan(other)
    reset_unit(other, other_plan.layers[2].units[3],
               derive_seed(1114, 5, 2, 3))
    for key in ("classifier.0.weight", "classifier.0.bias", "classifier.2.weight"):
        assert torch.equal(model.state_dict()[key], other.state_dict()[key])


def test_forward_activation_changes(small_cfg):
    pre = init_model("AlexCifarNet", 10, 3, image_dim=32)
    post = init_model("AlexCifarNet", 10, 3, image_dim=32)
    x = torch.randn(8, 3, 32, 32)
    device = torch.device("cpu")
    plan = build_reset_plan(post)

    changes = activation_changes(pre, post, x, plan, small_cfg, device)
    assert len(changes) == 704
    sensitive = sensitive_units(changes, small_cfg.sensitive_threshold)
    assert all(value > small_cfg.sensitive_threshold for _, value in sensitive)
    assert [v for _, v in sensitive] == sorted([v for _, v in sensitive], reverse=True)


def test_client_adapts_initial_ratio_to_neighbor_distribution(tmp_path):
    default_yaml = os.path.join(EXPERIMENT_DIR, "config", "config_default.yaml")
    cfg = load_config(default_yaml, None)
    cfg["system"]["device"] = "cpu"
    cfg["system"]["num_round"] = 10
    cfg["method"] = {"name": "dgsr"}
    cfg["algorithm"] = "dfedavg"
    cfg.setdefault("dgsr", {})
    cfg["dgsr"]["probe_size"] = 8
    resolve_method(cfg)

    client = AsyncDFLClient(
        client_id=0, model_name="AlexCifarNet", dataset_name="CIFAR10",
        batch_size=2, num_local_epoch=1, lr=0.01, momentum=0.9,
        device=torch.device("cpu"), config=cfg, result_dir=str(tmp_path),
        init_seed=1114, verbose=False)
    dist = np.array([[800, 100, 100] + [0] * 7,
                     [100, 800, 100] + [0] * 7], dtype=np.float64)
    client.set_dgsr_config(cfg["dgsr"]["params"], True,
                           class_distribution=dist, neighbor_ids=[1],
                           base_seed=1114)
    p = dist[0] / dist[0].sum()
    p_bar = dist[1] / dist[1].sum()
    expected_dk = 0.5 * float(np.abs(p - p_bar).sum())
    dc = DGSRConfig.from_dict(cfg["dgsr"]["params"])
    assert np.isclose(client._dgsr_dk, expected_dk)
    assert np.isclose(client._dgsr_initial_ratio, dc.initial_ratio(expected_dk))

    # 无分布信息时取满上限
    client.set_dgsr_config(cfg["dgsr"]["params"], True,
                           class_distribution=None, neighbor_ids=[],
                           base_seed=1114)
    assert np.isclose(client._dgsr_initial_ratio, dc.reset_ratio_max)
