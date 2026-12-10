# tests/test_svd.py
"""SVD 低秩分解平行方法测试.

覆盖:
  1. 配置层: SVDConfig 默认值/校验; resolve_method 的 svd 分支 (参数回填/幂等/互斥);
  2. 时间估计: 实测基准 + 频率反比 + 异构因子 + 高斯采样裁剪; 通信估计不受影响;
  3. 因子层: 全层分解/降序/还原/字节统计/加权平均;
  4. 客户端集成: 分解后因子落盘与邻居因子读取; checkpoint 状态兼容.

运行: cd experiment && python -m pytest tests/test_svd.py -v
"""

import os
import sys
import tempfile

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config_loader import load_config, resolve_method
from src.models import AlexCifarNet, SVHNCNN, init_model
from src.svd import (SVDConfig, average_factors, decompose_state_dict,
                     factors_byte_size, factors_to_state_dict)
from src.time_estimator import (DEVICE_FREQUENCY, estimate_comm_time,
                                estimate_svd_time)

EXPERIMENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(EXPERIMENT_DIR, "config")


# ======================================================================
# 1. 配置层
# ======================================================================

def test_svd_config_defaults_and_validation():
    cfg = SVDConfig.from_yaml()
    assert cfg.rank_ratio == pytest.approx(0.3)
    assert cfg.oversample == 10
    assert cfg.niter == 2
    assert cfg.reference_level == "High"
    assert "AlexCifarNet" in cfg.time_baseline_ms

    with pytest.raises(ValueError):
        SVDConfig.from_dict({"rank_ratio": 0})
    with pytest.raises(ValueError):
        SVDConfig.from_dict({"reference_level": "Ultra"})
    with pytest.raises(ValueError):
        SVDConfig.from_dict({"noise_std": -0.1})
    with pytest.raises(ValueError):
        SVDConfig.from_dict({"noise_clip": [2.0, 0.5]})


def test_resolve_method_svd_branch():
    cfg = load_config(os.path.join(CONFIG_DIR, "config_default.yaml"))
    cfg["method"]["name"] = "svd"
    assert resolve_method(cfg) == "svd"
    assert cfg["svd"]["enabled"] is True
    assert cfg["svd"]["params"]["rank_ratio"] == pytest.approx(0.3)
    # 幂等
    assert resolve_method(cfg) == "svd"
    # 与旧方法互斥
    assert cfg["pan"]["enabled"] is False
    assert cfg["subset_construct"]["enabled"] is False
    assert cfg["dimat"]["enabled"] is False
    assert cfg["tna"]["enabled"] is False


def test_svd_task_configs_use_new_models():
    expected = {
        "config_svd_svhn.yaml": ("SVHNCNN", "SVHN"),
        "config_svd_cifar100.yaml": ("VGG16_bn", "CIFAR100"),
        "config_svd_tinyimagenet.yaml": ("VGG16_bn", "TinyImageNet"),
    }
    for filename, (model, dataset) in expected.items():
        cfg = load_config(os.path.join(CONFIG_DIR, "config_default.yaml"),
                          os.path.join(CONFIG_DIR, filename))
        assert resolve_method(cfg) == "svd"
        assert cfg["system"]["model"] == model
        assert cfg["system"]["dataset"] == dataset


# ======================================================================
# 2. 时间估计
# ======================================================================

def test_estimate_svd_time_scales_with_device(monkeypatch):
    cfg = SVDConfig.from_dict({**SVDConfig.from_yaml().to_dict(), "noise_std": 0.0})
    monkeypatch.setattr(np.random, "normal", lambda *a, **k: 1.0)
    high = estimate_svd_time("AlexCifarNet", "High", 1.0, cfg)
    low = estimate_svd_time("AlexCifarNet", "Low", 1.0, cfg)
    slow_client = estimate_svd_time("AlexCifarNet", "High", 0.5, cfg)

    base_s = cfg.time_baseline_ms["AlexCifarNet"] / 1000.0
    assert high == pytest.approx(base_s)
    assert low == pytest.approx(base_s * DEVICE_FREQUENCY["High"] / DEVICE_FREQUENCY["Low"])
    assert slow_client == pytest.approx(base_s * 2.0)


def test_estimate_svd_time_noise_is_clipped(monkeypatch):
    cfg = SVDConfig.from_dict({**SVDConfig.from_yaml().to_dict(),
                               "noise_std": 0.5, "noise_clip": [0.5, 2.0]})
    monkeypatch.setattr(np.random, "normal", lambda *a, **k: 100.0)
    assert estimate_svd_time("LeNet", "High", 1.0, cfg) == pytest.approx(
        cfg.time_baseline_ms["LeNet"] / 1000.0 * 2.0)
    monkeypatch.setattr(np.random, "normal", lambda *a, **k: -100.0)
    assert estimate_svd_time("LeNet", "High", 1.0, cfg) == pytest.approx(
        cfg.time_baseline_ms["LeNet"] / 1000.0 * 0.5)


def test_estimate_svd_time_fallback_and_comm_unchanged(monkeypatch):
    cfg = SVDConfig.from_dict({"noise_std": 0.0,
                               "time_baseline_ms": {},
                               "fallback_per_layer_ms": 1.0,
                               "fallback_ms_per_million_params": 10.0})
    monkeypatch.setattr(np.random, "normal", lambda *a, **k: 1.0)
    fallback = estimate_svd_time("UnknownModel", "High", 1.0, cfg,
                                 num_layers=4, decomposed_params=500_000)
    assert fallback == pytest.approx((4.0 + 0.5 * 10.0) / 1000.0)
    # 通信估计公式保持原样，不受 SVD 配置影响
    assert estimate_comm_time(1_000_000, 1_000_000, 1.0) == pytest.approx(1.0)


# ======================================================================
# 3. 因子层
# ======================================================================

def test_decompose_all_conv_linear_layers_descending_and_restore():
    model = init_model("SVHNCNN", 10, 3, image_dim=32)
    cfg = {"rank_ratio": 0.3, "oversample": 10, "niter": 2}
    factors = decompose_state_dict(model, cfg)

    specs = [(name, tuple(mod.weight.shape))
             for name, mod in model.named_modules()
             if isinstance(mod, (torch.nn.Conv2d, torch.nn.Linear))]
    assert set(factors["matrices"]) == {name + ".weight" for name, _ in specs}
    assert factors_byte_size(factors) > 0

    for name, (u, s, v) in factors["matrices"].items():
        assert torch.all(s[:-1] >= s[1:]), f"{name}: 奇异值非降序"
        k = max(1, int(np.ceil(0.3 * min(u.shape[0], v.shape[0]))))
        assert len(s) >= k

    restored = factors_to_state_dict(factors, model.state_dict())
    assert set(restored) == set(model.state_dict())
    for name, (u, s, v) in factors["matrices"].items():
        w_ref = model.state_dict()[name].float().reshape(u.shape[0], v.shape[0])
        w_hat = (u * s) @ v.t()
        # 随机权重本身并不低秩, 30% 截断的理论重建误差就可能很高;
        # 正确口径是与同样保留 q 个分量的精确 SVD 最优误差比较.
        q = len(s)
        sing = torch.linalg.svdvals(w_ref)
        best_rel = (torch.linalg.norm(sing[q:]) / torch.linalg.norm(sing)).item()
        rel = (torch.linalg.norm(w_hat - w_ref) / torch.linalg.norm(w_ref)).item()
        assert rel <= best_rel * 1.2 + 0.05, (
            f"{name}: 低秩重建 {rel:.3f} 明显差于 q={q} 的最优误差 {best_rel:.3f}")


def test_average_factors_and_aux():
    m = AlexCifarNet(num_classes=10)
    cfg = {"rank_ratio": 0.3, "oversample": 10, "niter": 2}
    f1 = decompose_state_dict(m, cfg)
    f2 = decompose_state_dict(m, cfg)
    avg = average_factors([f1, f2], [0.5, 0.5])
    for key in f1["matrices"]:
        u1, s1, v1 = f1["matrices"][key]
        u2, s2, v2 = f2["matrices"][key]
        ua, sa, va = avg["matrices"][key]
        # svd_lowrank 带随机初始化, 两次分解的 U/V 不逐位相同;
        # 断言平均结果确实落在两次分解之间.
        torch.testing.assert_close(ua, (u1 + u2) / 2, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(sa, (s1 + s2) / 2, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(va, (v1 + v2) / 2, rtol=1e-4, atol=1e-5)
    restored = factors_to_state_dict(avg, m.state_dict())
    assert set(restored) == set(m.state_dict())
    with pytest.raises(ValueError):
        average_factors([], [])


# ======================================================================
# 4. 客户端集成
# ======================================================================

def test_client_svd_config_and_checkpoint_state():
    from src.client import AsyncDFLClient
    from src.communication import NeighborInfo

    cfg = load_config(os.path.join(CONFIG_DIR, "config_default.yaml"),
                      os.path.join(CONFIG_DIR, "config_svd_svhn.yaml"))
    resolve_method(cfg)  # run_experiment.py 在装配前会调用
    client = AsyncDFLClient(
        client_id=0, model_name="SVHNCNN", dataset_name="SVHN",
        batch_size=128, num_local_epoch=1, lr=0.01, momentum=0.9,
        device=torch.device("cpu"), config=cfg,
        result_dir=tempfile.mkdtemp(prefix="svd_test_", dir="/mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/tmp"),
        init_seed=42, verbose=False)
    svd_cfg = cfg["svd"]["params"]
    client.set_svd_config(svd_cfg, enabled=True)
    assert client._svd_enabled is True

    # 有训练轮次: 分解时间估计非零; DSpodFL 本轮不训练: 清零而不复用旧值.
    assert client.simulate_svd_time() > 0
    assert client._last_svd_time > 0
    client._dspodfl_enabled = True
    client._v_i_k = 0
    assert client.simulate_svd_time() == 0.0
    assert client._last_svd_time == 0.0
    client._dspodfl_enabled = False

    factors = client.decompose_to_svd()
    assert factors and "matrices" in factors
    assert client.get_svd_factors() is factors
    assert client._last_svd_factor_bytes > 0

    with tempfile.TemporaryDirectory(dir="/mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/tmp") as td:
        path = os.path.join(td, "factors.pt")
        torch.save(factors, path)
        info = NeighborInfo(sender_id=1, data_num=100, recv_time=0.0,
                            comm_round=0, svd_factor_path=path)
        loaded = client.load_neighbor_factors(info)
        assert set(loaded["matrices"]) == set(factors["matrices"])

    state = client.get_state()
    assert state["svd_enabled"] is True
    assert state["svd_cfg"]["rank_ratio"] == pytest.approx(0.3)

    client2 = AsyncDFLClient(
        client_id=1, model_name="SVHNCNN", dataset_name="SVHN",
        batch_size=128, num_local_epoch=1, lr=0.01, momentum=0.9,
        device=torch.device("cpu"), config=cfg,
        result_dir=tempfile.mkdtemp(prefix="svd_test_", dir="/mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/tmp"),
        init_seed=43, verbose=False)
    client2.load_state(state)
    assert client2._svd_enabled is True
    assert client2._svd_cfg["rank_ratio"] == pytest.approx(0.3)
