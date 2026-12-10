# tests/test_svd.py
"""SVD 低秩分解平行方法测试.

覆盖:
  1. 配置层: SVDConfig 默认值/校验; resolve_method 的 svd 分支 (参数回填/幂等/互斥);
  2. 时间估计: 实测基准 + 频率反比 + 异构因子 + 高斯采样裁剪; 通信估计不受影响;
  3. 因子层: 全层分解/降序/还原/字节统计/加权平均;
  4. 客户端集成: 分解后因子落盘与邻居因子读取; checkpoint 状态兼容.

运行: cd experiment && python -m pytest tests/test_svd.py -v
"""

import json
import os
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config_loader import load_config, resolve_method
from src.models import AlexCifarNet, SVHNCNN, init_model
from src.svd import (SVDConfig, average_factors, decompose_state_dict,
                     factors_byte_size, factors_to_state_dict,
                     resolve_time_ratio)
from src.svd.calibration import time_callable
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
    assert cfg.benchmark["warmup_train"] == 10
    assert cfg.benchmark["repeat_train"] == 50
    assert cfg.benchmark["discard_first_train"] == 5
    assert cfg.benchmark["strict_gpu_idle"] is True
    assert cfg.benchmark["gpu_busy_policy"] == "abort"
    assert cfg.benchmark["allow_idle_gpu_selection"] is True
    assert cfg.benchmark["gpu_require_same_model"] is False
    assert cfg.time_ratio["default"] == pytest.approx(10.940607701304)
    assert cfg.time_ratio["by_task"]["CIFAR10+AlexCifarNet"] == pytest.approx(10.940607701304)
    assert cfg.time_ratio["by_task"]["TinyImageNet+ResNet8"] == pytest.approx(2.338115389224)

    with pytest.raises(ValueError):
        SVDConfig.from_dict({"time_ratio": {"default": 0}})
    with pytest.raises(ValueError):
        SVDConfig.from_dict({"time_ratio": {"by_task": {"X+Y": -1.0}}})
    with pytest.raises(ValueError):
        SVDConfig.from_dict({"benchmark": {"gpu_busy_policy": "ignore"}})
    with pytest.raises(ValueError):
        SVDConfig.from_dict({"rank_ratio": 0})
    with pytest.raises(ValueError):
        SVDConfig.from_dict({"reference_level": "Ultra"})
    with pytest.raises(ValueError):
        SVDConfig.from_dict({"noise_std": -0.1})
    with pytest.raises(ValueError):
        SVDConfig.from_dict({"noise_clip": [2.0, 0.5]})


def test_resolve_time_ratio_uses_2026_12_09_measurement():
    cfg = SVDConfig.from_yaml().to_dict()
    time_ratio = cfg["time_ratio"]

    cifar = resolve_time_ratio(time_ratio, "CIFAR10", "AlexCifarNet")
    assert cifar["svd_to_train_batch128_ratio"] == pytest.approx(10.940607701304)
    assert cifar["source"] == "2026-12-09-SVD"
    assert cifar["match"] == "task"
    assert cifar["task"] == "CIFAR10+AlexCifarNet"

    svhn = resolve_time_ratio(time_ratio, "SVHN", "AlexCifarNet")
    assert svhn["svd_to_train_batch128_ratio"] == pytest.approx(6.955958866509)

    fallback = resolve_time_ratio(time_ratio, "Unknown", "NewModel")
    assert fallback["svd_to_train_batch128_ratio"] == pytest.approx(10.940607701304)
    assert fallback["match"] == "default"

    numeric_override = resolve_time_ratio(7.5, "Unknown", "NewModel")
    assert numeric_override["svd_to_train_batch128_ratio"] == pytest.approx(7.5)


def test_time_callable_skips_startup_samples():
    """warmup 与 discard_first 均不进入正式样本。"""
    calls = []

    def fn():
        calls.append(1)

    stats = time_callable(fn, torch.device("cpu"), warmup=2, repeat=4,
                          discard_first=3, max_cv=10.0, retries=0)
    assert len(calls) == 2 + 3 + 4
    assert stats["repeat"] == 4
    assert stats["warmup"] == 2
    assert stats["discard_first"] == 3
    assert len(stats["samples_ms"]) == 4
    assert stats["stable"] is True


def _fake_gpu_snapshot(index, util, mem, apps=None, name="NVIDIA RTX 4090"):
    return {
        "available": True,
        "index": index,
        "name": name,
        "utilization.gpu": util,
        "memory.used": mem,
        "memory.total": 24564,
        "compute_apps": apps or [],
    }


def test_select_calibration_device_prefers_idle_alternative(monkeypatch):
    """配置卡忙时改用已确认空闲的卡，不终止占用进程。"""
    from src.svd import calibration as cal

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    snaps = {
        "cuda:0": _fake_gpu_snapshot(0, 0.0, 100.0),
        "cuda:1": _fake_gpu_snapshot(
            1, 72.0, 39000.0,
            [{"pid": 123, "used_memory_mib": 38800}]),
    }
    monkeypatch.setattr(cal, "_gpu_snapshot", lambda dev: dict(snaps[str(dev)]))
    bench = dict(cal.DEFAULT_BENCHMARK)
    bench.update({"gpu_idle_timeout_s": 0, "gpu_busy_policy": "abort"})

    dev, info = cal._select_calibration_device(torch.device("cuda:1"), bench)
    assert dev == torch.device("cuda:0")
    assert info["selection"] == "requested_busy_idle_alternative"
    assert info["selected_device"] == "cuda:0"
    assert info["requested_device"] == "cuda:1"
    assert info["snapshots"]["cuda:1"]["busy"] is True
    assert "未终止其他进程" in info["note"]


def test_select_calibration_device_aborts_when_all_busy(monkeypatch):
    from src.svd import calibration as cal

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    snaps = {
        "cuda:0": _fake_gpu_snapshot(0, 60.0, 20000.0,
                                    [{"pid": 1, "used_memory_mib": 19000}]),
        "cuda:1": _fake_gpu_snapshot(1, 72.0, 39000.0,
                                    [{"pid": 2, "used_memory_mib": 38000}]),
    }
    monkeypatch.setattr(cal, "_gpu_snapshot", lambda dev: dict(snaps[str(dev)]))
    bench = dict(cal.DEFAULT_BENCHMARK)
    bench.update({"gpu_idle_timeout_s": 0, "gpu_busy_policy": "abort"})

    with pytest.raises(RuntimeError, match="空闲 GPU"):
        cal._select_calibration_device(torch.device("cuda:1"), bench)


def test_select_calibration_device_warn_policy_keeps_requested(monkeypatch):
    from src.svd import calibration as cal

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    snaps = {
        "cuda:0": _fake_gpu_snapshot(0, 60.0, 20000.0,
                                    [{"pid": 1, "used_memory_mib": 19000}]),
        "cuda:1": _fake_gpu_snapshot(1, 72.0, 39000.0,
                                    [{"pid": 2, "used_memory_mib": 38000}]),
    }
    monkeypatch.setattr(cal, "_gpu_snapshot", lambda dev: dict(snaps[str(dev)]))
    bench = dict(cal.DEFAULT_BENCHMARK)
    bench.update({"gpu_idle_timeout_s": 0, "gpu_busy_policy": "warn_and_continue"})

    dev, info = cal._select_calibration_device(torch.device("cuda:1"), bench)
    assert dev == torch.device("cuda:1")
    assert info["selection"] == "requested_busy_warn"
    assert "可能受其他进程影响" in info["note"]


def test_select_calibration_device_respects_same_model(monkeypatch):
    from src.svd import calibration as cal

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    snaps = {
        "cuda:0": _fake_gpu_snapshot(0, 0.0, 100.0, name="NVIDIA A100"),
        "cuda:1": _fake_gpu_snapshot(
            1, 72.0, 39000.0, [{"pid": 2, "used_memory_mib": 38000}],
            name="NVIDIA RTX 4090"),
    }
    monkeypatch.setattr(cal, "_gpu_snapshot", lambda dev: dict(snaps[str(dev)]))
    bench = dict(cal.DEFAULT_BENCHMARK)
    bench.update({"gpu_idle_timeout_s": 0, "gpu_busy_policy": "abort",
                  "gpu_require_same_model": True})

    with pytest.raises(RuntimeError, match="空闲 GPU"):
        cal._select_calibration_device(torch.device("cuda:1"), bench)


def test_resolve_method_svd_branch():
    cfg = load_config(os.path.join(CONFIG_DIR, "config_default.yaml"))
    cfg["method"]["name"] = "svd"
    cfg["system"]["dataset"] = "CIFAR10"
    cfg["system"]["model"] = "AlexCifarNet"
    assert resolve_method(cfg) == "svd"
    assert cfg["svd"]["enabled"] is True
    assert cfg["svd"]["params"]["rank_ratio"] == pytest.approx(0.3)
    calibration = cfg["svd"]["params"]["calibration"]
    assert calibration["svd_to_train_batch128_ratio"] == pytest.approx(10.940607701304)
    assert calibration["source"] == "2026-12-09-SVD"
    assert calibration["match"] == "task"
    # 幂等，且重复解析不能丢失显式 calibration 结果
    cfg["svd"]["params"]["calibration"] = {"svd_to_train_batch128_ratio": 3.0}
    assert resolve_method(cfg) == "svd"
    assert cfg["svd"]["params"]["calibration"]["svd_to_train_batch128_ratio"] == pytest.approx(3.0)
    # 与旧方法互斥
    assert cfg["pan"]["enabled"] is False
    assert cfg["subset_construct"]["enabled"] is False
    assert cfg["dimat"]["enabled"] is False
    assert cfg["tna"]["enabled"] is False


def test_cli_method_name_override_enables_svd():
    """命令行 --method-name svd 应覆盖配置中的 none 并正常解析。"""
    from run_experiment import apply_cli_overrides

    cfg = {"method": {"name": "none"}, "system": {}, "client": {}}
    args = SimpleNamespace(
        num_client=None, dataset=None, model=None, i_seed=None,
        non_iid_alpha=None, record_train_finish_interval=None,
        num_round=None, lr=None, batch_size=None, num_local_epoch=None,
        method_name="svd", algorithm=None)
    overridden = apply_cli_overrides(cfg, args)
    assert "method.name" in overridden
    assert cfg["method"]["name"] == "svd"
    assert resolve_method(cfg) == "svd"
    assert cfg["svd"]["enabled"] is True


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


def test_estimate_svd_time_uses_measured_ratio(monkeypatch):
    """任务前标定口径: T_svd = (C/steps) * (B/A)，弱设备通过更大的 C 生效。"""
    cfg = SVDConfig.from_yaml().to_dict()
    cfg.update({"noise_std": 0.0,
                "calibration": {"svd_to_train_batch128_ratio": 10.0}})
    monkeypatch.setattr(np.random, "normal", lambda *a, **k: 1.0)

    t1 = estimate_svd_time("AnyModel", "Low", 0.5, cfg,
                           client_train_time=2.0, num_batch_steps=4)
    t2 = estimate_svd_time("AnyModel", "High", 1.0, cfg,
                           client_train_time=4.0, num_batch_steps=4)
    assert t1 == pytest.approx(5.0)   # (2/4) * 10
    assert t2 == pytest.approx(10.0)  # (4/4) * 10；设备弱已反映在 C 中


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


def test_calibrate_svd_measures_and_writes_artifacts(monkeypatch):
    """标定模块只用当前模型+数据，写出实测 JSON 与换算说明文档。"""
    from torch.utils.data import TensorDataset
    from src.svd import calibration as cal

    trainset = TensorDataset(
        torch.randn(256, 1, 28, 28),
        torch.randint(0, 10, (256,)))
    monkeypatch.setattr(cal, "load_data", lambda *a, **k: (trainset, trainset))
    cfg = {
        "system": {"dataset": "FashionMNIST", "model": "LeNet",
                   "data_dir": "/tmp", "i_seed": 7, "device": "cpu"},
        "client": {"lr": 0.01, "momentum": 0.9},
        "svd": {"params": {
            "rank_ratio": 0.3, "oversample": 10, "niter": 2,
            "benchmark": {
                "warmup_train": 1, "discard_first_train": 1, "repeat_train": 5,
                "warmup_svd": 1, "discard_first_svd": 0, "repeat_svd": 3,
                "max_cv": 10.0, "retries": 0, "strict_gpu_idle": False,
            },
        }},
    }

    with tempfile.TemporaryDirectory(
            dir="/mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/tmp") as td:
        result = cal.calibrate_svd(cfg, td)
        assert result["calibration_batch"] == 128
        assert result["train_batch128_median_ms"] > 0
        assert result["svd_lowrank_median_ms"] > 0
        assert result["svd_to_train_batch128_ratio"] > 0

        payload = json.load(open(os.path.join(td, "SVD_Calibration", "measurement.json"),
                                 encoding="utf-8"))
        assert payload["actual_measurement"]["svd_to_train_batch128_ratio"] == \
            pytest.approx(result["svd_to_train_batch128_ratio"])
        assert payload["environment"]["device"] == "cpu"
        assert payload["requested_device"] == "cpu"
        assert payload["gpu_selection"]["selection"] == "cpu"
        assert payload["benchmark_protocol"]["repeat_train"] == 5
        assert payload["gpu_interference"]["before"]["available"] is False
        assert len(payload["actual_measurement"]["train_batch128"]["samples_ms"]) == 5
        md = open(os.path.join(td, "SVD_Calibration", "SVD_calibration_report.md"),
                  encoding="utf-8").read()
        assert "实际测量情况" in md
        assert "GPU 干扰检查" in md
        assert "计时稳定性" in md
        assert "T_svd_i" in md
        assert "SVD_Calibration" in result["artifact_dir"]


def test_calibrate_svd_falls_back_for_invalid_cuda_index(monkeypatch):
    """cuda:1 不存在时标定回退 CPU，不在无效设备上创建 Event。"""
    from torch.utils.data import TensorDataset
    from src.svd import calibration as cal

    trainset = TensorDataset(
        torch.randn(128, 1, 28, 28),
        torch.randint(0, 10, (128,)))
    monkeypatch.setattr(cal, "load_data", lambda *a, **k: (trainset, trainset))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)

    cfg = {
        "system": {"dataset": "FashionMNIST", "model": "LeNet",
                   "data_dir": "/tmp", "i_seed": 7, "device": "cuda:1"},
        "client": {"lr": 0.01, "momentum": 0.9},
        "svd": {"params": {
            "rank_ratio": 0.3, "oversample": 10, "niter": 2,
            "benchmark": {
                "warmup_train": 1, "discard_first_train": 1, "repeat_train": 5,
                "warmup_svd": 1, "discard_first_svd": 0, "repeat_svd": 3,
                "max_cv": 10.0, "retries": 0, "strict_gpu_idle": False,
            },
        }},
    }
    with tempfile.TemporaryDirectory(
            dir="/mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/tmp") as td:
        result = cal.calibrate_svd(cfg, td)
        assert result["device"] == "cpu"
        assert "回退" in result["fallback_note"]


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
    svd_cfg = dict(cfg["svd"]["params"])
    svd_cfg["noise_std"] = 0.0  # 线性关系断言需关闭高斯采样
    svd_cfg["calibration"] = {"svd_to_train_batch128_ratio": 10.0}
    client.set_svd_config(svd_cfg, enabled=True)
    assert client._svd_enabled is True

    # 实测比值口径: C 翻倍 => T_svd 翻倍; DSpodFL 不训练时清零不复用旧值.
    t1 = client.simulate_svd_time(train_time=2.0)
    t2 = client.simulate_svd_time(train_time=4.0)
    assert t1 > 0
    assert t2 == pytest.approx(t1 * 2.0)
    assert client._last_svd_time > 0
    client._dspodfl_enabled = True
    client._v_i_k = 0
    assert client.simulate_svd_time(train_time=4.0) == 0.0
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
    assert state["svd_cfg"]["calibration"]["svd_to_train_batch128_ratio"] == pytest.approx(10.0)

    client2 = AsyncDFLClient(
        client_id=1, model_name="SVHNCNN", dataset_name="SVHN",
        batch_size=128, num_local_epoch=1, lr=0.01, momentum=0.9,
        device=torch.device("cpu"), config=cfg,
        result_dir=tempfile.mkdtemp(prefix="svd_test_", dir="/mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/tmp"),
        init_seed=43, verbose=False)
    client2.load_state(state)
    assert client2._svd_enabled is True
    assert client2._svd_cfg["rank_ratio"] == pytest.approx(0.3)
