#!/usr/bin/env python
"""summarize_results.py 的单元测试: 映射 / 一致性核对 / within-deadline 指标与置空逻辑."""
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
import summarize_results as sr  # noqa: E402


def _base_cfg(method_name):
    return {
        "method": {"name": method_name},
        "system": {
            "dataset": "CIFAR10", "model": "AlexCifarNet",
            "non_iid_alpha": 0.5, "i_seed": 1, "num_client": 4,
            "topology_type": "fully_connected", "connected_matrix_density": 0.2,
            "Compute_LevelRate": {"High": 0.3, "Low": 0.2, "Medium": 0.5},
            "client_level_ratio": None, "shared_init": None, "num_local_class": -1,
        },
        "client": {
            "batch_size": 128, "num_local_epoch": 5, "lr": 0.01,
            "lr_schedule": "cosine", "momentum": 0.9, "weight_decay": 0.0,
            "aggregation_weight": "subset",
        },
        "dimat": {"enabled": method_name == "dimat"},
        "pan": {"enabled": method_name == "pan"},
        "tna": {"enabled": method_name == "tna"},
        "subset_construct": {"enabled": method_name == "subset"},
        "analysis": {"align": False, "barrier": False},
        "experiment": {"test_mode": False},
    }


def _make_exp(base, method_name, times, accs, cfg_override=None):
    d = os.path.join(base, f"exp_{method_name}")
    os.makedirs(os.path.join(d, "CarryLog"), exist_ok=True)
    cfg = _base_cfg(method_name)
    if cfg_override:
        cfg.update(cfg_override)
    with open(os.path.join(d, "config.yaml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)
    df = pd.DataFrame({
        "Time": times, "AvgAccuracy": accs,
        "Client00000_Accuracy": accs, "Client00001_Accuracy": accs,
    })
    df.to_excel(os.path.join(d, "CarryLog", "client_metrics.xlsx"),
                sheet_name="Accuracy", index=False)
    return d


# ---- 映射 ----
def test_subset_maps_to_lips():
    with tempfile.TemporaryDirectory() as tmp:
        cfg = _base_cfg("subset")
        cfg["subset_construct"]["enabled"] = True
        d = _make_exp(tmp, "subset",
                      [0, 100, 200], [0.1, 0.2, 0.3], cfg_override=cfg)
        exp = sr.load_experiment(d, {})
        assert exp["label"] == "+LIPS"


def test_unknown_method_raises():
    with tempfile.TemporaryDirectory() as tmp:
        d = _make_exp(tmp, "foo", [0, 100], [0.1, 0.2])
        with pytest.raises(ValueError):
            sr.load_experiment(d, {})


def test_rename_override_unknown():
    with tempfile.TemporaryDirectory() as tmp:
        d = _make_exp(tmp, "foo", [0, 100], [0.1, 0.2])
        exp = sr.load_experiment(d, {"exp_foo": "MyLabel"})
        assert exp["label"] == "MyLabel"


# ---- 一致性核对 ----
def test_consistency_pass():
    with tempfile.TemporaryDirectory() as tmp:
        d1 = _make_exp(tmp, "none", [0, 100], [0.1, 0.2])
        d2 = _make_exp(tmp, "dimat", [0, 100], [0.1, 0.2])
        exps = [sr.load_experiment(x, {}) for x in (d1, d2)]
        results, _ = sr.check_consistency(exps, deadline=3000.0)
        assert all(r["verdict"] != "MISMATCH" for r in results)


def test_consistency_mismatch_raises():
    with tempfile.TemporaryDirectory() as tmp:
        d1 = _make_exp(tmp, "none", [0, 100], [0.1, 0.2])
        d2 = _make_exp(tmp, "dimat", [0, 100], [0.1, 0.2],
                       cfg_override={"client": {"batch_size": 64}})
        exps = [sr.load_experiment(x, {}) for x in (d1, d2)]
        with pytest.raises(ValueError):
            sr.check_consistency(exps, deadline=3000.0)


# ---- 指标 (within deadline + 置空) ----
def test_metrics_within_deadline():
    times = [0, 500, 1000, 1500, 2000, 2500, 3000]
    # 基线: Best=0.65 在 t=3000 达到
    acc_base = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.65]
    # 另一方法: Best=0.61, 首次在 t=2500 达到 (t=3000 持平)
    acc_sub = [0.10, 0.25, 0.35, 0.45, 0.55, 0.61, 0.61]
    with tempfile.TemporaryDirectory() as tmp:
        d1 = _make_exp(tmp, "none", times, acc_base)
        d2 = _make_exp(tmp, "subset", times, acc_sub)
        exps = [sr.load_experiment(x, {}) for x in (d1, d2)]
        rows, base_T = sr.compute_metrics(
            exps, deadline=3000.0, baseline_label="DFedAvgM")
        by = {r["Method"]: r for r in rows}
        # 基线 T = 3000 (达到自身 Best 的时间)
        assert abs(base_T - 3000.0) < 1e-6
        assert abs(by["DFedAvgM"]["T"] - 3000.0) < 1e-6
        assert abs(by["DFedAvgM"]["S"] - 1.0) < 1e-9
        assert abs(by["DFedAvgM"]["Best"] - 65.0) < 1e-6
        # +LIPS: T=2500, S=3000/2500=1.2
        assert abs(by["+LIPS"]["T"] - 2500.0) < 1e-6
        assert abs(by["+LIPS"]["S"] - 1.2) < 1e-9
        assert abs(by["+LIPS"]["Best"] - 61.0) < 1e-6


def test_metrics_uncovered_blank():
    # 序列最大 Time < deadline -> 覆盖失败, 全部置空
    times = [0, 100, 200]
    acc = [0.1, 0.2, 0.3]
    with tempfile.TemporaryDirectory() as tmp:
        d1 = _make_exp(tmp, "none", times, acc)
        d2 = _make_exp(tmp, "dimat", times, acc)
        exps = [sr.load_experiment(x, {}) for x in (d1, d2)]
        rows, base_T = sr.compute_metrics(
            exps, deadline=3000.0, baseline_label="DFedAvgM")
        for r in rows:
            assert np.isnan(r["T"]) and np.isnan(r["S"]) and np.isnan(r["Best"])


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
