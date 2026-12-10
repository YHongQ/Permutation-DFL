# tests/test_time_estimator.py
"""时间估算模块单元测试.

验证:
  1. estimate_compute_time: FLOPs 公式 T = F_model × N × E / C
  2. estimate_comm_time: 传输时间 T = M_size / (W × Q)
  3. get_model_size_bytes: 模型字节大小
  4. link_prob_to_ge_params: 简化配置转 GE 参数
  5. 等级计算能力映射
  6. 传输带宽随等级变化
"""

import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from time_estimator import (
    estimate_compute_time, estimate_comm_time, estimate_svd_time, get_model_size_bytes,
    link_prob_to_ge_params, get_compute_capacity, get_transport_bandwidth,
    COMPUTE_CAPACITY, TRANSPORT_CAPACITY_FACTOR, DEFAULT_BASE_BANDWIDTH,
    MODEL_FLOPS, DEVICE_FREQUENCY, HETEROGENEITY_RANGE,
    get_device_frequency,
)
from models import AlexCifarNet, init_model


def test_compute_time_formula():
    """验证 T_comp = D × R × C / f (效率统一100%, 无/16)."""
    # AlexCifarNet: F_model = 1.77e8 FLOPs
    # N=5000, E=3, level=Medium (f=2.5e9 Hz)
    # T = 1.77e8 × 5000 × 3 / 2.5e9 = 1062.0 s
    t = estimate_compute_time("AlexCifarNet", 5000, 3, "Medium")
    expected = MODEL_FLOPS["AlexCifarNet"] * 5000 * 3 / DEVICE_FREQUENCY["Medium"]
    assert abs(t - expected) < 1e-6, f"T={t}, expected={expected}"
    assert abs(t - 1062.0) < 1.0, f"T should be ~1062s, got {t}"


def test_compute_time_level_scaling():
    """验证不同等级的计算时间差异 (仅频率区分, 效率统一100%)."""
    n, e = 5000, 3
    t_low = estimate_compute_time("AlexCifarNet", n, e, "Low")
    t_med = estimate_compute_time("AlexCifarNet", n, e, "Medium")
    t_high = estimate_compute_time("AlexCifarNet", n, e, "High")
    # Low 最慢, High 最快
    assert t_low > t_med > t_high, f"Low({t_low}) > Med({t_med}) > High({t_high}) failed"
    # Low/High = 4.0e9 / 1.0e9 = 4.0 倍
    ratio = t_low / t_high
    assert abs(ratio - 4.0) < 0.01, f"Low/High ratio should be 4.0, got {ratio}"


def test_comm_time_formula():
    """验证 T_comm = M_size / (W × Q)."""
    # M_size = 7e6 bytes (7MB), W = 5e6 (5MB/s), Q = 1.0
    # T = 7e6 / (5e6 × 1.0) = 1.4 s
    t = estimate_comm_time(7e6, 5e6, 1.0)
    assert abs(t - 1.4) < 1e-6, f"T={t}, expected=1.4"
    # Q=0.5 时, 时间翻倍
    t_half = estimate_comm_time(7e6, 5e6, 0.5)
    assert abs(t_half - 2.8) < 1e-6, f"T={t_half}, expected=2.8"
    # Q=0 时, 返回 0 (不传输)
    t_zero = estimate_comm_time(7e6, 5e6, 0.0)
    assert t_zero == 0.0


def test_model_size_bytes():
    """验证模型字节大小计算."""
    model = AlexCifarNet()
    size = get_model_size_bytes(model)
    # AlexCifarNet 有 1.76M 参数, float32 = 4 bytes
    # 预期 ~7MB
    assert size > 0
    # 参数数量验证
    total_params = sum(p.numel() for p in model.parameters())
    expected_size = total_params * 4  # float32
    assert size == expected_size, f"size={size}, expected={expected_size}"


def test_link_prob_to_ge_params():
    """验证简化配置转换为 GE 参数."""
    ge = link_prob_to_ge_params([0.5, 0.95])
    # p 固定 0.8
    assert ge["p_range"] == [0.8, 0.8]
    # eps_g 固定 0.01
    assert ge["eps_g_range"] == [0.01, 0.01]
    # q 范围: 由 P_success 反推
    # P_success=0.95 → q = 0.8 × 0.05 / 0.95 ≈ 0.042
    # P_success=0.5  → q = 0.8 × 0.5 / 0.5 = 0.8
    assert abs(ge["q_range"][0] - 0.042) < 0.01, f"q_min={ge['q_range'][0]}"
    assert abs(ge["q_range"][1] - 0.8) < 0.01, f"q_max={ge['q_range'][1]}"
    # eps_b: 1 - P_success
    assert abs(ge["eps_b_range"][0] - 0.05) < 0.01, f"eps_b_min={ge['eps_b_range'][0]}"
    assert abs(ge["eps_b_range"][1] - 0.5) < 0.01, f"eps_b_max={ge['eps_b_range'][1]}"
    # 初始状态为稳态
    assert ge["init_state"] == "steady_state"


def test_compute_capacity_levels():
    """验证计算能力等级映射 (效率统一100%, COMPUTE_CAPACITY = f)."""
    # Low: 1.0e9 Hz
    assert get_compute_capacity("Low") == 1.0e9
    # Medium: 2.5e9 Hz
    assert get_compute_capacity("Medium") == 2.5e9
    # High: 4.0e9 Hz
    assert get_compute_capacity("High") == 4.0e9
    # 未知等级回退到 Medium
    assert get_compute_capacity("Unknown") == 2.5e9


def test_device_frequency():
    """验证设备频率独立查询."""
    assert get_device_frequency("Low") == 1.0e9
    assert get_device_frequency("Medium") == 2.5e9
    assert get_device_frequency("High") == 4.0e9


def test_heterogeneity_factor():
    """验证异构因子对计算时间的影响."""
    t_base = estimate_compute_time("AlexCifarNet", 5000, 3, "Medium")
    t_fast = estimate_compute_time("AlexCifarNet", 5000, 3, "Medium", heterogeneity_factor=1.2)
    t_slow = estimate_compute_time("AlexCifarNet", 5000, 3, "Medium", heterogeneity_factor=0.8)
    # 因子越大, 时间越短
    assert t_fast < t_base < t_slow
    # 1.2 因子: 时间 = base / 1.2
    assert abs(t_fast - t_base / 1.2) < 1e-6
    # 0.8 因子: 时间 = base / 0.8
    assert abs(t_slow - t_base / 0.8) < 1e-6


def test_transport_bandwidth_levels():
    """验证传输带宽随等级变化."""
    base = 5e6  # 5MB/s
    bw_low = get_transport_bandwidth("Low", base)
    bw_med = get_transport_bandwidth("Medium", base)
    bw_high = get_transport_bandwidth("High", base)
    # Low = base × 0.5, Med = base × 1.0, High = base × 5.0
    assert bw_low == 2.5e6
    assert bw_med == 5e6
    assert bw_high == 2.5e7  # base × 5.0
    # High 是 Low 的 10 倍
    assert bw_high / bw_low == 10.0


def test_link_quality_simple_mode():
    """验证简化模式下 LinkQualityModel 自动转换."""
    from link_quality import LinkQualityModel
    adj = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    config = {
        "link_prob_range": [0.7, 0.9],
        "base_bandwidth": 5e6,
    }
    lqm = LinkQualityModel(adj, config, seed=42, model_size_bytes=7e6)
    assert lqm.simple_mode is True
    assert lqm.base_bandwidth == 5e6
    assert lqm.model_size == 7e6
    # 验证 GE 参数已转换
    assert lqm._p[0, 1] == 0.8  # 固定 p
    # transmit 应返回合理延迟 (M_size / (W × Q))
    success, delay = lqm.transmit(0, 1)
    if success:
        # delay = 7e6 / (5e6 × Q), Q ∈ (0, 1), 所以 delay ∈ (1.4, ∞)
        assert delay > 0
        assert delay >= 1.4 - 0.1  # 最小约 1.4s (Q=1时)


def test_link_quality_detailed_mode_backward_compat():
    """验证详细模式向后兼容."""
    from link_quality import LinkQualityModel
    adj = np.array([[0, 1], [1, 0]])
    config = {
        "p_range": [0.8, 0.8],
        "q_range": [0.1, 0.1],
        "eps_g_range": [0.01, 0.01],
        "eps_b_range": [0.5, 0.5],
        "base_delay": 0.5,
        "init_state": "good",
    }
    lqm = LinkQualityModel(adj, config, seed=42)
    assert lqm.simple_mode is False
    # transmit 应使用 base_delay / Q
    success, delay = lqm.transmit(0, 1)
    if success:
        # delay = 0.5 / Q, Q ∈ (0.99, 1.0) for good state
        assert delay > 0


def test_estimate_svd_time_uses_device_frequency_and_heterogeneity():
    """SVD 分解时间: 实测基准按 f_ref/f_i 与异构因子缩放, 不改通信估计."""
    from src.svd import SVDConfig

    cfg = dict(SVDConfig.from_yaml().to_dict(), noise_std=0.0)
    base_s = cfg["time_baseline_ms"]["AlexCifarNet"] / 1000.0
    t_ref = estimate_svd_time("AlexCifarNet", "High", 1.0, cfg)
    t_low = estimate_svd_time("AlexCifarNet", "Low", 1.0, cfg)
    t_slow = estimate_svd_time("AlexCifarNet", "High", 0.5, cfg)

    assert abs(t_ref - base_s) < 1e-9
    assert abs(t_low - base_s * DEVICE_FREQUENCY["High"] / DEVICE_FREQUENCY["Low"]) < 1e-9
    assert abs(t_slow - base_s * 2.0) < 1e-9
