"""验证测试: 标准化熵 + 自适应初始比例 + 两阶段筛选.

运行: E:\miniconda3\envs\Py310\python.exe test_v6_no_pseudo.py
"""

import sys
import os
import math
import torch
import numpy as np

# 设置项目路径
PROJ_ROOT = r"f:\HONG\Postgraduate\Federated Learning\CODE\2026-07\PlanE\experiment"
sys.path.insert(0, PROJ_ROOT)

from src.subset_constructor.entropy import compute_normalized_entropy
from src.subset_constructor.config import SubsetConfig
from src.subset_constructor.pm_filter import (
    compute_dynamic_ratios, two_stage_select, compute_pm_scores,
)
from src.subset_constructor.dataset import SubsetDataset, collate_subset


def test_entropy():
    """测试标准化熵计算."""
    print("\n===== 测试 1: 标准化熵 =====")

    # 完全均匀分布 (K=10, 每类10个样本) → H_norm = 1.0
    labels_uniform = torch.tensor([i % 10 for i in range(100)])
    H_uniform = compute_normalized_entropy(labels_uniform, 10)
    print(f"  均匀分布: H_norm = {H_uniform:.4f} (期望 1.0)")
    assert abs(H_uniform - 1.0) < 1e-6, f"均匀分布 H_norm 应为 1.0, 实际 {H_uniform}"

    # 完全偏斜 (全部属于同一类) → H_norm = 0.0
    labels_skew = torch.zeros(100, dtype=torch.long)
    H_skew = compute_normalized_entropy(labels_skew, 10)
    print(f"  完全偏斜: H_norm = {H_skew:.4f} (期望 0.0)")
    assert abs(H_skew - 0.0) < 1e-6, f"完全偏斜 H_norm 应为 0.0, 实际 {H_skew}"

    # 中等偏斜 (2类, 90:10)
    labels_mid = torch.tensor([0] * 90 + [1] * 10)
    H_mid = compute_normalized_entropy(labels_mid, 2)
    print(f"  中等偏斜 (90:10, K=2): H_norm = {H_mid:.4f}")
    # H = -0.9*log(0.9) - 0.1*log(0.1) ≈ 0.3251
    # H_norm = 0.3251 / log(2) ≈ 0.4690
    assert 0.4 < H_mid < 0.5, f"中等偏斜 H_norm 应在 0.4-0.5, 实际 {H_mid}"

    # 单类别 K=1 → 返回 1.0 (避免除零)
    H_single = compute_normalized_entropy(torch.tensor([0, 0, 0]), 1)
    print(f"  单类别 K=1: H_norm = {H_single:.4f} (期望 1.0)")
    assert abs(H_single - 1.0) < 1e-6

    # numpy 数组输入
    H_np = compute_normalized_entropy(np.array([0, 1, 2, 3]), 4)
    print(f"  numpy 输入 (K=4 均匀): H_norm = {H_np:.4f} (期望 1.0)")
    assert abs(H_np - 1.0) < 1e-6

    print("  [PASS] 标准化熵计算正确")
    return True


def test_adaptive_rho0():
    """测试自适应初始比例计算."""
    print("\n===== 测试 2: 自适应初始比例 =====")
    cfg = SubsetConfig(T=40, rho_min=0.3, rho_max=0.8)

    # 完全均匀 H_norm=1.0 → rho_0 = rho_max = 0.8
    rho0 = cfg.compute_adaptive_rho0(H_norm=1.0, n_i=100, num_classes=10)
    print(f"  均匀分布 H_norm=1.0: ρ₀ = {rho0:.4f} (期望 0.8)")
    assert abs(rho0 - 0.8) < 1e-6, f"均匀分布 ρ₀ 应为 0.8, 实际 {rho0}"

    # 完全偏斜 H_norm=0.0 → rho_0 = rho_min = 0.3
    rho0 = cfg.compute_adaptive_rho0(H_norm=0.0, n_i=100, num_classes=10)
    print(f"  完全偏斜 H_norm=0.0: ρ₀ = {rho0:.4f} (期望 0.3)")
    assert abs(rho0 - 0.3) < 1e-6, f"完全偏斜 ρ₀ 应为 0.3, 实际 {rho0}"

    # 中等偏斜 H_norm=0.5 → rho_0 = 0.3 + 0.5*0.5 = 0.55
    rho0 = cfg.compute_adaptive_rho0(H_norm=0.5, n_i=100, num_classes=10)
    print(f"  中等偏斜 H_norm=0.5: ρ₀ = {rho0:.4f} (期望 0.55)")
    assert abs(rho0 - 0.55) < 1e-6, f"中等偏斜 ρ₀ 应为 0.55, 实际 {rho0}"

    # 硬约束测试: n_i=10, num_classes=10 → min_required = 10/10 = 1.0
    # 但 1.0 > rho_max=0.8, 截断后应为 0.8
    rho0 = cfg.compute_adaptive_rho0(H_norm=0.0, n_i=10, num_classes=10)
    print(f"  硬约束 (N=10, K=10): ρ₀ = {rho0:.4f} (期望 0.8, 截断)")
    assert abs(rho0 - 0.8) < 1e-6, f"硬约束截断后 ρ₀ 应为 0.8, 实际 {rho0}"

    print("  [PASS] 自适应初始比例计算正确")
    return True


def test_dynamic_ratios():
    """测试动态配比计算 (仅 rho)."""
    print("\n===== 测试 3: 动态配比 =====")
    T = 40
    rho_0 = 0.5
    n_i = 1000

    # t=0: rho = rho_0
    r = compute_dynamic_ratios(0, T, rho_0, n_i)
    print(f"  t=0: rho={r['rho']:.4f}, D={r['D']}, D_select={r['D_select']}")
    assert abs(r["rho"] - 0.5) < 1e-6
    assert r["D"] == 500
    assert r["D_select"] == r["D"]  # D_select = D
    # 确认无 alpha/beta/D_gen 字段
    assert "alpha" not in r, "不应有 alpha 字段"
    assert "beta" not in r, "不应有 beta 字段"
    assert "D_gen" not in r, "不应有 D_gen 字段"

    # t=T/2: rho = 0.5 + 0.5*0.5 = 0.75
    r = compute_dynamic_ratios(T // 2, T, rho_0, n_i)
    print(f"  t=T/2: rho={r['rho']:.4f}, D={r['D']}, D_select={r['D_select']}")
    assert abs(r["rho"] - 0.75) < 1e-6
    assert r["D"] == 750

    # t=T: rho = 1.0 (全量)
    r = compute_dynamic_ratios(T, T, rho_0, n_i)
    print(f"  t=T: rho={r['rho']:.4f}, D={r['D']}, D_select={r['D_select']}")
    assert abs(r["rho"] - 1.0) < 1e-6
    assert r["D"] == 1000

    print("  [PASS] 动态配比计算正确")
    return True


def test_two_stage_select():
    """测试两阶段筛选."""
    print("\n===== 测试 4: 两阶段筛选 =====")
    K = 4
    N = 100
    # 构造不平衡数据: 类 0 有 40 个, 类 1 有 30, 类 2 有 20, 类 3 有 10
    labels = torch.tensor([0]*40 + [1]*30 + [2]*20 + [3]*10)
    features = torch.randn(N, 8)
    # 随机分数 (|PM| 越小越优先)
    scores = torch.rand(N)

    D_select = 40  # 每类基础 q = 40/4 = 10
    result = two_stage_select(features, labels, scores, K, D_select)

    selected_idx = result["selected_idx"]
    stats = result["stats"]

    print(f"  D_select={D_select}, 实际选中={selected_idx.numel()}")
    assert selected_idx.numel() == D_select, f"应选中 {D_select}, 实际 {selected_idx.numel()}"

    # 第一阶段: 每类应选 min(q=10, n_k) 个
    # 类 0: 10, 类 1: 10, 类 2: 10, 类 3: 10 → D_base = 40
    # 第二阶段: D_remain = 40 - 40 = 0
    for k in range(K):
        s = stats[k]
        print(f"  类{k}: original={s['original']}, base={s['base']}, extra={s['extra']}, sel={s['sel']}")
        assert s["original"] == [40, 30, 20, 10][k]
        assert s["base"] == 10  # 每类取 10 个
        assert s["sel"] == 10

    # 确认无 gap/gen 字段
    for k in range(K):
        assert "gap" not in stats[k], f"类{k} 不应有 gap 字段"
        assert "gen" not in stats[k], f"类{k} 不应有 gen 字段"

    print("  [PASS] 两阶段筛选正确")
    return True


def test_two_stage_select_with_extra():
    """测试两阶段筛选 (含第二阶段扩充)."""
    print("\n===== 测试 5: 两阶段筛选 (含扩充) =====")
    K = 4
    N = 100
    labels = torch.tensor([0]*40 + [1]*30 + [2]*20 + [3]*10)
    features = torch.randn(N, 8)
    scores = torch.rand(N)

    D_select = 60  # q = 60/4 = 15, 但类3只有10个
    result = two_stage_select(features, labels, scores, K, D_select)
    selected_idx = result["selected_idx"]
    stats = result["stats"]

    print(f"  D_select={D_select}, 实际选中={selected_idx.numel()}")
    assert selected_idx.numel() == D_select

    # 类 0-2: base=15, 类 3: base=10 (只有10个)
    # D_base = 15+15+15+10 = 55, D_remain = 60-55 = 5
    # 第二阶段从剩余样本中按 |PM| 升序取 5 个
    total_sel = sum(stats[k]["sel"] for k in range(K))
    print(f"  各类 sel: {[stats[k]['sel'] for k in range(K)]}, 总计={total_sel}")
    assert total_sel == D_select

    print("  [PASS] 两阶段筛选 (含扩充) 正确")
    return True


def test_config_yaml_load():
    """测试 YAML 配置加载."""
    print("\n===== 测试 6: YAML 配置加载 =====")
    yaml_path = os.path.join(PROJ_ROOT, "config", "config_subset.yaml")
    cfg = SubsetConfig.from_yaml(yaml_path)

    print(f"  T={cfg.T}, rho_min={cfg.rho_min}, rho_max={cfg.rho_max}")
    print(f"  entropy_bins={cfg.entropy_bins}")
    print(f"  feature.batch_size={cfg.feature.batch_size}")

    assert cfg.T == 40
    assert abs(cfg.rho_min - 0.3) < 1e-6
    assert abs(cfg.rho_max - 0.8) < 1e-6
    assert cfg.entropy_bins == 10
    assert cfg.feature.batch_size == 2048

    # 确认无伪样本相关属性
    assert not hasattr(cfg, "alpha_0"), "不应有 alpha_0 属性"
    assert not hasattr(cfg, "gamma"), "不应有 gamma 属性"
    assert not hasattr(cfg, "pseudo_sample"), "不应有 pseudo_sample 属性"
    assert not hasattr(cfg, "missing"), "不应有 missing 属性"

    # 测试 to_dict 不应包含伪样本字段
    d = cfg.to_dict()
    assert "alpha_0" not in d, "to_dict 不应输出 alpha_0"
    assert "gamma" not in d, "to_dict 不应输出 gamma"
    assert "pseudo_sample" not in d, "to_dict 不应输出 pseudo_sample"

    print("  [PASS] YAML 配置加载正确")
    return True


def test_dataset():
    """测试 Dataset 仅支持真实样本."""
    print("\n===== 测试 7: Dataset =====")

    # SubsetDataset 仅接收 real_indices
    indices = [0, 5, 10, 15, 20]
    ds = SubsetDataset(indices)
    print(f"  SubsetDataset: n_real={len(ds)}")
    assert len(ds) == 5

    print("  [PASS] Dataset 正确")
    return True


def test_config_save_and_reload():
    """测试配置保存与重载."""
    print("\n===== 测试 8: 配置保存与重载 =====")
    cfg = SubsetConfig(T=50, rho_min=0.2, rho_max=0.9, entropy_bins=20)
    tmp_path = os.path.join(PROJ_ROOT, "test_config_tmp.yaml")
    cfg.save_yaml(tmp_path)

    cfg2 = SubsetConfig.from_yaml(tmp_path)
    print(f"  原配置: T={cfg.T}, rho_min={cfg.rho_min}, rho_max={cfg.rho_max}")
    print(f"  重载: T={cfg2.T}, rho_min={cfg2.rho_min}, rho_max={cfg2.rho_max}")
    assert cfg2.T == cfg.T
    assert abs(cfg2.rho_min - cfg.rho_min) < 1e-6
    assert abs(cfg2.rho_max - cfg.rho_max) < 1e-6
    assert cfg2.entropy_bins == cfg.entropy_bins

    os.remove(tmp_path)
    print("  [PASS] 配置保存与重载正确")
    return True


def test_rho_method():
    """测试 rho(t) 方法."""
    print("\n===== 测试 9: rho(t) 动态比例计算 =====")
    cfg = SubsetConfig(T=40, rho_min=0.3, rho_max=0.8)

    # 使用自适应 rho_0=0.5
    rho_0 = 0.5
    r_t0 = cfg.rho(0, rho_0=rho_0)
    r_t20 = cfg.rho(20, rho_0=rho_0)
    r_t40 = cfg.rho(40, rho_0=rho_0)
    print(f"  rho_0=0.5: rho(0)={r_t0:.4f}, rho(20)={r_t20:.4f}, rho(40)={r_t40:.4f}")
    assert abs(r_t0 - 0.5) < 1e-6
    assert abs(r_t20 - 0.75) < 1e-6  # 0.5 + 0.5*0.5 = 0.75
    assert abs(r_t40 - 1.0) < 1e-6

    print("  [PASS] rho(t) 计算正确")
    return True


def test_pm_scores():
    """测试 PM 评分计算."""
    print("\n===== 测试 10: PM 评分 =====")
    K = 3
    N = 30
    features = torch.randn(N, 8)
    labels = torch.tensor([i % K for i in range(N)])
    # 构造原型 (K, d)
    prototypes = torch.randn(K, 8)

    scores = compute_pm_scores(features, labels, prototypes, K)
    print(f"  PM 分数: shape={scores.shape}, min={scores.min():.4f}, max={scores.max():.4f}")
    assert scores.shape == (N,)
    assert (scores >= 0).all(), "|PM| 应非负"

    print("  [PASS] PM 评分正确")
    return True


if __name__ == "__main__":
    print("=" * 60)
    print("v6 重构验证测试: 标准化熵 + 自适应初始比例")
    print("=" * 60)

    tests = [
        test_entropy,
        test_adaptive_rho0,
        test_dynamic_ratios,
        test_two_stage_select,
        test_two_stage_select_with_extra,
        test_config_yaml_load,
        test_dataset,
        test_config_save_and_reload,
        test_rho_method,
        test_pm_scores,
    ]

    passed = 0
    failed = 0
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            failed += 1
            print(f"  [FAIL] {test.__name__}: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 60)
    print(f"测试结果: {passed} 通过, {failed} 失败 (共 {len(tests)} 项)")
    print("=" * 60)
    sys.exit(0 if failed == 0 else 1)
