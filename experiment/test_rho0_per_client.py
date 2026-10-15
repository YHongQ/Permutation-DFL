"""冒烟测试: 验证每个客户端有独立的 ρ₀ⁱ 初始化值.

核心验证点:
  1. 多个客户端使用相同配置但不同数据分布, 应得到不同的 ρ₀ⁱ
  2. precompute_adaptive_rho0 正确计算 H_norm 和 ρ₀ⁱ
  3. 客户端日志和总日志格式正确
  4. 端到端构造子集时使用各自的 ρ₀ⁱ

运行: E:\miniconda3\envs\Py310\python.exe test_rho0_per_client.py
"""

import sys
import os
import logging
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset

PROJ_ROOT = r"f:\HONG\Postgraduate\Federated Learning\CODE\2026-07\PlanE\experiment"
sys.path.insert(0, PROJ_ROOT)

from src.subset_constructor.config import SubsetConfig
from src.subset_constructor.constructor import SubsetConstructor
from src.subset_constructor.entropy import compute_normalized_entropy


# ======================================================================
# 辅助: 简单模型
# ======================================================================
class SimpleModel(nn.Module):
    def __init__(self, num_classes=10, feat_dim=32):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 32 * 32, feat_dim),
            nn.ReLU(),
            nn.Linear(feat_dim, feat_dim),
        )
        self.classifier = nn.Sequential(nn.Linear(feat_dim, num_classes))

    def forward(self, x):
        return self.classifier(self.feature_extractor(x))

    def forward_with_features(self, x):
        feats = self.feature_extractor(x)
        return self.classifier(feats), feats


class CustomDataset(Dataset):
    """自定义标签分布的数据集."""

    def __init__(self, labels, seed=42):
        rng = np.random.RandomState(seed)
        n = len(labels)
        self.images = torch.from_numpy(rng.randn(n, 3, 32, 32).astype(np.float32))
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.images[idx], int(self.labels[idx])


def make_logger(name, level=logging.INFO):
    """创建测试日志器."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(f"[{name}] %(message)s"))
        logger.addHandler(handler)
    return logger


# ======================================================================
# 测试用例
# ======================================================================
def test_independent_rho0():
    """核心测试: 3 个客户端不同数据分布应有不同 ρ₀ⁱ."""
    print("\n===== 测试: 每个客户端独立的 ρ₀ⁱ =====")

    cfg = SubsetConfig(T=40, rho_min=0.3, rho_max=0.8)
    K = 10
    device = torch.device('cpu')

    # 构造 3 个客户端, 数据分布偏斜度递增
    # 客户端 A: 完全均匀 (每类 20 个) → H_norm=1.0 → ρ₀=0.8
    labels_A = [i % K for i in range(200)]
    # 客户端 B: 中等偏斜 (类 0 有 100, 类 1-9 各 10 个) → H_norm 较低
    labels_B = [0] * 100 + [k for k in range(1, K) for _ in range(10)]
    # 客户端 C: 严重偏斜 (类 0 有 180, 类 1-9 各 2 个) → H_norm 很低
    labels_C = [0] * 180 + [k for k in range(1, K) for _ in range(2)]

    datasets = {
        "A": CustomDataset(labels_A, seed=1),
        "B": CustomDataset(labels_B, seed=2),
        "C": CustomDataset(labels_C, seed=3),
    }

    # 为每个客户端创建独立的 SubsetConstructor
    constructors = {}
    for name, ds in datasets.items():
        logger = make_logger(f"Client{name}")
        c = SubsetConstructor(config=cfg, num_classes=K, device=device, logger=logger)
        c.set_stats_recorder(recorder=None, client_id=ord(name) - ord('A'),
                             client_name=f"Client{name}")
        constructors[name] = c

    # 预计算 ρ₀ⁱ
    print("\n--- 预计算 ρ₀ⁱ ---")
    rho0_values = {}
    for name, c in constructors.items():
        info = c.precompute_adaptive_rho0(datasets[name])
        rho0_values[name] = info["rho_0"]
        print(f"  客户端 {name}: H_norm={info['H_norm']:.4f}, "
              f"非空类={info['n_nonempty']}/{K}, N={info['n_total']}, "
              f"ρ₀ⁱ={info['rho_0']:.4f}")

    # 核心断言: 三个客户端的 ρ₀ⁱ 应该不同
    print("\n--- 验证独立性 ---")
    assert rho0_values["A"] != rho0_values["B"], \
        f"客户端 A 和 B 的 ρ₀ⁱ不应相同: {rho0_values['A']} vs {rho0_values['B']}"
    assert rho0_values["B"] != rho0_values["C"], \
        f"客户端 B 和 C 的 ρ₀ⁱ不应相同: {rho0_values['B']} vs {rho0_values['C']}"
    assert rho0_values["A"] != rho0_values["C"], \
        f"客户端 A 和 C 的 ρ₀ⁱ不应相同: {rho0_values['A']} vs {rho0_values['C']}"

    # 客户端 A (均匀) 应有最高 ρ₀ⁱ
    assert rho0_values["A"] > rho0_values["B"], \
        f"均匀分布的 ρ₀ⁱ应更高: A={rho0_values['A']} vs B={rho0_values['B']}"
    assert rho0_values["B"] > rho0_values["C"], \
        f"中等偏斜的 ρ₀ⁱ应高于严重偏斜: B={rho0_values['B']} vs C={rho0_values['C']}"

    # 客户端 A (均匀, H_norm=1.0) 应得到 ρ₀=rho_max=0.8
    assert abs(rho0_values["A"] - 0.8) < 1e-6, \
        f"均匀分布的 ρ₀ⁱ应为 rho_max=0.8, 实际 {rho0_values['A']}"

    print(f"\n  [PASS] 三个客户端 ρ₀ⁱ 各不相同: "
          f"A={rho0_values['A']:.4f}, B={rho0_values['B']:.4f}, C={rho0_values['C']:.4f}")
    return True


def test_rho0_persistence():
    """测试 ρ₀ⁱ 在多次 construct_subset 调用中保持不变."""
    print("\n===== 测试: ρ₀ⁱ 在多次调用中保持不变 =====")

    cfg = SubsetConfig(T=40, rho_min=0.3, rho_max=0.8)
    K = 10
    device = torch.device('cpu')

    # 客户端 A: 均匀分布
    labels_A = [i % K for i in range(200)]
    ds_A = CustomDataset(labels_A, seed=1)

    logger = make_logger("PersistTest")
    c = SubsetConstructor(config=cfg, num_classes=K, device=device, logger=logger)
    c.set_stats_recorder(recorder=None, client_id=0, client_name="ClientA")

    # 预计算
    info = c.precompute_adaptive_rho0(ds_A)
    rho_0_initial = c._adaptive_rho_0
    print(f"  预计算 ρ₀ⁱ = {rho_0_initial:.4f}")

    # 模拟多轮 construct_subset, ρ₀ⁱ 应保持不变
    model = SimpleModel(num_classes=K, feat_dim=32)
    local_proto = torch.randn(K, 32)
    neighbor_protos = [torch.randn(K, 32)]
    data_sizes = [200, 150]

    for t in [5, 10, 20, 35]:
        _, stats = c.construct_subset(
            model=model, trainset=ds_A,
            local_proto=local_proto, neighbor_protos=neighbor_protos,
            data_sizes=data_sizes, current_round=t,
        )
        assert c._adaptive_rho_0 == rho_0_initial, \
            f"t={t}: ρ₀ⁱ 应保持不变 ({rho_0_initial}), 实际 {c._adaptive_rho_0}"
        print(f"  t={t}: ρ₀ⁱ={c._adaptive_rho_0:.4f}, ρ(t)={stats['_ratios']['rho']:.4f}")

    print("  [PASS] ρ₀ⁱ 在多次调用中保持不变")
    return True


def test_rho0_summary_log():
    """测试总日志汇总格式."""
    print("\n===== 测试: 总日志汇总格式 =====")

    cfg = SubsetConfig(T=40, rho_min=0.3, rho_max=0.8)
    K = 10
    device = torch.device('cpu')

    # 5 个客户端, 不同偏斜度
    configs = [
        ("Client00", [i % K for i in range(200)]),            # 均匀
        ("Client01", [0] * 100 + [k for k in range(1, K) for _ in range(10)]),  # 中等
        ("Client02", [0] * 180 + [k for k in range(1, K) for _ in range(2)]),   # 严重
        ("Client03", [0] * 50 + [1] * 50 + [k for k in range(2, K) for _ in range(10)]),  # 中等
        ("Client04", [i % 5 for i in range(200)]),            # 5 类均匀
    ]

    print("\n--- 模拟总日志输出 ---")
    print("=" * 80)
    print(f"各客户端自适应初始比例 ρ₀ⁱ 汇总 (共 {len(configs)} 个客户端):")
    print(f"  {'客户端':<12} | {'H_norm':>8} | {'非空类':>6} | {'N':>6} | {'ρ₀ⁱ':>8} | {'偏斜度':>8}")
    print(f"  {'-'*12}-+-{'-'*8}-+-{'-'*6}-+-{'-'*6}-+-{'-'*8}-+-{'-'*8}")

    rho0_values = []
    for name, labels in configs:
        ds = CustomDataset(labels, seed=42)
        logger = make_logger(name)
        c = SubsetConstructor(config=cfg, num_classes=K, device=device, logger=logger)
        c.set_stats_recorder(recorder=None, client_id=int(name[-2:]),
                             client_name=name)
        info = c.precompute_adaptive_rho0(ds)
        rho0_values.append(info["rho_0"])

        skew = ("严重偏斜" if info["H_norm"] < 0.3
                else "中等偏斜" if info["H_norm"] < 0.7
                else "较均匀")
        print(f"  {name:<12} | {info['H_norm']:>8.4f} | "
              f"{info['n_nonempty']:>4}/{K:<2} | {info['n_total']:>6} | "
              f"{info['rho_0']:>8.4f} | {skew:>8}")

    print(f"  {'-'*12}-+-{'-'*8}-+-{'-'*6}-+-{'-'*6}-+-{'-'*8}-+-{'-'*8}")
    print(f"  统计: min={min(rho0_values):.4f} | max={max(rho0_values):.4f} | "
          f"mean={sum(rho0_values)/len(rho0_values):.4f}")
    print("=" * 80)

    # 验证多样性
    unique_rho0 = set(round(r, 4) for r in rho0_values)
    assert len(unique_rho0) >= 3, \
        f"应至少有 3 个不同的 ρ₀ⁱ, 实际 {len(unique_rho0)}: {unique_rho0}"

    print(f"\n  [PASS] {len(unique_rho0)} 个不同的 ρ₀ⁱ 值: {sorted(unique_rho0)}")
    return True


def test_e2e_different_rho0():
    """端到端: 不同客户端在 construct_subset 中使用各自的 ρ₀ⁱ."""
    print("\n===== 测试: 端到端验证不同 ρ₀ⁱ =====")

    cfg = SubsetConfig(T=40, rho_min=0.3, rho_max=0.8)
    K = 10
    device = torch.device('cpu')

    # 两个客户端: A 均匀, C 严重偏斜
    labels_A = [i % K for i in range(200)]
    labels_C = [0] * 180 + [k for k in range(1, K) for _ in range(2)]

    ds_A = CustomDataset(labels_A, seed=1)
    ds_C = CustomDataset(labels_C, seed=3)

    logger_A = make_logger("ClientA")
    logger_C = make_logger("ClientC")
    c_A = SubsetConstructor(config=cfg, num_classes=K, device=device, logger=logger_A)
    c_C = SubsetConstructor(config=cfg, num_classes=K, device=device, logger=logger_C)
    c_A.set_stats_recorder(recorder=None, client_id=0, client_name="ClientA")
    c_C.set_stats_recorder(recorder=None, client_id=2, client_name="ClientC")

    # 预计算
    c_A.precompute_adaptive_rho0(ds_A)
    c_C.precompute_adaptive_rho0(ds_C)

    rho_0_A = c_A._adaptive_rho_0
    rho_0_C = c_C._adaptive_rho_0
    print(f"  ClientA ρ₀ⁱ = {rho_0_A:.4f} (均匀)")
    print(f"  ClientC ρ₀ⁱ = {rho_0_C:.4f} (严重偏斜)")
    assert rho_0_A > rho_0_C, "均匀客户端的 ρ₀ⁱ 应高于偏斜客户端"

    # 端到端构造 (t=10)
    model_A = SimpleModel(num_classes=K, feat_dim=32)
    model_C = SimpleModel(num_classes=K, feat_dim=32)
    local_proto = torch.randn(K, 32)
    neighbor_protos = [torch.randn(K, 32)]
    data_sizes = [200, 150]

    t = 10
    _, stats_A = c_A.construct_subset(
        model=model_A, trainset=ds_A, local_proto=local_proto,
        neighbor_protos=neighbor_protos, data_sizes=data_sizes, current_round=t)
    _, stats_C = c_C.construct_subset(
        model=model_C, trainset=ds_C, local_proto=local_proto,
        neighbor_protos=neighbor_protos, data_sizes=data_sizes, current_round=t)

    # 验证: ρ(t) 基于各自的 ρ₀ⁱ
    expected_rho_A = rho_0_A + (1 - rho_0_A) * t / cfg.T
    expected_rho_C = rho_0_C + (1 - rho_0_C) * t / cfg.T

    actual_rho_A = stats_A["_ratios"]["rho"]
    actual_rho_C = stats_C["_ratios"]["rho"]

    print(f"  t={t}: ClientA ρ(t)={actual_rho_A:.4f} (期望 {expected_rho_A:.4f})")
    print(f"  t={t}: ClientC ρ(t)={actual_rho_C:.4f} (期望 {expected_rho_C:.4f})")

    assert abs(actual_rho_A - expected_rho_A) < 1e-6, \
        f"ClientA ρ(t) 不匹配: {actual_rho_A} vs {expected_rho_A}"
    assert abs(actual_rho_C - expected_rho_C) < 1e-6, \
        f"ClientC ρ(t) 不匹配: {actual_rho_C} vs {expected_rho_C}"
    assert actual_rho_A > actual_rho_C, \
        f"ClientA 的 ρ(t) 应高于 ClientC: {actual_rho_A} vs {actual_rho_C}"

    print(f"  [PASS] 端到端验证: ClientA ρ(t)={actual_rho_A:.4f} > ClientC ρ(t)={actual_rho_C:.4f}")
    return True


def test_rho0_logger_tag():
    """测试客户端日志中的 rho 变化标签."""
    print("\n===== 测试: 客户端日志 rho 变化标签 =====")

    cfg = SubsetConfig(T=40, rho_min=0.3, rho_max=0.8)
    K = 10
    device = torch.device('cpu')

    labels = [i % K for i in range(200)]
    ds = CustomDataset(labels, seed=1)

    # 使用一个能捕获日志的 logger
    class LogCapture:
        def __init__(self):
            self.records = []

        def info(self, msg, extra=None):
            tag = extra.get("tag", "") if extra else ""
            self.records.append((tag, msg))

        def warning(self, msg, extra=None):
            tag = extra.get("tag", "") if extra else ""
            self.records.append((tag, msg))

    capture = LogCapture()
    c = SubsetConstructor(config=cfg, num_classes=K, device=device, logger=capture)
    c.set_stats_recorder(recorder=None, client_id=0, client_name="ClientA")

    # 预计算
    c.precompute_adaptive_rho0(ds)

    # 验证日志中包含 "自适应初始比例" 标签
    tags = [r[0] for r in capture.records]
    assert "自适应初始比例" in tags, f"日志应包含 '自适应初始比例' 标签, 实际: {tags}"
    print(f"  预计算日志标签: {[t for t in tags if t]}")

    # 端到端构造, 验证 "动态配比" 标签
    capture.records.clear()
    model = SimpleModel(num_classes=K, feat_dim=32)
    local_proto = torch.randn(K, 32)
    neighbor_protos = [torch.randn(K, 32)]
    data_sizes = [200, 150]

    c.construct_subset(
        model=model, trainset=ds, local_proto=local_proto,
        neighbor_protos=neighbor_protos, data_sizes=data_sizes, current_round=10)

    tags = [r[0] for r in capture.records]
    assert "动态配比" in tags, f"日志应包含 '动态配比' 标签, 实际: {tags}"
    print(f"  构造日志标签: {[t for t in tags if t]}")

    print("  [PASS] 日志标签正确")
    return True


# ======================================================================
# 主程序
# ======================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("冒烟测试: 每个客户端独立的 ρ₀ⁱ 初始化值")
    print("=" * 60)

    tests = [
        test_independent_rho0,
        test_rho0_persistence,
        test_rho0_summary_log,
        test_e2e_different_rho0,
        test_rho0_logger_tag,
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
    print(f"测试结果: {passed}/{len(tests)} 通过", end="")
    if failed:
        print(f", {failed} 失败")
    else:
        print(" ✓ 全部通过")
    print("=" * 60)
    sys.exit(0 if failed == 0 else 1)
