"""冒烟测试: 验证子集构造模块端到端核心链路.

覆盖:
  1. 模块导入
  2. 配置加载 (YAML → SubsetConfig)
  3. 标准化熵计算
  4. 自适应初始比例
  5. 动态配比计算
  6. PM 评分 + 两阶段筛选
  7. SubsetDataset + collate_subset
  8. SubsetConstructor 端到端 (真实模型 + 真实数据)
  9. 统计记录器
  10. 配置序列化/反序列化

运行: E:\miniconda3\envs\Py310\python.exe test_smoke.py
"""

import sys
import os
import math
import tempfile
import logging
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import Dataset

# 项目路径
PROJ_ROOT = r"f:\HONG\Postgraduate\Federated Learning\CODE\2026-07\PlanE\experiment"
sys.path.insert(0, PROJ_ROOT)


# ======================================================================
# 辅助: 构造一个简单的带 forward_with_features 的模型
# ======================================================================
class SimpleModel(nn.Module):
    """简单测试模型: 2 层 MLP + forward_with_features."""

    def __init__(self, num_classes=10, feat_dim=32):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 32 * 32, feat_dim),
            nn.ReLU(),
            nn.Linear(feat_dim, feat_dim),
        )
        self.classifier = nn.Sequential(
            nn.Linear(feat_dim, num_classes),
        )

    def forward(self, x):
        feats = self.feature_extractor(x)
        return self.classifier(feats)

    def forward_with_features(self, x):
        feats = self.feature_extractor(x)
        return self.classifier(feats), feats


class DummyDataset(Dataset):
    """简单数据集: 随机图像 + 标签."""

    def __init__(self, n=200, num_classes=10, seed=42):
        rng = np.random.RandomState(seed)
        self.images = torch.from_numpy(
            rng.randn(n, 3, 32, 32).astype(np.float32))
        # 构造不平衡分布 (类 0 样本多, 类 K-1 样本少)
        labels = []
        for i in range(n):
            labels.append(i % num_classes)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.images[idx], int(self.labels[idx])


# ======================================================================
# 冒烟测试用例
# ======================================================================
def smoke_imports():
    """1. 模块导入冒烟测试."""
    print("\n[1/10] 模块导入...", end=" ")
    from src.subset_constructor import SubsetConfig, SubsetConstructor
    from src.subset_constructor.entropy import compute_normalized_entropy
    from src.subset_constructor.pm_filter import (
        compute_dynamic_ratios, two_stage_select, compute_pm_scores,
    )
    from src.subset_constructor.dataset import SubsetDataset, collate_subset
    from src.subset_constructor.stats_recorder import SubsetStatsRecorder
    from src.subset_constructor.prototype import (
        compute_local_prototypes_from_dataset,
        aggregate_consensus_prototypes,
    )
    print("OK")
    return True


def smoke_config_load():
    """2. 配置加载冒烟测试."""
    print("[2/10] 配置加载...", end=" ")
    from src.subset_constructor.config import SubsetConfig
    yaml_path = os.path.join(PROJ_ROOT, "config", "config_subset.yaml")
    cfg = SubsetConfig.from_yaml(yaml_path)

    # 基本断言
    assert cfg.T > 0, "T 必须为正"
    assert 0 < cfg.rho_min <= cfg.rho_max <= 1.0, "rho_min/rho_max 范围错误"
    assert cfg.entropy_bins > 0, "entropy_bins 必须为正"
    assert cfg.feature.batch_size > 0, "batch_size 必须为正"

    # 确认无伪样本属性
    assert not hasattr(cfg, "alpha_0")
    assert not hasattr(cfg, "gamma")
    assert not hasattr(cfg, "pseudo_sample")

    print(f"OK (T={cfg.T}, ρ_min={cfg.rho_min}, ρ_max={cfg.rho_max})")
    return True


def smoke_entropy():
    """3. 标准化熵计算冒烟测试."""
    print("[3/10] 标准化熵计算...", end=" ")
    from src.subset_constructor.entropy import compute_normalized_entropy

    # 均匀分布
    H_uniform = compute_normalized_entropy(torch.tensor([i % 10 for i in range(100)]), 10)
    assert abs(H_uniform - 1.0) < 1e-6

    # 完全偏斜
    H_skew = compute_normalized_entropy(torch.zeros(100, dtype=torch.long), 10)
    assert abs(H_skew - 0.0) < 1e-6

    # 边界: 单类
    H_single = compute_normalized_entropy(torch.tensor([0, 0, 0]), 1)
    assert abs(H_single - 1.0) < 1e-6

    # 边界: 空数据
    H_empty = compute_normalized_entropy(torch.tensor([], dtype=torch.long), 10)
    assert abs(H_empty - 1.0) < 1e-6

    print(f"OK (均匀={H_uniform:.4f}, 偏斜={H_skew:.4f})")
    return True


def smoke_adaptive_rho0():
    """4. 自适应初始比例冒烟测试."""
    print("[4/10] 自适应初始比例...", end=" ")
    from src.subset_constructor.config import SubsetConfig
    cfg = SubsetConfig(T=40, rho_min=0.3, rho_max=0.8)

    # H_norm=1.0 → rho_0 = rho_max
    r1 = cfg.compute_adaptive_rho0(1.0, 100, 10)
    assert abs(r1 - 0.8) < 1e-6

    # H_norm=0.0 → rho_0 = rho_min
    r0 = cfg.compute_adaptive_rho0(0.0, 100, 10)
    assert abs(r0 - 0.3) < 1e-6

    # H_norm=0.5 → 线性插值
    r5 = cfg.compute_adaptive_rho0(0.5, 100, 10)
    assert abs(r5 - 0.55) < 1e-6

    print(f"OK (H=1→{r1:.2f}, H=0→{r0:.2f}, H=0.5→{r5:.2f})")
    return True


def smoke_dynamic_ratios():
    """5. 动态配比计算冒烟测试."""
    print("[5/10] 动态配比计算...", end=" ")
    from src.subset_constructor.pm_filter import compute_dynamic_ratios

    # t=0 → rho = rho_0
    r = compute_dynamic_ratios(0, 40, 0.5, 1000)
    assert abs(r["rho"] - 0.5) < 1e-6
    assert r["D"] == 500
    assert r["D_select"] == r["D"]
    assert "alpha" not in r and "D_gen" not in r

    # t=T → rho = 1.0
    r = compute_dynamic_ratios(40, 40, 0.5, 1000)
    assert abs(r["rho"] - 1.0) < 1e-6
    assert r["D"] == 1000

    # t=T/2 → 线性插值
    r = compute_dynamic_ratios(20, 40, 0.5, 1000)
    assert abs(r["rho"] - 0.75) < 1e-6

    print(f"OK (t=0→ρ=0.5, t=T/2→ρ=0.75, t=T→ρ=1.0)")
    return True


def smoke_pm_and_select():
    """6. PM 评分 + 两阶段筛选冒烟测试."""
    print("[6/10] PM 评分 + 两阶段筛选...", end=" ")
    from src.subset_constructor.pm_filter import compute_pm_scores, two_stage_select

    K = 5
    N = 100
    features = torch.randn(N, 16)
    labels = torch.tensor([i % K for i in range(N)])
    prototypes = torch.randn(K, 16)

    # PM 评分
    scores = compute_pm_scores(features, labels, prototypes, K)
    assert scores.shape == (N,)
    assert (scores >= 0).all()

    # 两阶段筛选
    D_select = 50
    result = two_stage_select(features, labels, scores, K, D_select)
    assert result["selected_idx"].numel() == D_select
    assert len(result["stats"]) == K
    for k in range(K):
        s = result["stats"][k]
        assert "original" in s and "base" in s and "extra" in s and "sel" in s
        assert "gap" not in s and "gen" not in s

    total_sel = sum(result["stats"][k]["sel"] for k in range(K))
    assert total_sel == D_select

    print(f"OK (选中={result['selected_idx'].numel()}, 总计={total_sel})")
    return True


def smoke_dataset_collate():
    """7. SubsetDataset + collate_subset 冒烟测试."""
    print("[7/10] SubsetDataset + collate_subset...", end=" ")
    from src.subset_constructor.dataset import SubsetDataset, collate_subset

    indices = [0, 5, 10, 15, 20, 25]
    ds = SubsetDataset(indices)
    assert len(ds) == 6

    # 模拟 trainset
    class FakeTrainset:
        def __getitem__(self, idx):
            return torch.randn(3, 32, 32), idx % 10

    trainset = FakeTrainset()
    batch = [ds[i] for i in range(3)]
    real_x, real_y = collate_subset(batch, trainset, torch.device('cpu'))
    assert real_x.shape == (3, 3, 32, 32)
    assert real_y.shape == (3,)

    print(f"OK (n_real={len(ds)}, batch_x={real_x.shape})")
    return True


def smoke_constructor_e2e():
    """8. SubsetConstructor 端到端冒烟测试 (真实模型 + 真实数据)."""
    print("[8/10] SubsetConstructor 端到端...", end=" ")
    from src.subset_constructor.config import SubsetConfig
    from src.subset_constructor.constructor import SubsetConstructor

    cfg = SubsetConfig(T=40, rho_min=0.3, rho_max=0.8)
    device = torch.device('cpu')
    K = 10

    model = SimpleModel(num_classes=K, feat_dim=32)
    trainset = DummyDataset(n=200, num_classes=K)
    constructor = SubsetConstructor(config=cfg, num_classes=K, device=device)

    # 模拟本地原型 + 邻居原型
    local_proto = torch.randn(K, 32)
    neighbor_protos = [torch.randn(K, 32), torch.randn(K, 32)]
    data_sizes = [200, 150, 180]

    # 执行构造 (t=10, 应处于动态配比阶段)
    selected_idx, stats = constructor.construct_subset(
        model=model,
        trainset=trainset,
        local_proto=local_proto,
        neighbor_protos=neighbor_protos,
        data_sizes=data_sizes,
        current_round=10,
    )

    # 断言
    assert selected_idx.numel() > 0, "应选中至少 1 个样本"
    assert selected_idx.numel() <= 200, "选中数不能超过总样本数"
    assert constructor._adaptive_rho_0 is not None, "自适应 rho_0 应已计算"
    assert 0.3 <= constructor._adaptive_rho_0 <= 0.8, "rho_0 应在 [rho_min, rho_max]"

    # 验证 stats 结构
    for k in range(K):
        assert k in stats
        assert "original" in stats[k]
        assert "selected_real" in stats[k]
        assert "pseudo" not in stats[k], "stats 中不应有伪样本字段"
    assert "_ratios" in stats
    assert "rho" in stats["_ratios"]
    assert "D" in stats["_ratios"]
    assert "D_gen" not in stats["_ratios"], "ratios 中不应有 D_gen"

    n_sel = selected_idx.numel()
    rho_0 = constructor._adaptive_rho_0
    print(f"OK (ρ₀ⁱ={rho_0:.4f}, 选中={n_sel}, D={stats['_ratios']['D']})")
    return True


def smoke_stats_recorder():
    """9. 统计记录器冒烟测试."""
    print("[9/10] 统计记录器...", end=" ")
    from src.subset_constructor.stats_recorder import SubsetStatsRecorder

    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = os.path.join(tmpdir, "test_stats.xlsx")
        recorder = SubsetStatsRecorder(out_path, num_classes=5)

        # 模拟 ratios 和 stats
        ratios = {"rho": 0.6, "D": 60, "D_select": 60}
        stats = {k: {"original": 20, "selected_real": 12} for k in range(5)}
        stats["_ratios"] = ratios

        recorder.record(
            sheet_name="Client00001",
            time=1.5,
            comm_round=10,
            client_id=1,
            ratios=ratios,
            stats=stats,
        )

        # 验证文件已生成
        assert os.path.exists(out_path), "统计文件应已生成"

        # 验证可读取
        from openpyxl import load_workbook
        wb = load_workbook(out_path)
        assert "Client00001" in wb.sheetnames
        ws = wb["Client00001"]
        # 表头应不包含 alpha/beta/D_gen/gen_k/total_pseudo
        headers = [cell.value for cell in ws[1]]
        assert "alpha" not in headers, "表头不应有 alpha"
        assert "beta" not in headers, "表头不应有 beta"
        assert "D_Gen" not in headers, "表头不应有 D_Gen"
        assert "total_pseudo" not in headers, "表头不应有 total_pseudo"

    print("OK (Excel 已生成, 表头无伪样本列)")
    return True


def smoke_config_serialization():
    """10. 配置序列化/反序列化冒烟测试."""
    print("[10/10] 配置序列化/反序列化...", end=" ")
    from src.subset_constructor.config import SubsetConfig

    cfg = SubsetConfig(T=40, rho_min=0.25, rho_max=0.85, entropy_bins=15)
    d = cfg.to_dict()

    # 确认字典无伪样本字段
    assert "alpha_0" not in d
    assert "gamma" not in d
    assert "pseudo_sample" not in d

    # 保存 → 重载
    with tempfile.TemporaryDirectory() as tmpdir:
        yaml_path = os.path.join(tmpdir, "tmp_config.yaml")
        cfg.save_yaml(yaml_path)
        cfg2 = SubsetConfig.from_yaml(yaml_path)
        assert cfg2.T == cfg.T
        assert abs(cfg2.rho_min - cfg.rho_min) < 1e-6
        assert abs(cfg2.rho_max - cfg.rho_max) < 1e-6
        assert cfg2.entropy_bins == cfg.entropy_bins

    print(f"OK (T={cfg.T}, ρ_min={cfg.rho_min}, ρ_max={cfg.rho_max})")
    return True


# ======================================================================
# 主程序
# ======================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("冒烟测试: 子集构造模块端到端验证")
    print("=" * 60)

    tests = [
        smoke_imports,
        smoke_config_load,
        smoke_entropy,
        smoke_adaptive_rho0,
        smoke_dynamic_ratios,
        smoke_pm_and_select,
        smoke_dataset_collate,
        smoke_constructor_e2e,
        smoke_stats_recorder,
        smoke_config_serialization,
    ]

    passed = 0
    failed = 0
    for test in tests:
        try:
            if test():
                passed += 1
        except Exception as e:
            failed += 1
            print(f"FAIL")
            print(f"  原因: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 60)
    print(f"冒烟测试结果: {passed}/{len(tests)} 通过", end="")
    if failed:
        print(f", {failed} 失败")
    else:
        print(" ✓ 全部通过")
    print("=" * 60)
    sys.exit(0 if failed == 0 else 1)
