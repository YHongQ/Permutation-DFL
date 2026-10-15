"""模块导入验证."""
import sys
sys.path.insert(0, r"f:\HONG\Postgraduate\Federated Learning\CODE\2026-07\PlanE\experiment")

from src.subset_constructor import SubsetConfig, SubsetConstructor
from src.subset_constructor.entropy import compute_normalized_entropy
from src.subset_constructor.pm_filter import (
    compute_dynamic_ratios, two_stage_select, compute_pm_scores,
)
from src.subset_constructor.dataset import SubsetDataset, collate_subset
from src.subset_constructor.stats_recorder import SubsetStatsRecorder

print("所有模块导入成功")

cfg = SubsetConfig()
print(f"配置属性: T={cfg.T}, rho_min={cfg.rho_min}, rho_max={cfg.rho_max}, entropy_bins={cfg.entropy_bins}")
print(f"无伪样本属性: alpha_0={hasattr(cfg, 'alpha_0')}, gamma={hasattr(cfg, 'gamma')}, pseudo_sample={hasattr(cfg, 'pseudo_sample')}")
print(f"rho_0 (回退值): {cfg.rho_0}")
print(f"compute_adaptive_rho0 方法: {hasattr(cfg, 'compute_adaptive_rho0')}")

# 验证 SubsetConstructor 可实例化
import torch
constructor = SubsetConstructor(config=cfg, num_classes=10, device=torch.device('cpu'))
print(f"SubsetConstructor 实例化成功")
print(f"  无 generator 属性: {not hasattr(constructor, 'generator')}")
print(f"  有 _adaptive_rho_0 属性: {hasattr(constructor, '_adaptive_rho_0')}")
print(f"  _adaptive_rho_0 初始值: {constructor._adaptive_rho_0}")

print("\n模块导入与实例化验证全部通过!")
