"""DGSR：聚合后按本地前向激活变化重置敏感神经元.

    config   - 5 个直观超参（重置比例、持续轮数、衰减曲线等）
    units    - 神经元定位（复用 src/prunegrow/ladder.py 的切片工具）
    probe    - 本地一批样本的探针
    diagnose - 一批前向，算聚合前后每个神经元的激活变化
    reset    - 按（共享种子 + 轮次 + 层 + 神经元）确定性重置
"""
from src.dgsr.config import (
    DEFAULT_DGSR_CONFIG_PATH, D_REF, DGSRConfig, load_default_dgsr_config,
)
from src.dgsr.diagnose import activation_changes, capture_activations, sensitive_units
from src.dgsr.probe import build_probe
from src.dgsr.reset import derive_seed, reset_unit
from src.dgsr.units import ResetPlan, ResetUnit, build_reset_plan, count_by_layer

__all__ = [
    "DEFAULT_DGSR_CONFIG_PATH", "D_REF", "DGSRConfig", "load_default_dgsr_config",
    "ResetPlan", "ResetUnit", "build_reset_plan", "count_by_layer",
    "build_probe", "capture_activations", "activation_changes", "sensitive_units",
    "derive_seed", "reset_unit",
]
