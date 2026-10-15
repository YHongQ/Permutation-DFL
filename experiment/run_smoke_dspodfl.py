"""DSpodFL 冒烟测试启动脚本: 验证梯度修复后无 NaN.

用法: python run_smoke_dspodfl.py
"""
import sys
import torchvision.datasets.utils as tv_utils
import torchvision.datasets.cifar as cifar_mod

# --- monkey-patch: 跳过 MD5 完整性检查 ---
_noop = lambda *args, **kwargs: True
tv_utils.check_integrity = _noop
cifar_mod.check_integrity = _noop

# --- 正常启动实验 ---
sys.argv = [
    "run_experiment.py",
    "--config", "config/config_smoke_test_dspodfl.yaml",
]
from run_experiment import main
main()
