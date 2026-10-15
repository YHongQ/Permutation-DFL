"""子集权重聚合冒烟测试启动脚本: 跳过 CIFAR10 MD5 完整性检查后运行实验."""
import sys
import torchvision.datasets.utils as tv_utils
import torchvision.datasets.cifar as cifar_mod

# --- monkey-patch: 跳过 MD5 完整性检查 (合成数据不匹配官方 MD5) ---
_noop = lambda *args, **kwargs: True
tv_utils.check_integrity = _noop
cifar_mod.check_integrity = _noop

# --- 正常启动实验 ---
sys.argv = [
    "run_experiment.py",
    "--config", "config/config_smoke_test_subset_weight.yaml",
]
from run_experiment import main
main()