"""冒烟测试启动脚本: 绕过 CIFAR10 MD5 完整性检查后运行实验.

用法: python run_smoke.py
等价于: python run_experiment.py --config config/config_smoke_test.yaml
但会先 monkey-patch torchvision 的 check_integrity 函数使其返回 True.
"""
import sys
import torchvision.datasets.utils as tv_utils
import torchvision.datasets.cifar as cifar_mod

# --- monkey-patch: 跳过 MD5 完整性检查 (合成数据不匹配官方 MD5) ---
# 需同时 patch utils 模块和 cifar 模块中已导入的引用
_noop = lambda *args, **kwargs: True
tv_utils.check_integrity = _noop
cifar_mod.check_integrity = _noop

# --- 正常启动实验 ---
sys.argv = [
    "run_experiment.py",
    "--config", "config/config_smoke_test.yaml",
]
from run_experiment import main
main()
