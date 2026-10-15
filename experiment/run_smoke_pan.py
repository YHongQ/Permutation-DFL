"""冒烟测试启动脚本: 跳过 CIFAR10 MD5 完整性检查后运行实验 (适配 PAN/基线).

用法:
    python run_smoke_pan.py                                  # PAN 冒烟
    python run_smoke_pan.py config/config_smoke_baseline.yaml  # 基线对照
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
config = sys.argv[1] if len(sys.argv) > 1 else "config/config_smoke_pan.yaml"
sys.argv = [
    "run_experiment.py",
    "--config", config,
]
from run_experiment import main

main()
