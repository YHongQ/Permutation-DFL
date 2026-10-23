"""PAN (Position-Aware Neurons, 位置感知神经元) 模块.

来源: Li et al., "Federated Learning with Position-Aware Neurons", CVPR 2022.

核心思想:
    传统神经元与其所处位置无关, 使神经网络具有排列不变性 (permutation invariance),
    在 FL 中导致不同客户端按坐标平均时参数错位. PAN 把只与位置有关的位置编码
    (position encodings) 加/乘到神经元输出上, 使神经元与位置强耦合,
    从而关闭排列不变性, 让各客户端的参数在训练过程中保持预对齐.

论文定义 (Eq.2~Eq.5):
    PAN+ (add): h_l = f(W_l·h_{l-1} + b_l + e_l),  e_j = A·sin(2π·T·j/J)
    PAN◦ (mul): h_l = f((W_l·h_{l-1} + b_l) ⊙ e_l), e_j = 1 + A·sin(2π·T·j/J)

组件:
  - pe_func: 位置编码生成 (sin_pe_func / build_pe_masks / build_pe_fc_masks / apply_pe)
  - config : PANConfig 加载与校验 + 默认配置自动导入 + 模型名自动映射

使用方式 (与主工程的对接见 src/config_loader.py::resolve_method):
    主配置只写 method.name: "pan",
    细节参数由本模块自动从 config/config_pan.yaml 导入.
"""

from .config import (
    DEFAULT_PAN_CONFIG_PATH,
    PAN_MODEL_MAP,
    LogConfig,
    PANConfig,
    has_pan_variant,
    load_default_pan_config,
    resolve_pan_model_name,
)
from .pe_func import apply_pe, build_pe_fc_masks, build_pe_masks, sin_pe_func

__all__ = [
    "PANConfig",
    "LogConfig",
    "DEFAULT_PAN_CONFIG_PATH",
    "PAN_MODEL_MAP",
    "load_default_pan_config",
    "has_pan_variant",
    "resolve_pan_model_name",
    "sin_pe_func",
    "build_pe_masks",
    "build_pe_fc_masks",
    "apply_pe",
]
