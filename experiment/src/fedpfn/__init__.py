"""TNA-PFN (训练时神经元对齐 + 部分固定神经元锚点) 模块.

公开 method.name = "tna"; 本模块内部沿用论文算法名 FedPFN
(Training-time Neuron Alignment with Partially Fixed Neurons, TPAMI 2026).

核心思想: 所有客户端在同一排列子空间训练 —— 共享确定性梯度掩码,
冻结部分权重作为锚点, 打破排列对称性, 使异步 DFL 聚合时神经元天然对齐.
与 PAN 的差异: PAN 改模型结构 (位置编码), TNA-PFN 只改梯度 (不改结构、
不加通信字节); 掩码版本由仿真虚拟时间驱动, 无需中心服务器.
"""
from .config import (
    DEFAULT_FEDPFN_CONFIG_PATH, FedPFNConfig, LogConfig,
    load_default_fedpfn_config,
)
from .mask import (
    apply_gradient_mask, generate_mask, generate_mask_magnitude,
    select_maskable_params,
)
from .scheduler import MaskScheduler

__all__ = [
    "FedPFNConfig", "LogConfig", "DEFAULT_FEDPFN_CONFIG_PATH",
    "load_default_fedpfn_config", "MaskScheduler",
    "apply_gradient_mask", "generate_mask", "generate_mask_magnitude",
    "select_maskable_params",
]
