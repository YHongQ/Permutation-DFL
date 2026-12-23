"""PruneGrow 梯度掩码工具。

复用 src/fedpfn/mask.py 的 apply_gradient_mask 钩子（backward 后、step 前原地掩码）；
这里只负责把"按通道组"的 0/1 掩码搬到计算设备。不做激活缩放，也不改仿真时间。
"""
import torch

from src.fedpfn.mask import apply_gradient_mask  # noqa: F401  (下游复用同一钩子)


def masks_to_device(masks: dict, device: torch.device) -> dict:
    """把 CPU 掩码字典搬到指定设备（不进 state_dict、不增加通信量）。"""
    return {k: v.to(device) for k, v in masks.items()}
