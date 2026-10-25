"""确定性梯度掩码生成与应用.

同一 (seed, version, 参数名) → 逐比特相同的掩码, 全客户端无通信复算.
"""
import hashlib
import numpy as np
import torch


def select_maskable_params(model, mask_bias: bool, exclude_patterns) -> dict:
    """按作用范围筛选需要掩码的参数: {name: shape_tuple}."""
    shapes = {}
    for name, p in model.named_parameters():
        lname = name.lower()
        if not mask_bias and lname.endswith(".bias"):
            continue
        if any(pat in lname for pat in exclude_patterns):
            continue
        shapes[name] = tuple(p.shape)
    return shapes


def generate_mask(seed: int, version: int, rho: float,
                 param_shapes: dict) -> dict:
    """生成某版本的梯度掩码: {name: FloatTensor(0/1)}. 0=冻结, 1=可更新."""
    mask_dict = {}
    for layer_name, shape in param_shapes.items():
        digest = hashlib.md5(f"{seed}_{version}_{layer_name}".encode()).digest()
        # 取 32 位 (4 字节) 作为 RandomState 种子, 必落在 [0, 2**32-1] 合法范围
        layer_seed = int.from_bytes(digest[:4], "big")
        rng = np.random.RandomState(layer_seed)
        total = int(np.prod(shape))
        n_fixed = int(total * rho)
        flat = np.ones(total, dtype=np.float32)
        if n_fixed > 0:
            flat[rng.choice(total, size=n_fixed, replace=False)] = 0.0
        mask_dict[layer_name] = torch.from_numpy(flat.reshape(shape))
    return mask_dict


def generate_mask_magnitude(model, rho: float, param_shapes: dict) -> dict:
    """Magnitude-based 锚点: 冻结 |w| 最大的前 rho 比例 (版本无关, 初始化确定)."""
    mask_dict = {}
    for name, p in model.named_parameters():
        if name not in param_shapes:
            continue
        flat_abs = p.detach().abs().flatten()
        k = int(flat_abs.numel() * rho)
        if k <= 0:
            mask_dict[name] = torch.ones_like(p, dtype=torch.float32)
            continue
        threshold = flat_abs.topk(k).values[-1]
        mask_dict[name] = (p.detach().abs() < threshold).float()
    return mask_dict


def apply_gradient_mask(model: torch.nn.Module, mask_dict: dict):
    """在 loss.backward() 之后、optimizer.step() 之前调用 (in-place)."""
    if mask_dict is None:
        return
    device = next(model.parameters()).device
    for name, param in model.named_parameters():
        if name in mask_dict and param.grad is not None:
            param.grad.mul_(mask_dict[name].to(device))
