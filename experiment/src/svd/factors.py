"""SVD 低秩因子：分解、还原与字节统计。

口径与 2026-12-09-SVD 实测一致：
- 分解对象为所有 Conv2d/Linear 的 weight，重塑为 (out, in/groups*kh*kw)；
- k = ceil(rank_ratio * min(m,n))，q = min(n, k+oversample)；
- 使用 torch.svd_lowrank(A, q=q, niter=niter)，返回 U(m×q)、S(q)、V(n×q)；
- bias/BN 等未分解张量原样放入 aux，随因子一起传输。
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn


def _matrix_specs(model: nn.Module):
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            yield name + ".weight", tuple(module.weight.shape)
        elif isinstance(module, nn.Conv2d):
            yield name + ".weight", tuple(module.weight.shape)


def decompose_state_dict(model: nn.Module, cfg: dict) -> dict:
    """把当前模型权重分解为低秩因子 dict（CPU 张量）。"""
    ratio = float(cfg.get("rank_ratio", 0.3))
    oversample = int(cfg.get("oversample", 10))
    niter = int(cfg.get("niter", 2))
    state = model.state_dict()
    matrices = {}
    shapes = {}
    decomposed_keys = set()
    for name, shape in _matrix_specs(model):
        m = shape[0]
        n = int(math.prod(shape[1:]))
        k = max(1, math.ceil(ratio * min(m, n)))
        q = min(n, k + oversample)
        # 在权重所在设备上分解 (大模型 CPU 全 SVD 极慢), 结果再落回 CPU
        a = state[name].detach().float().reshape(m, n)
        u, s, v = torch.svd_lowrank(a, q=q, niter=niter)
        matrices[name] = (u.detach().cpu(), s.detach().cpu(), v.detach().cpu())
        shapes[name] = list(shape)
        decomposed_keys.add(name)
    aux = {k: v.detach().cpu().clone()
           for k, v in state.items() if k not in decomposed_keys}
    return {
        "matrices": matrices,
        "shapes": shapes,
        "aux": aux,
        "rank_ratio": ratio,
        "oversample": oversample,
        "niter": niter,
    }


def factors_to_state_dict(factors: dict, template_state_dict: dict) -> dict:
    """把因子还原为与 template_state_dict 键名一致的权重 dict。"""
    out = {k: v.detach().cpu().clone() for k, v in template_state_dict.items()}
    for name, (u, s, v) in factors["matrices"].items():
        u = u.detach().float().cpu()
        s = s.detach().float().cpu()
        v = v.detach().float().cpu()
        w = (u * s) @ v.t()
        shape = tuple(factors["shapes"][name])
        out[name] = w.reshape(shape).to(out[name].dtype)
    for name, tensor in factors["aux"].items():
        out[name] = tensor.detach().cpu().clone()
    return out


def factors_to_model(factors: dict, model: nn.Module) -> nn.Module:
    """用本地模型结构作为模板，把邻居因子还原为临时 nn.Module（CPU）。"""
    import copy
    rebuilt = copy.deepcopy(model).cpu()
    rebuilt.load_state_dict(
        factors_to_state_dict(factors, model.state_dict()), strict=True)
    return rebuilt


def average_factors(factor_list, weight_list) -> dict:
    """按权重对多个客户端的 U/S/V 与 aux 逐元素加权平均。

    注意：U/V 的符号与置换未对齐，这是用户确认的口径；还原权重为近似。
    """
    if not factor_list:
        raise ValueError("factor_list 为空")
    total_w = float(sum(weight_list))
    if total_w <= 0:
        weight_list = [1.0 / len(factor_list)] * len(factor_list)
        total_w = 1.0
    weights = [float(w) / total_w for w in weight_list]

    matrices = {}
    first = factor_list[0]
    for name, (u0, s0, v0) in first["matrices"].items():
        acc_u = u0.detach().float().clone() * weights[0]
        acc_s = s0.detach().float().clone() * weights[0]
        acc_v = v0.detach().float().clone() * weights[0]
        for fac, w in zip(factor_list[1:], weights[1:]):
            u, s, v = fac["matrices"][name]
            acc_u += u.detach().float() * w
            acc_s += s.detach().float() * w
            acc_v += v.detach().float() * w
        matrices[name] = (acc_u, acc_s, acc_v)

    aux = {}
    for name, val0 in first["aux"].items():
        acc = val0.detach().float().clone() * weights[0]
        for fac, w in zip(factor_list[1:], weights[1:]):
            acc += fac["aux"][name].detach().float() * w
        aux[name] = acc.to(val0.dtype)

    return {
        "matrices": matrices,
        "shapes": dict(first["shapes"]),
        "aux": aux,
        "rank_ratio": first.get("rank_ratio", 0.3),
        "oversample": first.get("oversample", 10),
        "niter": first.get("niter", 2),
    }


def factors_byte_size(factors: dict) -> int:
    """因子字节数（仅用于可选日志，不参与通信时间模拟）。"""
    total = 0
    for name, (u, s, v) in factors["matrices"].items():
        for t in (u, s, v):
            total += t.numel() * t.element_size()
    for t in factors["aux"].values():
        total += t.numel() * t.element_size()
    return total
