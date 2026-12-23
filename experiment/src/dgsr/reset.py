"""DGSR 的重置执行：按种子重新初始化神经元，并静默它的输出通道.

同一 (共享基准种子, 本地通信轮次, 层号, 神经元号) 在所有客户端得到
逐比特相同的参数；不同轮次得到新的随机特征。不触碰仿真时间与优化器。
"""
import hashlib

import torch
import torch.nn as nn

from src.dgsr.units import ResetUnit

_SEED_OFFSET = 3000017  # 内部偏移，避免与其它方法的派生种子碰撞


def _stable_hash(text: str) -> int:
    return int.from_bytes(hashlib.md5(text.encode("utf-8")).digest()[:8], "big")


def derive_seed(base_seed: int, round_idx: int, layer_idx: int, unit_idx: int) -> int:
    """共享基准种子 + 本地通信轮次 + 层号 + 神经元号 → 重置种子。"""
    key = f"{int(base_seed)}|{int(round_idx)}|{int(layer_idx)}|{int(unit_idx)}|{_SEED_OFFSET}"
    return _stable_hash(key)


def reset_unit(model: nn.Module, unit: ResetUnit, seed: int) -> int:
    """把一个神经元重置为种子生成的初值，并把下一层读取它的列置零。

    Returns:
        实际写入的入边参数量（权重 + 偏置），用于预算对账。
    """
    state = model.state_dict()
    written = 0
    for key, sl, role in unit.slices:
        if key not in state:
            continue
        tensor = state[key]
        if role == "col":
            # 下一层读这个通道的列 → 置零，新特征静默入场
            with torch.no_grad():
                tensor[sl].zero_()
            continue
        if role != "row":
            continue
        with torch.no_grad():
            if tensor.dim() <= 1:  # 偏置
                tensor[sl].zero_()
                written += int(tensor[sl].numel())
                continue
            tensor_seed = _stable_hash(f"{seed}|{key}|row")
            target = tensor[sl]
            # 生成器必须与参数同设备（CPU 参数用 CPU 生成器，CUDA 参数用 CUDA 生成器），
            # 否则 normal_ 会报 "Expected a 'cuda' device type for generator"。
            generator = torch.Generator(device=target.device).manual_seed(tensor_seed)
            nn.init.kaiming_normal_(target, a=0.0, mode="fan_in",
                                    nonlinearity="relu", generator=generator)
            written += int(target.numel())
    return written
