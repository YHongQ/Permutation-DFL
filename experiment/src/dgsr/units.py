"""DGSR 的神经元定位：复用 PruneGrow 的层扫描与切片工具.

一个"单元"= 一个卷积核 / 一个神经元的全部入边参数（权重 + 偏置）。
重置时同时把它输出的通道在下一层对应的入边列置零，让新特征静默入场。
输出层不参与重置（类别顺序有语义，不存在置换对称）。
"""
from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch.nn as nn

from src.prunegrow.ladder import LayerSpec, branch_slices, scan_layer_specs

SliceSpec = Tuple[str, Tuple[slice, ...], str]  # (参数名, 切片, 角色)


@dataclass
class ResetUnit:
    layer_idx: int
    layer_name: str
    unit_idx: int
    in_cost: int            # 该单元的入边参数量（权重 + 偏置）
    slices: List[SliceSpec]


@dataclass
class LayerUnits:
    layer_idx: int
    layer_name: str
    weight_key: str
    kind: str
    n_units: int
    units: List[ResetUnit]


@dataclass
class ResetPlan:
    layers: List[LayerUnits]
    specs: List[LayerSpec]
    total_params: int

    def all_units(self) -> List[ResetUnit]:
        return [u for layer in self.layers for u in layer.units]


def build_reset_plan(model: nn.Module) -> ResetPlan:
    """扫描模型结构得到可重置单元清单（不修改模型）。"""
    specs = scan_layer_specs(model, g=1)
    n_usable = len(specs) - 1 if len(specs) > 1 else len(specs)  # 排除输出层

    modules = dict(model.named_modules())
    layers: List[LayerUnits] = []
    for i in range(n_usable):
        spec = specs[i]
        module = modules.get(spec.prefix)
        if module is None or not hasattr(module, "weight"):
            continue
        weight = module.weight
        # 每个输出单元对应的入边数：conv=kernel*kernel*in_channels，linear=in_features
        w_per_unit = int(weight[0].numel()) if weight.dim() >= 2 else 1
        in_cost = w_per_unit + (1 if spec.bias_key is not None else 0)
        units = [
            ResetUnit(layer_idx=i, layer_name=spec.prefix, unit_idx=u,
                      in_cost=in_cost, slices=branch_slices(specs, i, u, 1))
            for u in range(spec.M)
        ]
        layers.append(LayerUnits(
            layer_idx=i, layer_name=spec.prefix, weight_key=spec.weight_key,
            kind=spec.kind, n_units=spec.M, units=units))

    total_params = int(sum(p.numel() for p in model.parameters()))
    return ResetPlan(layers=layers, specs=specs, total_params=total_params)


def count_by_layer(items: Dict[Tuple[int, int], float] | List[ResetUnit]
                   ) -> Dict[int, int]:
    """按层统计神经元个数（日志用）：支持 {key: value} 或单元列表。"""
    counts: Dict[int, int] = {}
    if isinstance(items, dict):
        for layer_idx, _ in items:
            counts[layer_idx] = counts.get(layer_idx, 0) + 1
    else:
        for unit in items:
            counts[unit.layer_idx] = counts.get(unit.layer_idx, 0) + 1
    return counts
