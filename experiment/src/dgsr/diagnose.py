"""DGSR 的前向诊断：一批本地样本，比较聚合前后每个神经元的激活变化.

只做前向推理（无梯度、不改参数、不推进仿真时间）。
哪些神经元被重置完全由这里的激活变化结果决定，超参不指定层或单元。
"""
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

from src.dgsr.units import ResetPlan


def capture_activations(model: nn.Module, x: torch.Tensor,
                        layer_names: List[str], batch_size: int,
                        device: torch.device) -> Dict[str, torch.Tensor]:
    """一次前向，缓存各层输出激活（卷积按空间取均值得到每通道一个值）。"""
    acts: Dict[str, torch.Tensor] = {}
    modules = dict(model.named_modules())
    handles = []

    def make_hook(name):
        def hook(_module, _inp, out):
            t = out[0] if isinstance(out, tuple) else out
            t = t.detach()
            if t.dim() > 2:
                t = t.mean(dim=tuple(range(2, t.dim())))
            acts[name] = t.float().cpu()
        return hook

    for name in layer_names:
        module = modules.get(name)
        if module is not None:
            handles.append(module.register_forward_hook(make_hook(name)))
    try:
        model.eval()
        with torch.no_grad():
            for start in range(0, x.size(0), batch_size):
                model(x[start:start + batch_size].to(device))
    finally:
        for handle in handles:
            handle.remove()
    return acts


def activation_changes(pre_model: nn.Module, post_model: nn.Module,
                       x: torch.Tensor, plan: ResetPlan, cfg,
                       device: torch.device) -> Dict[Tuple[int, int], float]:
    """返回每个神经元"聚合前后激活的相对变化"，作为敏感度分数。"""
    names = [layer.layer_name for layer in plan.layers]
    before = capture_activations(pre_model, x, names, cfg.probe_size, device)
    after = capture_activations(post_model, x, names, cfg.probe_size, device)

    changes: Dict[Tuple[int, int], float] = {}
    for layer in plan.layers:
        a_before = before.get(layer.layer_name)
        a_after = after.get(layer.layer_name)
        if a_before is None or a_after is None:
            continue
        n = min(a_before.size(1), a_after.size(1), layer.n_units)
        if n <= 0:
            continue
        delta = (a_after[:, :n] - a_before[:, :n]).norm(dim=0)
        base = a_before[:, :n].norm(dim=0) + 1e-6
        relative = delta / base
        for unit_idx in range(n):
            changes[(layer.layer_idx, unit_idx)] = float(relative[unit_idx].item())
    return changes


def sensitive_units(changes: Dict[Tuple[int, int], float], threshold: float
                    ) -> List[Tuple[Tuple[int, int], float]]:
    """筛出激活变化超阈值的神经元，按变化从大到小排序。"""
    items = [(key, value) for key, value in changes.items() if value > threshold]
    return sorted(items, key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
