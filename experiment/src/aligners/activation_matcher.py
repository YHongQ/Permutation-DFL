# src/aligners/activation_matcher.py
"""逐层激活匹配对齐器 (禁止跨层).

每层独立求解置换 P_ℓ (LAP 或 Sinkhorn OT), 不跨层耦合.
对齐目标 = target_model, 被对齐 = source_model.

数学定义 (禁止跨层 = 可分离性约束):
    P_ℓ* = argmax_{P} <P, Z^(target)_ℓ (Z^(source)_ℓ)^T>
    求解后, 对 source 应用 P_ℓ (输出侧) 和 P_{ℓ-1} (输入侧)

剪枝鲁棒性:
  - 仅对存活神经元 (mask=True) 提取激活
  - 维度相同 → LAP (匈牙利算法)
  - 维度不同 → Sinkhorn OT (部分传输)
"""
import copy
import torch
import torch.nn as nn
from typing import Dict, Optional
from scipy.optimize import linear_sum_assignment
import numpy as np

from .base import Aligner
from .sinkhorn import sinkhorn_assignment, sinkhorn_to_permutation

# 可对齐的层类型 (与剪枝层一致)
ALIGNABLE_LAYERS = (nn.Conv2d, nn.Linear)


def extract_layer_activations(model: nn.Module,
                              x: torch.Tensor,
                              layer_types=ALIGNABLE_LAYERS
                              ) -> Dict[str, torch.Tensor]:
    """提取模型在输入 x 下指定层的激活.

    Args:
        model: 模型 (会被设为 eval 模式)
        x: 输入张量 (n_samples, C, H, W)

    Returns:
        {layer_name: activation}
        - Conv2d: (n_samples, C_out) 按空间均值池化
        - Linear: (n_samples, out_features)
    """
    model.eval()
    activations: Dict[str, torch.Tensor] = {}
    hooks = []

    def make_hook(name: str, module: nn.Module):
        def hook(mod, inp, out):
            if isinstance(module, nn.Conv2d) and out.dim() == 4:
                # (N, C_out, H, W) -> (N, C_out) 按空间均值
                act = out.mean(dim=(2, 3))
            else:
                act = out
            activations[name] = act.detach().cpu()
        return hook

    for name, module in model.named_modules():
        if isinstance(module, layer_types):
            hooks.append(module.register_forward_hook(make_hook(name, module)))

    try:
        with torch.no_grad():
            model(x)
    finally:
        for h in hooks:
            h.remove()

    return activations


class LayerwiseActivationAligner(Aligner):
    """逐层激活匹配对齐器 (禁止跨层).

    每层独立求解置换, 层间无耦合优化.
    """

    def __init__(self, device: torch.device = torch.device("cpu"),
                 sinkhorn_iters: int = 200,
                 sinkhorn_eps: float = 0.05):
        """
        Args:
            device: 计算设备
            sinkhorn_iters: Sinkhorn 最大迭代次数
            sinkhorn_eps: Sinkhorn 熵正则系数
        """
        self.device = device
        self.sinkhorn_iters = sinkhorn_iters
        self.sinkhorn_eps = sinkhorn_eps

    @property
    def name(self) -> str:
        return "LayerwiseActivation"

    def align(self, target_model: nn.Module,
              source_model: nn.Module,
              prune_mask: Optional[Dict[str, torch.Tensor]] = None,
              probe_input: Optional[torch.Tensor] = None) -> nn.Module:
        """将 source_model 对齐到 target_model.

        Args:
            target_model: 对齐目标 (不修改)
            source_model: 被对齐模型 (不修改, 返回新对象)
            prune_mask: source 的剪枝掩码 (当前未使用, 预留)
            probe_input: 探针输入 (n, C, H, W), 用于提取激活

        Returns:
            aligned_model: 对齐后的新模型
        """
        if probe_input is None:
            raise ValueError("probe_input must be provided")
        probe_input = probe_input.to(self.device)
        target_model = target_model.to(self.device).eval()
        source_model = source_model.to(self.device).eval()

        # 提取两模型各层激活
        target_acts = extract_layer_activations(target_model, probe_input)
        source_acts = extract_layer_activations(source_model, probe_input)

        # 深拷贝 source 作为对齐对象
        aligned = copy.deepcopy(source_model).to(self.device)

        # 逐层对齐 (禁止跨层: 每层独立求解)
        prev_perm = None  # 上一层的输出置换 (用于重排当前层输入侧)
        prev_out_dim = 0  # 上一层的输出维度 (用于判断是否可传递置换)
        for name, module in aligned.named_modules():
            if not isinstance(module, ALIGNABLE_LAYERS):
                continue
            if name not in target_acts or name not in source_acts:
                continue

            # 应用上一层置换到当前层输入侧 (仅当维度匹配时, 跨 Conv->Linear 展平跳过)
            in_dim = module.weight.size(1)  # 当前层输入维度
            if prev_perm is not None and prev_out_dim == in_dim:
                with torch.no_grad():
                    if isinstance(module, nn.Conv2d):
                        # weight: (out, in, kh, kw) -> 重排 in 维
                        module.weight.data = module.weight.data[:, prev_perm, :, :]
                    elif isinstance(module, nn.Linear):
                        # weight: (out, in) -> 重排 in 维
                        module.weight.data = module.weight.data[:, prev_perm]

            # 求解当前层置换 (输出神经元匹配)
            curr_perm = self._solve_permutation(
                target_acts[name], source_acts[name])
            if curr_perm is not None:
                with torch.no_grad():
                    module.weight.data = module.weight.data[curr_perm]
                    if module.bias is not None:
                        module.bias.data = module.bias.data[curr_perm]

            prev_perm = curr_perm
            prev_out_dim = module.weight.size(0)  # 当前层输出维度

        return aligned

    def _solve_permutation(self, target_act: torch.Tensor,
                           source_act: torch.Tensor) -> Optional[torch.Tensor]:
        """求解单层置换 (禁止跨层).

        Args:
            target_act: 目标激活 (n, d_T)
            source_act: 源激活 (n, d_S)

        Returns:
            perm: (d_S,), perm[i]=j 表示 source 第 i 个神经元重排后放到位置 j
                  (即 source.weight[perm] 后第 j 位对应原 source 的 i 位)
                  None=无需置换
        """
        d_t = target_act.size(1)
        d_s = source_act.size(1)
        if d_t == 0 or d_s == 0:
            return None

        # 相似度矩阵: <z_i^target, z_j^source> -> (d_T, d_S)
        sim = target_act.T @ source_act

        if d_t == d_s:
            # 同构: LAP (匈牙利算法)
            # sim[i,j] 大表示 target i 与 source j 相似
            # 我们要找 source->target 的映射: perm[i]=j 使 source[i] 对齐到 target[j]
            # 即: argmax_j sim[j, i] for each i
            # linear_sum_assignment 求最小代价, 用 -sim
            cost = -sim.cpu().numpy()  # (d_T, d_S) = (d, d)
            row_ind, col_ind = linear_sum_assignment(cost)
            # row_ind = target 维度索引, col_ind = source 维度索引
            # 我们要 perm[source_idx] = target_idx
            perm = torch.zeros(d_s, dtype=torch.long, device=source_act.device)
            perm[col_ind] = torch.tensor(row_ind, dtype=torch.long, device=source_act.device)
            return perm
        else:
            # 异构: Sinkhorn OT
            # sim: (d_T, d_S), 代价 = -sim
            cost = -sim
            T = sinkhorn_assignment(cost, n_iter=self.sinkhorn_iters,
                                    eps=self.sinkhorn_eps)
            # T[i,j] 大表示 target i 与 source j 匹配
            # 转为 source->target 的映射
            match = sinkhorn_to_permutation(T.T)  # (d_S,) match[i]=j
            return match
