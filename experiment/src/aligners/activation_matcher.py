# src/aligners/activation_matcher.py
"""逐层激活匹配对齐器 (禁止跨层).

每层独立求解置换 P_ℓ (LAP 或 Sinkhorn OT), 不跨层耦合.
对齐目标 = target_model, 被对齐 = source_model.

数学定义 (禁止跨层 = 可分离性约束):
    P_ℓ* = argmax_{P} <P, Z^(target)_ℓ (Z^(source)_ℓ)^T>
    求解后, 对 source 应用 P_ℓ (输出侧) 和 P_{ℓ-1} (输入侧)

置换方向约定 (git-re-basin, 关键):
    _solve_permutation 返回 perm 采用 perm[target]=source 约定, 即 perm[k]=j
    表示对齐后第 k 位 (=target 第 k 个神经元) 填入 source 第 j 个神经元.
    配合 source.weight[perm] (gather), 对齐模型精确落入 target 空间, 使
    DIMAT 的权重平均合并有效. 切勿改回 perm[source]=target (旧实现), 那会
    落回 perm^2 空间, 破坏合并 (见 _solve_permutation 注释与实现文档 FAQ).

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
        prev_out_ch = 0   # 上一层输出通道数 (Conv 输出通道, 用于 Conv->Linear 展平补偿)
        for name, module in aligned.named_modules():
            if not isinstance(module, ALIGNABLE_LAYERS):
                continue
            if name not in target_acts or name not in source_acts:
                continue

            # 应用上一层置换到当前层输入侧
            in_dim = module.weight.size(1)  # 当前层输入维度
            if prev_perm is not None and prev_out_dim == in_dim:
                # 常规 Conv->Conv / Linear->Linear: 输入通道一一对应
                with torch.no_grad():
                    if isinstance(module, nn.Conv2d):
                        # weight: (out, in, kh, kw) -> 重排 in 维
                        module.weight.data = module.weight.data[:, prev_perm, :, :]
                    elif isinstance(module, nn.Linear):
                        # weight: (out, in) -> 重排 in 维
                        module.weight.data = module.weight.data[:, prev_perm]
            elif (prev_perm is not None and in_dim > prev_out_dim
                  and prev_out_ch > 0 and in_dim % prev_out_ch == 0):
                # Conv -> Linear 展平过渡 (如 AlexCifarNet: Conv(64) -> Linear(4096)):
                # 上一层输出通道被置换后, 展平向量的元素顺序随之改变, 必须同步
                # 重排 Linear 的输入列, 否则对齐后模型函数被破坏 (DIMAT 失效根因).
                #   new_flat[j*S + s] = old_flat[prev_perm[j]*S + s],  S = H*W
                #   => flat_perm[j*S + s] = prev_perm[j]*S + s
                with torch.no_grad():
                    S = in_dim // prev_out_ch
                    idx = torch.arange(in_dim, device=module.weight.device)
                    flat_perm = prev_perm.to(module.weight.device)[idx // S] * S + (idx % S)
                    module.weight.data = module.weight.data[:, flat_perm]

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
            prev_out_ch = module.weight.size(0) if isinstance(module, nn.Conv2d) else 0

        return aligned

    def _solve_permutation(self, target_act: torch.Tensor,
                           source_act: torch.Tensor) -> Optional[torch.Tensor]:
        """求解单层置换 (禁止跨层).

        Args:
            target_act: 目标激活 (n, d_T)
            source_act: 源激活 (n, d_S)

        Returns:
            perm: (d_S,), perm[i]=j 表示对齐后第 i 个位 (=target 第 i 个神经元)
                  应填入 source 第 j 个神经元 (即 source.weight[perm][i]
                  = source.weight[j], j=perm[i]). 这是 git-re-basin 约定
                  perm[target]=source, 与下方 weight[perm] 的 gather 语义一致.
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
            # 目标: 求 target->source 映射 perm[i]=j 使 target[i] 对齐到 source[j]
            #       配合下方 weight[perm] (gather), 新模型第 i 位 = source 第 j 位
            #       (j=perm[i]), 从而对齐模型落入 target 空间, 权重平均有效.
            #       注意: 此处 perm 必须采用 perm[target]=source 约定, 否则
            #       会落回 perm^2 空间, 破坏 DIMAT 的权重平均合并 (见实现文档 FAQ).
            cost = -sim.cpu().numpy()  # (d_T, d_S) = (d, d)
            row_ind, col_ind = linear_sum_assignment(cost)
            # row_ind = target 维度索引, col_ind = source 维度索引
            # perm[target_idx] = source_idx
            perm = torch.zeros(d_s, dtype=torch.long, device=source_act.device)
            perm[row_ind] = torch.tensor(col_ind, dtype=torch.long, device=source_act.device)
            return perm
        else:
            # 异构: Sinkhorn OT (本项目未启用剪枝, d_t==d_s 恒成立, 此分支实际不进入;
            #       保留仅作接口兼容). sim: (d_T, d_S), 代价 = -sim =>
            #       T[i,j] 大表示 target i 与 source j 匹配.
            cost = -sim
            T = sinkhorn_assignment(cost, n_iter=self.sinkhorn_iters,
                                    eps=self.sinkhorn_eps)
            # 与 LAP 分支一致的 target->source 约定: 先得到 source->target 的
            # 硬匹配, 再求其逆置换, 保证返回长度 = d_S, 可直接用于
            # source.weight[perm] (gather) 且落回 target 空间.
            match_src2tgt = sinkhorn_to_permutation(T.T)  # (d_S,) source->target
            perm = torch.empty(d_s, dtype=torch.long, device=source_act.device)
            valid = match_src2tgt >= 0
            perm[match_src2tgt[valid]] = torch.arange(d_s, device=source_act.device)[valid]
            # 未匹配的 source 神经元保留原位 (真实剪枝场景需进一步处理, 当前不触发)
            perm[~valid] = torch.arange(d_s, device=source_act.device)[~valid]
            return perm
