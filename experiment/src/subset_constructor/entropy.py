"""标准化熵计算: 量化客户端数据分布偏斜度.

标准化熵 H_norm ∈ [0, 1]:
  H_norm = 1 : 完全均匀 (偏斜度最低)
  H_norm = 0 : 全部样本属于单一类别 (偏斜度最高)

用于自适应初始比例计算:
  ρ₀ⁱ = ρ_min + (ρ_max - ρ_min) · H_normⁱ
"""

from typing import Union
import math
import torch
import numpy as np


def compute_normalized_entropy(
    labels: Union[torch.Tensor, np.ndarray],
    num_classes: int,
) -> float:
    """计算客户端数据分布的标准化熵 H_norm.

    香农熵: H = -Σ p_k · log(p_k)
    标准化熵: H_norm = H / log(K)

    Args:
        labels: (N,) 样本标签 (torch.Tensor 或 np.ndarray)
        num_classes: 类别数 K

    Returns:
        H_norm: 标准化熵, 范围 [0, 1]
            - 1.0: 完全均匀分布
            - 0.0: 单一类别 (完全偏斜)
    """
    # 单类别直接返回完全均匀 (避免除零)
    if num_classes <= 1:
        return 1.0

    # 转 numpy 数组
    if isinstance(labels, torch.Tensor):
        labels_np = labels.detach().cpu().numpy()
    else:
        labels_np = np.asarray(labels)
    labels_np = labels_np.astype(np.int64).flatten()

    N = labels_np.size
    if N == 0:
        return 1.0  # 空数据集视为均匀, 避免数值问题

    # 统计每类样本数
    counts = np.bincount(labels_np, minlength=num_classes)[:num_classes]
    probs = counts / N

    # 仅对非零概率计算 -p·log(p)
    H = 0.0
    for p in probs:
        if p > 0:
            H -= p * math.log(p)

    # 标准化: H / log(K)
    H_norm = H / math.log(num_classes)

    # 数值截断到 [0, 1]
    return float(max(0.0, min(1.0, H_norm)))
