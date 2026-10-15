"""语义原型聚合 (v5 重构版).

本地原型: 各类特征均值
共识原型: 本地原型 + 邻居原型按数据量加权平均
"""

from typing import List, Optional
import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def compute_local_prototypes_from_dataset(
    model: nn.Module,
    dataset,
    num_classes: int,
    device: torch.device,
    batch_size: int = 2048,
    l2_normalize: bool = True,
) -> torch.Tensor:
    """从数据集计算本地各类语义原型 (特征均值).

    Args:
        model: 本地模型 (需有 forward_with_features 方法)
        dataset: 训练集 (返回 (x, y))
        num_classes: K
        device: 计算设备
        batch_size: 特征提取 batch size
        l2_normalize: 是否对特征做 L2 归一化

    Returns:
        prototypes: (K, d) 各类原型
    """
    model.eval()
    model.to(device)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    class_sums = torch.zeros(num_classes, 0)  # 维度将在首次遇到时确定
    class_counts = torch.zeros(num_classes, dtype=torch.long, device=device)
    feat_dim = None

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device).long()
            _, feats = model.forward_with_features(x)
            if l2_normalize:
                feats = torch.nn.functional.normalize(feats, p=2, dim=1)
            if feat_dim is None:
                feat_dim = feats.size(1)
                class_sums = torch.zeros(num_classes, feat_dim, device=device)
            for k in range(num_classes):
                mask = (y == k)
                if mask.sum() > 0:
                    class_sums[k] += feats[mask].sum(dim=0)
                    class_counts[k] += mask.sum()

    prototypes = torch.zeros(num_classes, feat_dim if feat_dim else 1)
    class_counts_cpu = class_counts.cpu()
    for k in range(num_classes):
        if class_counts_cpu[k] > 0:
            prototypes[k] = (class_sums[k] / class_counts[k].float()).cpu()
    model.cpu()
    return prototypes


def aggregate_consensus_prototypes(
    local_proto: torch.Tensor,
    neighbor_protos: List[torch.Tensor],
    data_sizes: List[int],
) -> torch.Tensor:
    """聚合共识语义原型 (按数据量加权平均, 每类独立计算有效权重).

    Args:
        local_proto: (K, d) 本地原型
        neighbor_protos: 邻居原型列表, 每个为 (K, d)
        data_sizes: [n_local, n_neighbor1, ...] 各客户端数据量

    Returns:
        consensus_proto: (K, d) 共识原型
    """
    if not neighbor_protos:
        return local_proto.clone()

    K, d = local_proto.shape
    consensus = torch.zeros(K, d)

    for k in range(K):
        weighted_sum = torch.zeros(d)
        total_weight = 0.0

        # 本地原型
        if local_proto[k].abs().sum() > 0:
            w = float(data_sizes[0]) if data_sizes else 1.0
            weighted_sum += local_proto[k].float() * w
            total_weight += w

        # 邻居原型
        for i, nb_proto in enumerate(neighbor_protos):
            if nb_proto is None:
                continue
            if nb_proto[k].abs().sum() > 0:
                w = float(data_sizes[i + 1]) if i + 1 < len(data_sizes) else 1.0
                weighted_sum += nb_proto[k].float() * w
                total_weight += w

        if total_weight > 1e-8:
            consensus[k] = weighted_sum / total_weight
        # 否则保持 0 (该类所有客户端都缺失)

    return consensus
