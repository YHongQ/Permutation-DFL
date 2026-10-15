"""真实子集 Dataset (v6 重构版).

SubsetDataset 包装真实样本索引, 通过自定义 collate 函数从原始 trainset 加载.
仅用于动态配比阶段的真实样本筛选训练.
"""

from typing import List
import torch
from torch.utils.data import Dataset


class SubsetDataset(Dataset):
    """仅管理真实样本索引的 Dataset.

    真实样本: 存储在原始 trainset 中的索引, 训练时从 trainset 加载完整数据.
    """

    def __init__(self, real_indices: List[int]):
        self.real_indices = [int(i) for i in real_indices]
        self.n_real = len(self.real_indices)

    def __len__(self):
        return self.n_real

    def __getitem__(self, idx):
        if idx < self.n_real:
            return ("real", self.real_indices[idx])
        raise IndexError(f"idx {idx} 越界 (n_real={self.n_real})")


def collate_subset(batch, trainset, device):
    """自定义 collate 函数: 真实样本从 trainset 加载完整数据.

    Args:
        batch: list of (type, data)
        trainset: 原始训练集 (用于加载真实样本)
        device: 计算设备

    Returns:
        real_x, real_y: 真实样本的输入与标签
    """
    real_indices = []
    for item in batch:
        if item[0] == "real":
            real_indices.append(int(item[1]))

    if real_indices:
        real_x = torch.stack([trainset[i][0] for i in real_indices]).to(device)
        real_y = torch.tensor([int(trainset[i][1]) for i in real_indices],
                              dtype=torch.long).to(device)
    else:
        real_x = torch.empty(0).to(device)
        real_y = torch.empty(0, dtype=torch.long).to(device)

    return real_x, real_y
