"""DGSR 的探针：固定取本地一批样本，只用于前向诊断，不作为训练目标。"""

from typing import Tuple

import torch


def build_probe(client, cfg, num_classes: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """取 probe_size 个本地样本（固定种子，跨轮可比）；无训练集时用随机张量。"""
    cached = getattr(client, "_dgsr_probe", None)
    if cached is not None:
        return cached

    seed = int(getattr(client, "_i_seed", 0) or 0) + int(client._client_id)
    generator = torch.Generator().manual_seed(seed)
    trainset = getattr(client, "_trainset", None)
    n = int(cfg.probe_size)

    if trainset is not None and len(trainset) > 0:
        idx = torch.randperm(len(trainset), generator=generator)[:min(n, len(trainset))]
        xs = torch.stack([trainset[int(i)][0] for i in idx])
        ys = torch.tensor([int(trainset[int(i)][1]) for i in idx], dtype=torch.long)
    else:
        # 无训练集（test_mode）：确定性随机张量，保证冒烟可跑
        channels = int(getattr(client, "_image_channel", 3) or 3)
        dim = int(getattr(client, "_image_dim", 32) or 32)
        xs = torch.randn(n, channels, dim, dim, generator=generator)
        ys = torch.arange(n, dtype=torch.long) % max(1, num_classes)

    client._dgsr_probe = (xs, ys)
    return xs, ys
