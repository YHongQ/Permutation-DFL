# src/utils.py
"""通用工具函数（迁移自 Energy_DFL）."""

import os
import time


def assign_dataset(dataset_name: str):
    """返回 (num_class, image_dim, image_channel).

    数据集-模型配套 (输入规格):
        28×28×1 (10类):  FashionMNIST, QMNIST, MNIST   -> LeNet
        28×28×1 (26类):  EMNIST (letters, 标签已重映射)  -> LeNet
        32×32×3 (10类):  CIFAR10, SVHN                  -> AlexCifarNet/CNN/ResNet/VGG
        32×32×3 (100类): CIFAR100                       -> AlexCifarNet(100)/ResNet/VGG
        64×64×3 (200类): TinyImageNet                   -> ResNet(标准ImageNet stem)/VGG_bn
    """
    table = {
        "MNIST": (10, 28, 1),
        "FashionMNIST": (10, 28, 1),
        "EMNIST": (26, 28, 1),          # letters split, 标签 1-26 已重映射为 0-25
        "QMNIST": (10, 28, 1),
        "CIFAR10": (10, 32, 3),
        "CIFAR100": (100, 32, 3),
        "SVHN": (10, 32, 3),
        "TinyImageNet": (200, 64, 3),   # train 100k / val 10k (作测试集) / test 10k (无标签, 不用)
    }
    if dataset_name not in table:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    return table[dataset_name]


def Set_ClientName(index: int) -> str:
    """Client00000 格式."""
    return f"Client{index:05d}"


def Get_ClientID(name: str) -> int:
    """从 Client00000 提取 ID."""
    return int(name.split("Client")[-1])


def MakeOutDir(res_root: str, dataset_name: str, model_name: str,
               algorithm: str = None, method: str = None) -> str:
    """创建带时间戳的结果目录.

    目录名格式:
        {dataset}_{model}_{algorithm}_{method}_{YYYYmmdd_HHMMSS}
    例:
        CIFAR10_AlexCifarNetPAN_dfedavg_pan_20260924_114220
        CIFAR10_AlexCifarNet_dfedavg_none_20260924_114300

    其中 algorithm 为聚合/更新算法 (dfedavg/dfedsam/dspodfl/dsgd),
    method 为解决神经元置换错位的手段 (pan/subset/none),
    便于直接从目录名区分实验配置.

    Args:
        res_root: 结果根目录
        dataset_name: 数据集名
        model_name: 模型名 (开启 PAN 时已自动带上 PAN 后缀)
        algorithm: 聚合/更新算法名, None 时不参与命名
        method: 方法层名字, None 时不参与命名
    """
    if not os.path.exists(res_root):
        os.makedirs(res_root)
    parts = [dataset_name, model_name]
    if algorithm:
        parts.append(str(algorithm).lower())
    if method:
        parts.append(str(method).lower())
    parts.append(time.strftime('%Y%m%d_%H%M%S'))
    dir_name = "_".join(parts)
    out_dir = os.path.join(res_root, dir_name)
    os.makedirs(out_dir, exist_ok=True)
    return out_dir
