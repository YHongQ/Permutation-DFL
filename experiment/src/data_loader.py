# src/data_loader.py
"""数据加载与 Dirichlet Non-IID 划分（迁移自 Energy_DFL）.

新增功能（对齐 Energy_DFL DataPreprocess.py）:
  - dirichlet_partition 返回类别分布矩阵 ClientClassDistribution
  - visualize_distribution: 绘制热图 + 堆积柱状图
  - save_distribution_excel: 保存类别分布到 Excel
"""

import os
import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import Subset
from typing import Tuple, Dict, List


class _CIFAR10NoIntegrityCheck(torchvision.datasets.CIFAR10):
    """CIFAR10 子类, 跳过完整性检查 (兼容合成数据)."""

    def _check_integrity(self):
        """跳过 MD5 完整性检查."""
        return True

    def _load_meta(self):
        """跳过元数据文件检查 (兼容合成数据)."""
        # 设置默认元数据属性, 避免读取 batches.meta 文件
        self.classes = [
            "airplane", "automobile", "bird", "cat", "deer",
            "dog", "frog", "horse", "ship", "truck",
        ]
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}


def load_cifar10(data_dir: str, download: bool = True) -> Tuple[torchvision.datasets.CIFAR10,
                                                                  torchvision.datasets.CIFAR10]:
    """加载 CIFAR10，返回 (trainset, testset)."""
    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.4914, 0.4822, 0.4465],
                             std=[0.2023, 0.1994, 0.2010]),
    ])
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.4914, 0.4822, 0.4465],
                             std=[0.2023, 0.1994, 0.2010]),
    ])
    trainset = _CIFAR10NoIntegrityCheck(
        root=data_dir, train=True, download=download, transform=transform_train)
    testset = _CIFAR10NoIntegrityCheck(
        root=data_dir, train=False, download=download, transform=transform_test)
    # 把 targets 转为 Tensor 以兼容 dirichlet 划分（与 Energy_DFL 一致）
    trainset.targets = torch.Tensor(trainset.targets)
    testset.targets = torch.Tensor(testset.targets)
    return trainset, testset


def dirichlet_partition(trainset, num_clients: int, alpha: float,
                        seed: int = 414,
                        min_samples_per_client: int = 0
                        ) -> Tuple[Dict[str, Subset], np.ndarray]:
    """Dirichlet Non-IID 划分.

    返回:
        (client_data: {client_name: Subset}, class_distribution: np.ndarray[num_clients, num_classes])
    """
    from src.utils import Set_ClientName
    torch.manual_seed(seed)
    np.random.seed(seed)
    from scipy.stats import dirichlet

    num_classes = 10  # CIFAR10
    client_data_indices: List[List[int]] = [[] for _ in range(num_clients)]
    # 类别分布矩阵 (与 Energy_DFL 一致)
    class_distribution = np.zeros((num_clients, num_classes), dtype=int)

    for class_idx in range(num_classes):
        class_indices = torch.nonzero(trainset.targets == class_idx).squeeze()
        if len(class_indices) == 0:
            continue
        if len(class_indices.shape) == 0:  # 单元素
            class_indices = class_indices.unsqueeze(0)
        shuffled = class_indices[torch.randperm(len(class_indices))]
        proportions = dirichlet.rvs([alpha] * num_clients,
                                     random_state=seed + class_idx)[0]
        counts = (proportions * len(class_indices)).astype(int)
        # 修正取整误差
        remaining = len(class_indices) - counts.sum()
        if remaining > 0:
            counts[np.argmax(proportions)] += remaining
        start = 0
        for cid in range(num_clients):
            end = start + counts[cid]
            if counts[cid] > 0:
                client_data_indices[cid].extend(shuffled[start:end].tolist())
            # 记录类别分布
            class_distribution[cid, class_idx] = int(counts[cid])
            start = end

    result: Dict[str, Subset] = {}
    for cid in range(num_clients):
        if len(client_data_indices[cid]) < min_samples_per_client:
            # 不足时用全局随机采样补足（保证训练可进行）
            pool = list(range(len(trainset)))
            np.random.shuffle(pool)
            client_data_indices[cid] = pool[:min_samples_per_client]
        np.random.shuffle(client_data_indices[cid])
        result[Set_ClientName(cid)] = Subset(trainset, client_data_indices[cid])
    return result, class_distribution


def visualize_distribution(class_distribution: np.ndarray, save_dir: str,
                            alpha: float, dataset_name: str = "CIFAR10",
                            save_name: str = "Distribution"):
    """数据分布可视化（迁移自 Energy_DFL DataPreprocess.visualize_distribution）.

    生成两张图:
      1. 类别分布热图 (seaborn heatmap, YlOrRd 配色, 带数值标注)
      2. 堆积柱状图 (每客户端各类别样本数堆积)
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import seaborn as sns
    except ImportError:
        sns = None

    os.makedirs(save_dir, exist_ok=True)

    if class_distribution.size == 0 or np.sum(class_distribution) == 0:
        print("Warning: Class distribution is empty.")
        return

    # ========== 1. 热图 ==========
    plt.figure(figsize=(max(12, class_distribution.shape[1] // 2),
                        max(8, class_distribution.shape[0] // 3)))
    if sns is not None:
        ax = sns.heatmap(class_distribution,
                         cmap='YlOrRd',
                         xticklabels=range(class_distribution.shape[1]),
                         annot=True,
                         annot_kws={'size': 8, 'color': 'black'},
                         yticklabels=[f'Client {i}' for i in range(class_distribution.shape[0])])
    else:
        # 退化为 matplotlib imshow
        plt.imshow(class_distribution, cmap='YlOrRd', aspect='auto')
        plt.colorbar(label='Sample Count')
        plt.xticks(range(class_distribution.shape[1]))
        plt.yticks(range(class_distribution.shape[0]),
                   [f'Client {i}' for i in range(class_distribution.shape[0])])
        for i in range(class_distribution.shape[0]):
            for j in range(class_distribution.shape[1]):
                plt.text(j, i, str(class_distribution[i, j]),
                         ha='center', va='center', fontsize=8, color='black')

    plt.title(f"Class Distribution - {dataset_name} (Dirichlet, α={alpha})",
              fontsize=14, pad=20)
    plt.xlabel('Class Index', fontsize=12)
    plt.ylabel('Client Index', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    heatmap_path = os.path.join(save_dir, f"{save_name}_Dirichlet_{alpha}.png")
    plt.tight_layout()
    plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Heatmap saved to: {heatmap_path}")

    # ========== 2. 堆积柱状图 ==========
    plt.figure(figsize=(12, 8))
    total_samples_per_client = class_distribution.sum(axis=1)
    x_positions = np.arange(len(total_samples_per_client))
    bottom = np.zeros(len(total_samples_per_client))
    for class_idx in range(class_distribution.shape[1]):
        class_samples = class_distribution[:, class_idx]
        plt.bar(x_positions, class_samples, bottom=bottom,
                label=f'Class {class_idx}', alpha=0.7)
        bottom += class_samples
    plt.title(f"Class Distribution per Client - {dataset_name} (Dirichlet, α={alpha})",
              fontsize=14)
    plt.xlabel('Client Index', fontsize=12)
    plt.ylabel('Number of Samples', fontsize=12)
    plt.xticks(x_positions, [f'Client {i}' for i in x_positions], rotation=45)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    barplot_path = os.path.join(save_dir, f"{save_name}_Bar_Dirichlet_{alpha}.png")
    plt.savefig(barplot_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Bar plot saved to: {barplot_path}")


def save_distribution_excel(class_distribution: np.ndarray, save_path: str, alpha: float):
    """保存类别分布到 Excel（迁移自 Energy_DFL DataPreprocess.Save_Clients_distribution_Excel）.

    包含:
      - 行: Client_0 ~ Client_N
      - 列: Class_0 ~ Class_K
      - 汇总行/列: Total_Samples, Total_All_Clients
    """
    import pandas as pd
    df = pd.DataFrame(class_distribution)
    df.index = [f'Client_{i}' for i in range(len(df))]
    df.columns = [f'Class_{i}' for i in range(len(df.columns))]
    # 添加汇总行和列
    df['Total_Samples'] = df.sum(axis=1)
    total_row = df.sum(axis=0)
    total_row.name = 'Total_All_Clients'
    df = pd.concat([df, pd.DataFrame([total_row])])
    df.to_excel(save_path, index=True)
    print(f"Clients class distribution saved to: {save_path}")
