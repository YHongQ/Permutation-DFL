# verify_datasets.py
"""数据一致性验证: 确认 experiment 加载的各数据集与标准数据集一致.

对每个数据集执行:
  1) 规模断言: train/test 样本数与标准值逐一比对
  2) 类别断言: assign_dataset 返回类别数 == 标签 max+1 == 唯一标签数
  3) 标签断言: 标签范围 == [0, num_classes-1] (覆盖 EMNIST 重映射 / SVHN 10->0)
  4) 形状断言: transform 后张量 shape == (C, H, W) 且与 assign_dataset 一致
  5) 数值断言: dtype=float32, 取值有限, 像素均值量级合理 (标准化后 |mean|<3)
  6) 划分断言: dirichlet_partition 总量守恒, class_distribution 维度正确,
     每客户端样本数 > 0
  7) 模型断言: 配套模型 init + forward + forward_with_features 输出形状正确

用法 (experiment 目录下):
    python verify_datasets.py                 # 验证全部数据集
    python verify_datasets.py CIFAR10 EMNIST  # 只验证指定数据集
"""

import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import load_data, dirichlet_partition
from src.models import init_model
from src.utils import assign_dataset

DATA_DIR = "/mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/Code11/data"

# 标准数据集规格 (train/test 规模, 与官方发布一致)
STANDARD_SIZES = {
    "CIFAR10": (50000, 10000),
    "CIFAR100": (50000, 10000),
    "EMNIST": (124800, 20800),        # letters split
    "FashionMNIST": (60000, 10000),
    "QMNIST": (60000, 10000),         # train / test10k
    "SVHN": (73257, 26032),
    "MNIST": (60000, 10000),
}

# 数据集 -> 配套模型 (config 约定的配对)
PAIRED_MODEL = {
    "CIFAR10": "AlexCifarNet",
    "CIFAR100": "AlexCifarNet",
    "EMNIST": "LeNet",
    "FashionMNIST": "LeNet",
    "QMNIST": "LeNet",
    "SVHN": "AlexCifarNet",
    "MNIST": "LeNet",
}

NUM_CLIENTS = 5  # 划分验证用的客户端数


def verify_dataset(name: str) -> list:
    """验证单个数据集, 返回 (检查项, 结果, 详情) 行列表."""
    rows = []
    num_class, image_dim, image_channel = assign_dataset(name)
    std_train, std_test = STANDARD_SIZES[name]

    trainset, testset = load_data(name, DATA_DIR, download=False)

    # --- 1) 规模 ---
    n_train, n_test = len(trainset), len(testset)
    ok = (n_train == std_train and n_test == std_test)
    rows.append(("规模", ok,
                 f"train={n_train} (标准 {std_train}), test={n_test} (标准 {std_test})"))

    # --- 2) 类别数 ---
    tr_labels = trainset.targets.long()
    te_labels = testset.targets.long()
    uniq = torch.unique(tr_labels)
    n_uniq = int(uniq.numel())
    ok = (n_uniq == num_class and int(tr_labels.max()) + 1 == num_class)
    rows.append(("类别数", ok,
                 f"assign_dataset={num_class}, 训练集唯一标签={n_uniq}, "
                 f"max+1={int(tr_labels.max()) + 1}"))

    # --- 3) 标签范围 (train/test 一致) ---
    ok = (int(tr_labels.min()) == 0 and int(tr_labels.max()) == num_class - 1
          and int(te_labels.min()) == 0 and int(te_labels.max()) <= num_class - 1)
    rows.append(("标签范围", ok,
                 f"train=[{int(tr_labels.min())},{int(tr_labels.max())}], "
                 f"test=[{int(te_labels.min())},{int(te_labels.max())}], "
                 f"期望 [0,{num_class - 1}]"))

    # --- 4) 形状/dtype/数值 ---
    loader = DataLoader(testset, batch_size=8, shuffle=False)
    x, y = next(iter(loader))
    shape_ok = tuple(x.shape[1:]) == (image_channel, image_dim, image_dim)
    dtype_ok = (x.dtype == torch.float32)
    finite_ok = bool(torch.isfinite(x).all())
    mean_ok = bool(x.mean().abs() < 3.0)   # 标准化后量级
    ok = shape_ok and dtype_ok and finite_ok and mean_ok
    rows.append(("形状/数值", ok,
                 f"batch={tuple(x.shape)} (期望 (·,{image_channel},{image_dim},{image_dim})), "
                 f"dtype={x.dtype}, finite={finite_ok}, |mean|={x.mean().abs():.3f}"))

    # --- 5) Dirichlet 划分 ---
    partition, dist = dirichlet_partition(
        trainset, NUM_CLIENTS, 0.4, seed=414, num_classes=num_class)
    total = sum(len(v) for v in partition.values())
    shape2 = dist.shape == (NUM_CLIENTS, num_class)
    min_client = min(len(v) for v in partition.values())
    ok = (total == n_train and shape2 and min_client > 0)
    rows.append(("Dirichlet划分", ok,
                 f"总量={total} (期望 {n_train}), dist形状={dist.shape} "
                 f"(期望 ({NUM_CLIENTS},{num_class})), 最少客户端样本={min_client}"))

    # --- 6) 配套模型前向 ---
    model_name = PAIRED_MODEL[name]
    model = init_model(model_name, num_class, image_channel, image_dim=image_dim)
    model.eval()
    with torch.no_grad():
        logits, feat = model.forward_with_features(x)
    ok = (tuple(logits.shape) == (8, num_class) and feat.dim() == 2)
    rows.append(("配套模型", ok,
                 f"{model_name}: logits={tuple(logits.shape)} "
                 f"(期望 (8,{num_class})), features={tuple(feat.shape)}"))

    return rows


def main():
    targets = sys.argv[1:] or list(STANDARD_SIZES.keys())
    # MNIST 数据未就绪, 默认不验证
    targets = [t for t in targets if t != "MNIST"]

    all_ok = True
    print("=" * 100)
    print("数据一致性验证 (experiment/src/data_loader.load_data vs 标准数据集)")
    print("=" * 100)
    for name in targets:
        print(f"\n[{name}] ({PAIRED_MODEL[name]})")
        print("-" * 100)
        for item, ok, detail in verify_dataset(name):
            mark = "PASS" if ok else "FAIL"
            all_ok = all_ok and ok
            print(f"  {mark}  {item:10s} | {detail}")

    print("\n" + "=" * 100)
    print("总结: " + ("全部通过 (ALL PASS)" if all_ok else "存在失败项 (SOME FAILED)"))
    print("=" * 100)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
