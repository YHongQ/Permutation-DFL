# tests/test_data_distribution.py
"""数据分布与可视化单元测试.

验证:
  1. dirichlet_partition 返回 (client_data, class_distribution) 元组
  2. class_distribution 形状为 (num_clients, num_classes), 总和等于训练集大小
  3. visualize_distribution 生成两张图 (热图 + 堆积柱状图)
  4. save_distribution_excel 生成 Excel 文件, 含汇总行/列
"""

import os
import sys
import tempfile

import numpy as np
import torch
from torch.utils.data import TensorDataset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from data_loader import dirichlet_partition, visualize_distribution, save_distribution_excel


def _make_tiny_trainset():
    """构造一个极小的假 CIFAR10 训练集 (避免下载)."""
    # 100 样本, 10 类
    images = torch.randn(100, 3, 32, 32)
    targets = torch.tensor([i % 10 for i in range(100)], dtype=torch.float32)
    ds = TensorDataset(images, targets)
    ds.targets = targets  # 兼容 dirichlet_partition
    return ds


def test_dirichlet_partition_returns_distribution():
    """验证 dirichlet_partition 返回类别分布矩阵."""
    trainset = _make_tiny_trainset()
    client_data, class_dist = dirichlet_partition(
        trainset, num_clients=5, alpha=0.5, seed=42)
    # 形状检查
    assert class_dist.shape == (5, 10), f"Expected (5,10), got {class_dist.shape}"
    # 总样本数应等于训练集大小
    assert class_dist.sum() == 100, f"Total samples {class_dist.sum()} != 100"
    # client_data 是字典
    assert isinstance(client_data, dict)
    assert len(client_data) == 5


def test_visualize_distribution_generates_figures():
    """验证 visualize_distribution 生成热图和堆积柱状图."""
    class_dist = np.random.randint(0, 100, (5, 10))
    with tempfile.TemporaryDirectory() as tmpdir:
        visualize_distribution(class_dist, tmpdir, alpha=0.5,
                                dataset_name="TEST")
        files = os.listdir(tmpdir)
        # 应生成 2 张图
        assert len(files) == 2, f"Expected 2 files, got {len(files)}: {files}"
        assert any("Distribution_Dirichlet_0.5.png" in f for f in files)
        assert any("Bar_Dirichlet_0.5" in f for f in files)


def test_save_distribution_excel():
    """验证 save_distribution_excel 生成含汇总行/列的 Excel."""
    import openpyxl
    class_dist = np.random.randint(0, 100, (5, 10))
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "test_dist.xlsx")
        save_distribution_excel(class_dist, path, alpha=0.5)
        assert os.path.exists(path)
        wb = openpyxl.load_workbook(path)
        ws = wb.active
        # 行: header + 5 clients + 1 total = 7
        assert ws.max_row == 7, f"Expected 7 rows, got {ws.max_row}"
        # 列: Client_0 + 10 classes + Total_Samples = 12
        assert ws.max_column == 12, f"Expected 12 cols, got {ws.max_column}"
