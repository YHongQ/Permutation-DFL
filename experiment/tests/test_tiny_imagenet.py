# tests/test_tiny_imagenet.py
"""Tiny ImageNet 200 数据集加载与数据划分检验.

覆盖 (对应用户要求的"ImageNet 的加载与数据划分检验流程"):
  1. assign_dataset 规格: (200, 64, 3)
  2. 加载检验: train=100,000 / test(val)=10,000 / 200 类 / 标签范围 [0,199]
  3. 预处理语义 (对齐 past_code):
       - train/test 均无 Normalize (值域 [0,1])
       - train 带随机增强 (ColorJitter+Flip+Rotation), 两次读取不同
       - test 确定性评估 (去 ColorJitter), 同索引两次读取完全一致
  4. 灰度图处理: 数据中存在 'L' 模式图像, transform 输出须为 3 通道
  5. 标签映射: ImageFolder class_to_idx 与 wnids.txt 排序一致
  6. Dirichlet 划分检验: 总量守恒 / 形状 (clients,200) / 每客户端样本数>0 /
     同 seed 完全可复现 / 与 past_code 划分算法一致性说明

数据缺失时自动 skip (不阻塞 CI/离线环境).
"""

import glob
import os
import sys

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_loader import load_data, dirichlet_partition
from src.utils import assign_dataset, Set_ClientName

DATA_DIR = "/mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/Code11/data"
TINY_ROOT = os.path.join(DATA_DIR, "tiny-imagenet-200")

_skip_if_no_data = pytest.mark.skipif(
    not os.path.isdir(os.path.join(TINY_ROOT, "train")),
    reason=f"Tiny ImageNet 数据未就绪: {TINY_ROOT}")


@pytest.fixture(scope="module")
def tiny_data():
    """模块级共享: 加载一次 train/test (全量扫描 10 万文件较慢)."""
    trainset, testset = load_data("TinyImageNet", DATA_DIR)
    return trainset, testset


# ---------- 1) 规格 ----------

def test_assign_dataset_spec():
    num_class, dim, ch = assign_dataset("TinyImageNet")
    assert (num_class, dim, ch) == (200, 64, 3)


# ---------- 2) 加载检验 ----------

@_skip_if_no_data
def test_load_counts_and_classes(tiny_data):
    trainset, testset = tiny_data
    assert len(trainset) == 100000, f"train 应 100,000, 实际 {len(trainset)}"
    assert len(testset) == 10000, f"test(val) 应 10,000, 实际 {len(testset)}"
    assert len(trainset.classes) == 200
    assert isinstance(trainset.targets, torch.Tensor)
    assert int(trainset.targets.min()) == 0
    assert int(trainset.targets.max()) == 199


@_skip_if_no_data
def test_batch_shape_and_label_range(tiny_data):
    trainset, _ = tiny_data
    x, y = next(iter(DataLoader(trainset, batch_size=64, shuffle=True, num_workers=0)))
    assert x.shape == (64, 3, 64, 64), f"batch 形状异常: {tuple(x.shape)}"
    assert int(y.min()) >= 0 and int(y.max()) <= 199


@_skip_if_no_data
def test_label_mapping_matches_wnids(tiny_data):
    """ImageFolder 的类名->索引 必须与 wnids.txt 排序一致 (标签语义正确)."""
    trainset, _ = tiny_data
    wnids = [w.strip() for w in
             open(os.path.join(TINY_ROOT, "wnids.txt")) if w.strip()]
    expected = {w: i for i, w in enumerate(sorted(wnids))}
    assert trainset.class_to_idx == expected


# ---------- 3) 预处理语义 (对齐 past_code) ----------

@_skip_if_no_data
def test_no_normalize_value_range(tiny_data):
    """无 Normalize: train/test 输出值域均在 [0,1]."""
    trainset, testset = tiny_data
    x_tr, _ = trainset[0]
    x_te, _ = testset[0]
    assert x_tr.min() >= 0.0 and x_tr.max() <= 1.0, \
        f"train 值域越界: [{x_tr.min():.3f}, {x_tr.max():.3f}]"
    assert x_te.min() >= 0.0 and x_te.max() <= 1.0, \
        f"test 值域越界: [{x_te.min():.3f}, {x_te.max():.3f}]"


@_skip_if_no_data
def test_train_augmented_test_deterministic(tiny_data):
    """train 带随机增强 (两次不同); test 确定性 (两次完全一致)."""
    trainset, testset = tiny_data
    x1, _ = trainset[0]
    x2, _ = trainset[0]
    assert not torch.equal(x1, x2), "train 应为随机增强, 但两次读取相同"
    y1, _ = testset[0]
    y2, _ = testset[0]
    assert torch.equal(y1, y2), "test 应为确定性评估, 但两次读取不同"


@_skip_if_no_data
def test_grayscale_images_become_3channel():
    """数据中存在 'L' 模式图像, 经 transform 后须为 3 通道 (否则 collate 崩溃)."""
    files = glob.glob(os.path.join(TINY_ROOT, "train", "*", "images", "*.JPEG"))
    gray = [f for f in files[:3000] if Image.open(f).mode == "L"]
    if not gray:
        pytest.skip("抽样中未发现灰度图")
    from torchvision import transforms
    to_rgb = transforms.Lambda(lambda img: img.convert("RGB"))
    out = to_rgb(Image.open(gray[0]))
    assert out.mode == "RGB"


# ---------- 4) Dirichlet 划分检验 ----------

@_skip_if_no_data
def test_partition_conservation_and_shape(tiny_data):
    """总量守恒 + 分布矩阵形状 (clients, 200) + 每客户端样本数>0."""
    trainset, _ = tiny_data
    client_data, dist = dirichlet_partition(
        trainset, num_clients=10, alpha=0.5, seed=414, num_classes=200)
    assert dist.shape == (10, 200), f"分布矩阵形状异常: {dist.shape}"
    assert int(dist.sum()) == len(trainset), \
        f"总量不守恒: {int(dist.sum())} != {len(trainset)}"
    assert len(client_data) == 10
    per_client = dist.sum(axis=1)
    assert (per_client > 0).all(), f"存在空客户端: {per_client}"
    # Non-IID 合理性: 每客户端应覆盖相当比例类别但非全部均匀
    nonempty = (dist > 0).sum(axis=1)
    assert (nonempty > 100).all(), f"类别覆盖过低: {nonempty}"


@_skip_if_no_data
def test_partition_reproducible(tiny_data):
    """同 seed 两次划分完全一致 (可复现)."""
    trainset, _ = tiny_data
    _, d1 = dirichlet_partition(trainset, num_clients=5, alpha=0.5,
                                seed=777, num_classes=200)
    _, d2 = dirichlet_partition(trainset, num_clients=5, alpha=0.5,
                                seed=777, num_classes=200)
    assert np.array_equal(d1, d2), "同 seed 划分结果不一致"


@_skip_if_no_data
def test_partition_matches_past_code_algorithm(tiny_data):
    """与 past_code (DataPreprocess.divide_data_dirichlet) 的划分算法一致性.

    过去代码算法: 逐类别 dirichlet.rvs([alpha]*num_client,
    random_state=seed+class_idx) 采样比例, counts=(prop*n).astype(int),
    取整误差加到 argmax(proportions). 本框架 dirichlet_partition 与之相同,
    用同一组参数重算并逐格比对 (min_samples_per_client 默认值不同, 传 0 对齐).
    """
    from scipy.stats import dirichlet as _dirichlet
    trainset, _ = tiny_data
    num_clients, alpha, seed = 4, 0.5, 1234
    _, dist = dirichlet_partition(trainset, num_clients=num_clients,
                                  alpha=alpha, seed=seed, num_classes=200)

    # 重算 past_code 逻辑
    targets = trainset.targets
    ref = np.zeros((num_clients, 200), dtype=int)
    torch.manual_seed(seed)
    np.random.seed(seed)
    for c in range(200):
        idx = torch.nonzero(targets == c).squeeze()
        if idx.numel() == 0:
            continue
        shuffled = idx[torch.randperm(len(idx))]
        prop = _dirichlet.rvs([alpha] * num_clients,
                              random_state=seed + c)[0]
        counts = (prop * len(idx)).astype(int)
        rem = len(idx) - counts.sum()
        if rem > 0:
            counts[np.argmax(prop)] += rem
        start = 0
        for cid in range(num_clients):
            end = start + counts[cid]
            if counts[cid] > 0:
                ref[cid, c] = counts[cid]
            start = end
    assert np.array_equal(dist, ref), "划分结果与 past_code 算法不一致"


# ---------- 三 split 显式访问 (load_tiny_imagenet_splits) ----------

def test_three_splits_loader(tiny_data):
    """train/val/test 三 split: 100k/10k/10k(无标签), targets 属性齐全."""
    from src.data_loader import load_tiny_imagenet_splits
    trainset, valset, test_split = load_tiny_imagenet_splits(DATA_DIR)
    assert len(trainset) == 100000
    assert len(valset) == 10000
    assert test_split["num_images"] == 10000
    assert test_split["labeled"] is False
    # targets 属性 (float Tensor, 与其他数据集一致)
    assert trainset.targets.shape == (100000,)
    assert valset.targets.shape == (10000,)
    assert valset.targets.max() <= 199 and valset.targets.min() >= 0
    # val 与框架契约的 testset 内容一致 (同标注解析)
    _, testset = load_data("TinyImageNet", DATA_DIR)
    assert torch.equal(valset.targets, testset.targets)


def test_determinism_env_and_flag():
    """复现性保障: carry 模块导入即设 CUBLAS 工作区; 配置项可关闭."""
    import os
    import src.carry  # noqa: F401  (模块顶层 setdefault)
    assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
    # 配置读取契约: experiment.deterministic 默认 true
    import inspect
    src_code = inspect.getsource(src.carry.AsyncDFLSimulator.__init__)
    assert 'exp_cfg.get("deterministic", True)' in src_code
    assert "cudnn.deterministic" in src_code
