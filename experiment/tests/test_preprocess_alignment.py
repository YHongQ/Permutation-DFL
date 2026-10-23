# tests/test_preprocess_alignment.py
"""预处理对齐 past_code 的量化验证.

方法: 不 import past_code (其含 sys.path.append('../main_branch') 副作用),
而是按 past_code/utils.py::load_data 的分支逻辑在本文件中独立重建参考
transform, 与框架现行 transform 做对比:

  1. CIFAR100 (确定性管线): 同图输出须逐比特一致 (torch.equal);
  2. TinyImageNet train (随机增强管线): 同随机种子下输出须逐比特一致
     (证明增强类型/参数/RNG 消耗完全等价);
  3. TinyImageNet test: 与过去代码"去掉 ColorJitter 后的修正版"逐比特一致;
     并记录过去代码原版 (带 ColorJitter) 的非确定性 bug 事实;
  4. 结构断言: transform 序列类型与关键参数 (hue/saturation/degrees/mean/std);
  5. 值域断言: CIFAR100 属于 [-1,1] (0.5 归一化), TinyImageNet 属于 [0,1] (无 Normalize).

数据缺失时自动 skip.
"""

import os
import random
import sys

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import transforms

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data_loader import load_data

DATA_DIR = "/mnt/76652fe4-e481-41e2-a4c7-e4afb401c0d0/yanhongqiang/Code11/data"
TINY_ROOT = os.path.join(DATA_DIR, "tiny-imagenet-200")

_skip_if_no_data = pytest.mark.skipif(
    not os.path.isdir(os.path.join(TINY_ROOT, "train")),
    reason="Tiny ImageNet 数据未就绪: " + TINY_ROOT)


# ---------- 按 past_code/utils.py 逐字重建的参考 transform ----------

def past_cifar100_transform():
    """past_code CIFAR100 分支: ToTensor + Normalize(0.5,0.5), 无增强."""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


def past_tiny_train_transform():
    """past_code IMAGENET 分支 train: ColorJitter+Flip+Rotation+ToTensor, 无 Normalize.

    过去代码写作 resample=PIL.Image.BILINEAR (旧 API), 与本框架
    interpolation=InterpolationMode.BILINEAR 取值等价 (均为 3).
    """
    return transforms.Compose([
        transforms.ColorJitter(hue=.05, saturation=.05),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
    ])


def past_tiny_test_transform_buggy():
    """past_code IMAGENET 分支 test 原版 (含 ColorJitter, 已知 bug: 评估非确定)."""
    return transforms.Compose([
        transforms.ColorJitter(hue=.05, saturation=.05),
        transforms.ToTensor(),
    ])


def past_tiny_test_transform_fixed():
    """修正版 test: 仅 ToTensor (去除随机 ColorJitter, 确定性评估)."""
    return transforms.Compose([transforms.ToTensor()])


# ---------- 工具 ----------

def _seed_all(seed):
    torch.manual_seed(seed)
    np.random.seed(seed % (2 ** 32))
    random.seed(seed)


def _sample_rgb_images(files, n):
    """抽样 n 张 RGB 图像 (灰度图是框架有意修正项, 不参与等价性对比)."""
    out = []
    for f in files:
        img = Image.open(f)
        if img.mode == "RGB":
            out.append(img.convert("RGB"))
            if len(out) >= n:
                break
    return out


def _transform_types(compose):
    return [type(t).__name__ for t in compose.transforms]


def _assert_equal_tensors(a, b, ctx):
    assert torch.equal(a, b), ctx + ": 输出不一致 (max diff=" + \
        str(float((a - b).abs().max())) + ")"


# ---------- CIFAR100 对齐 ----------

@_skip_if_no_data
def test_cifar100_exact_match():
    """CIFAR100: 框架 transform 与 past_code 同图输出逐比特一致."""
    import torchvision
    ds = torchvision.datasets.CIFAR100(
        root=DATA_DIR, train=False, download=False,
        transform=past_cifar100_transform())
    trainset, testset = load_data("CIFAR100", DATA_DIR)

    out_new = None
    for i in [0, 1, 100, 5000, 9999]:
        img, _ = ds[i]                   # past 参考输出
        out_new, _ = testset[i]          # 框架现行输出
        _assert_equal_tensors(out_new, img, "CIFAR100 样本 " + str(i))
    # 值域: 0.5 归一化 -> [-1,1]
    assert out_new.min() >= -1.0 and out_new.max() <= 1.0


@_skip_if_no_data
def test_cifar100_train_augmentation():
    """CIFAR100: 自 df84a4c 起默认启用训练增强 (RandomCrop+Flip).

    同索引两次读取应不同 (增强随机性生效); 归一化保持 [0.5,0.5].
    注: 此前 (a2dcb6d 对齐 past_code 期间) 曾为无增强, 该状态已被
    "默认启用增强" 的设计决策取代 — 见 commit df84a4c.
    """
    trainset, _ = load_data("CIFAR100", DATA_DIR)
    a, _ = trainset[7]
    b, _ = trainset[7]
    assert not torch.equal(a, b), "CIFAR100 train 增强未生效 (两次读取相同)"
    assert a.shape == (3, 32, 32)


@_skip_if_no_data
def test_cifar100_structure():
    """结构: RandomCrop -> RandomHorizontalFlip -> ToTensor -> Normalize(0.5,0.5)."""
    trainset, testset = load_data("CIFAR100", DATA_DIR)
    types = _transform_types(trainset.transform)
    assert types == ["RandomCrop", "RandomHorizontalFlip", "ToTensor",
                     "Normalize"], "train 结构异常: " + str(types)
    norm = trainset.transform.transforms[-1]
    assert norm.mean == [0.5, 0.5, 0.5] and norm.std == [0.5, 0.5, 0.5]
    # test 侧: 仅 ToTensor + Normalize (确定性评估, 无增强)
    ttypes = _transform_types(testset.transform)
    assert ttypes == ["ToTensor", "Normalize"], "test 结构异常: " + str(ttypes)
    x1, _ = testset[7]
    x2, _ = testset[7]
    _assert_equal_tensors(x1, x2, "CIFAR100 test 确定性")


# ---------- TinyImageNet train 对齐 ----------

@_skip_if_no_data
def test_tiny_train_exact_match_same_seed():
    """TinyImageNet train: 同随机种子下, 框架与 past_code 输出逐比特一致.

    这是随机增强管线等价性的最强证明: 增强类型/参数/RNG 消耗完全一致时,
    同种子必须产生完全相同的输出.
    """
    import glob
    files = sorted(glob.glob(os.path.join(TINY_ROOT, "train", "*", "images", "*.JPEG")))
    images = _sample_rgb_images(files, 5)
    assert len(images) == 5, "未找到足够 RGB 样本"

    trainset, _ = load_data("TinyImageNet", DATA_DIR)
    past_tf = past_tiny_train_transform()
    new_tf = trainset.transform

    for i, img in enumerate(images):
        _seed_all(2024)
        ref = past_tf(img)
        _seed_all(2024)
        out = new_tf(img)
        _assert_equal_tensors(out, ref, "TinyImageNet train 样本 " + str(i) + " (同种子)")


@_skip_if_no_data
def test_tiny_train_structure():
    """结构: to_rgb -> ColorJitter(.05,.05) -> Flip -> Rotation(20,BILINEAR) -> ToTensor.

    注: torchvision 会把标量参数归一化为区间 — ColorJitter(hue=.05) 存为
    (-0.05,0.05), RandomRotation(20) 存为 [-20,20]; 过去代码传同样标量,
    归一化结果一致, 故同种子输出逐比特相同 (见 exact_match 测试).
    """
    trainset, _ = load_data("TinyImageNet", DATA_DIR)
    tfs = trainset.transform.transforms
    types = _transform_types(trainset.transform)
    # to_rgb 为框架灰度图修正项 (过去代码无, 对 RGB 图是无操作)
    assert types == ["Lambda", "ColorJitter", "RandomHorizontalFlip",
                     "RandomRotation", "ToTensor"], "结构异常: " + str(types)
    cj = tfs[1]
    assert cj.hue == (-0.05, 0.05), "ColorJitter hue 异常: " + str(cj.hue)
    assert cj.saturation == (0.95, 1.05), "ColorJitter saturation 异常: " + str(cj.saturation)
    rot = tfs[3]
    assert list(rot.degrees) == [-20.0, 20.0], "Rotation degrees 异常: " + str(rot.degrees)
    # 无 Normalize
    assert not any(t.__class__.__name__ == "Normalize" for t in tfs)


@_skip_if_no_data
def test_tiny_train_no_normalize_range():
    """无 Normalize: 多次采样值域均在 [0,1]."""
    trainset, _ = load_data("TinyImageNet", DATA_DIR)
    for i in [0, 100, 1000, 50000]:
        x, _ = trainset[i]
        assert x.min() >= 0.0 and x.max() <= 1.0, \
            "样本 " + str(i) + " 值域越界: [" + str(round(float(x.min()), 3)) + \
            ", " + str(round(float(x.max()), 3)) + "]"


# ---------- TinyImageNet test 对齐 (含 bug 修正说明) ----------

@_skip_if_no_data
def test_tiny_test_matches_fixed_past():
    """TinyImageNet test: 与过去代码"去 ColorJitter 修正版"逐比特一致."""
    import glob
    files = sorted(glob.glob(os.path.join(TINY_ROOT, "val", "images", "*.JPEG")))
    images = _sample_rgb_images(files, 5)

    _, testset = load_data("TinyImageNet", DATA_DIR)
    past_fixed = past_tiny_test_transform_fixed()
    for i, img in enumerate(images):
        ref = past_fixed(img)
        out = testset.transform(img)
        _assert_equal_tensors(out, ref, "TinyImageNet test 样本 " + str(i))


@_skip_if_no_data
def test_tiny_test_deterministic():
    """test 确定性: 同索引两次读取完全一致 (过去代码原版做不到, 见下)."""
    _, testset = load_data("TinyImageNet", DATA_DIR)
    a, _ = testset[3]
    b, _ = testset[3]
    _assert_equal_tensors(a, b, "TinyImageNet test 确定性")


@_skip_if_no_data
def test_past_test_was_nondeterministic_bug():
    """记录事实: past_code 的 test transform (带 ColorJitter) 是非确定的.

    这正是框架有意修正的 bug, 随机增强会使每次测试评估结果都不同.
    """
    import glob
    files = sorted(glob.glob(os.path.join(TINY_ROOT, "val", "images", "*.JPEG")))
    images = _sample_rgb_images(files, 1)
    img = images[0]
    buggy = past_tiny_test_transform_buggy()
    _seed_all(1)
    a = buggy(img)
    _seed_all(2)
    b = buggy(img)
    assert not torch.equal(a, b), "过去代码 test transform 非预期地确定"


@_skip_if_no_data
def test_tiny_test_no_normalize_range():
    """test 同样无 Normalize: 值域 [0,1]."""
    _, testset = load_data("TinyImageNet", DATA_DIR)
    x, _ = testset[0]
    assert x.min() >= 0.0 and x.max() <= 1.0
