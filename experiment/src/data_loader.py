# src/data_loader.py
"""数据加载与 Dirichlet Non-IID 划分（迁移自 Energy_DFL + past_code 多数据集扩展）.

新增功能（对齐 past_code/utils.py::load_data）:
  - load_data 统一分发器: CIFAR10 / CIFAR100 / EMNIST / FashionMNIST /
    QMNIST / SVHN / MNIST(数据就绪后可用) / TinyImageNet
  - 数据自动准备: CIFAR100 解包 tar.gz、QMNIST 从 zip 解压 gunzip、
    EMNIST letters 标签 1-26 重映射为 0-25、SVHN 跳过 MD5 校验、
    TinyImageNet 解包 zip (train split 训练, val split 作测试集)
  - dirichlet_partition 返回类别分布矩阵 ClientClassDistribution
  - visualize_distribution: 绘制热图 + 堆积柱状图
  - save_distribution_excel: 保存类别分布到 Excel

数据集-模型配套关系 (输入规格):
  - CIFAR10 (32×32×3, 10类)   -> AlexCifarNet / CNN / ResNet / VGG
  - CIFAR100 (32×32×3, 100类) -> AlexCifarNet(num_classes=100) / ResNet / VGG
  - EMNIST (28×28×1, 26类)    -> LeNet
  - FashionMNIST (28×28×1, 10类) -> LeNet
  - QMNIST (28×28×1, 10类)    -> LeNet   (train 60000 / test10k 10000)
  - SVHN (32×32×3, 10类)      -> AlexCifarNet / CNN / ResNet / VGG
  - MNIST (28×28×1, 10类)     -> LeNet (数据未就绪时不验证)
  - TinyImageNet (64×64×3, 200类) -> ResNet(标准ImageNet stem)/VGG_bn
"""

import gzip
import os
import shutil
import zipfile
import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import Subset
from typing import Tuple, Dict, List, Optional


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


# ----------------------------------------------------------------------
# 多数据集支持 (迁移自 past_code/utils.py::load_data, 修正与扩展)
# ----------------------------------------------------------------------

class _CIFAR100NoIntegrityCheck(torchvision.datasets.CIFAR100):
    """CIFAR100 子类, 跳过完整性检查 (兼容预置/合成数据)."""

    def _check_integrity(self):
        return True


class _SVHNNoIntegrityCheck(torchvision.datasets.SVHN):
    """SVHN 子类, 跳过 MD5 完整性检查 (兼容预置 mat 文件)."""

    def _check_integrity(self):
        return True


def _prepare_cifar100(data_dir: str) -> None:
    """CIFAR100 自动准备: 若 cifar-100-python/ 缺失则从 tar.gz 解包 (幂等)."""
    extracted = os.path.join(data_dir, "cifar-100-python")
    if os.path.isdir(extracted):
        return
    tar_path = os.path.join(data_dir, "cifar-100-python.tar.gz")
    if not os.path.exists(tar_path):
        raise FileNotFoundError(
            f"CIFAR100 数据未就绪: {data_dir} 下既无 cifar-100-python/ 解包目录, "
            f"也无 cifar-100-python.tar.gz; 请先放置官方数据")
    from torchvision.datasets.utils import extract_archive
    print(f"[data] 首次运行自动解包 CIFAR100: {tar_path}")
    extract_archive(tar_path, data_dir)


_QMNIST_RAW_FILES = [
    "qmnist-train-images-idx3-ubyte",
    "qmnist-train-labels-idx2-int",
    "qmnist-test-images-idx3-ubyte",
    "qmnist-test-labels-idx2-int",
]


def _prepare_qmnist(data_dir: str) -> str:
    """QMNIST 自动准备: 从 data/qmnist-main.zip 解出 4 个 IDX.gz 到
    QMNIST/raw/ 并 gunzip 为无后缀文件 (幂等). 返回 QMNIST root 目录."""
    qroot = os.path.join(data_dir, "QMNIST")
    raw_dir = os.path.join(qroot, "raw")
    if all(os.path.exists(os.path.join(raw_dir, f)) for f in _QMNIST_RAW_FILES):
        return qroot
    zip_path = os.path.join(data_dir, "qmnist-main.zip")
    if not os.path.exists(zip_path):
        raise FileNotFoundError(
            f"QMNIST 数据未就绪: {data_dir}/qmnist-main.zip 不存在; "
            f"请先放置官方 QMNIST 数据包")
    os.makedirs(raw_dir, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        for name in _QMNIST_RAW_FILES:
            gz_path = os.path.join(raw_dir, name + ".gz")
            out_path = os.path.join(raw_dir, name)
            if not os.path.exists(out_path):
                if not os.path.exists(gz_path):
                    print(f"[data] QMNIST 准备: 解出 {name}.gz")
                    with zf.open(f"qmnist-main/{name}.gz") as src, \
                            open(gz_path, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                with gzip.open(gz_path, "rb") as src, open(out_path, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    return qroot


def _load_emnist(data_dir: str, transform_train, transform_test):
    """EMNIST (letters split, 26 类).

    torchvision 的 letters split 标签为 1..26 (classes[0]='N/A'),
    直接用于 Dirichlet 划分会导致 class 0 为空、label 26 样本丢失,
    因此加载后统一 -1 重映射到 0..25.

    注: torchvision 的 raw_folder = root/EMNIST/raw (类名自动拼接),
    故 root 传数据根目录 data_dir, 对应 data/EMNIST/raw/.
    """
    trainset = torchvision.datasets.EMNIST(
        root=data_dir, split="letters", train=True, download=False,
        transform=transform_train)
    testset = torchvision.datasets.EMNIST(
        root=data_dir, split="letters", train=False, download=False,
        transform=transform_test)
    trainset.targets = trainset.targets - 1
    testset.targets = testset.targets - 1
    return trainset, testset


class QMNIST(torchvision.datasets.QMNIST):
    """QMNIST 适配: 加载后将 targets 取为第 0 列 (类别号 0-9) 的 1D 张量.

    torchvision 原生 QMNIST 的 targets 为 (N,8) 全信息矩阵 (类别在列 0),
    compat=True 时仅在 __getitem__ 内取 target[0]; 这会导致
    dirichlet_partition 的 (targets == class) 匹配到错误列.
    本类在加载后把 targets 压缩为 1D 类别标签, 并相应改写 __getitem__.
    类名保持 "QMNIST": torchvision 的 raw_folder = root/<类名>/raw,
    改名会导致数据目录解析错误.
    """

    def _check_exists(self):
        return True  # 文件已由 _prepare_qmnist 准备, download=False

    def __getitem__(self, index):
        img, target = self.data[index], int(self.targets[index])
        img = Image.fromarray(img.numpy(), mode="L")
        if self.transform is not None:
            img = self.transform(img)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return img, target


def _load_qmnist(data_dir: str, transform_train, transform_test):
    """QMNIST: train=60000 (what='train'), test=10000 (what='test10k',
    与 MNIST 测试集对应的 10k 标准子集); compat 类别号 0-9.

    注: torchvision 的 raw_folder = root/QMNIST/raw (类名自动拼接),
    故 root 传数据根目录 data_dir, 对应 data/QMNIST/raw/.
    注: QMNIST train 文件实为 60000 (MNIST 兼容训练集), 非 55000.
    """
    _prepare_qmnist(data_dir)
    trainset = QMNIST(
        root=data_dir, what="train", compat=True, train=True, download=False,
        transform=transform_train)
    testset = QMNIST(
        root=data_dir, what="test10k", compat=True, train=False, download=False,
        transform=transform_test)
    # 取第 0 列 (类别号) 作为 1D 标签, 兼容 Dirichlet 划分与统一标签检查
    trainset.targets = trainset.targets[:, 0].clone()
    testset.targets = testset.targets[:, 0].clone()
    return trainset, testset


# 各数据集的标准化参数 (标准统计量; 参考 past_code 并修正其 SVHN 单通道问题)
# 注: CIFAR100 与 TinyImageNet 不在此表 — 二者按用户决策对齐 past_code
#     (CIFAR100: Normalize(0.5,0.5) 无增强; TinyImageNet: 无 Normalize),
#     不再使用数据集统计量, 详见各自 loader 分支注释.
_NORM_STATS = {
    "MNIST": ((0.1307,), (0.3081,)),
    "FashionMNIST": ((0.2860,), (0.3530,)),
    "EMNIST": ((0.1307,), (0.3081,)),      # letters 近似采用 MNIST 统计
    "QMNIST": ((0.1307,), (0.3081,)),
    "SVHN": ((0.4377, 0.4438, 0.4728), (0.1980, 0.2010, 0.1970)),
}


def _basic_transforms(name: str):
    """past_code 式 ToTensor + Normalize (无数据增强)."""
    mean, std = _NORM_STATS[name]
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    return transform, transform


# ----------------------------------------------------------------------
# Tiny ImageNet 200 (64×64×3, 200 类)
# 目录结构 (官方 tiny-imagenet-200.zip 解压后):
#   tiny-imagenet-200/
#     train/<wnid>/images/*.JPEG        (200 类 × 500 = 100,000)
#     train/<wnid>/<wnid>_boxes.txt     (标注框, 不用)
#     val/images/*.JPEG                 (10,000, 平铺在同一目录)
#     val/val_annotations.txt           (每行: image\twnid\tx1\ty1\tx2\ty2)
#     test/images/*.JPEG                (10,000, 无公开标签, 不使用)
#     wnids.txt / words.txt
# 训练/测试划分 (与 Tiny ImageNet 论文一致): train  split 训练,
# val split 作测试集; test split 无标签不使用.
# ----------------------------------------------------------------------

class _TinyImageNetVal(torch.utils.data.Dataset):
    """Tiny ImageNet 验证集: 图像平铺在 val/images/, 标签来自 val_annotations.txt.

    每行格式: <image_name>\\t<wnid>\\t<x1>\\t<y1>\\t<x2>\\t<y2>
    标签索引由 wnids.txt 排序确定 (0..199), 与 train 的 ImageFolder 一致.
    少数灰度图 ('L' 模式) 统一转 RGB, 避免 batch collate 通道数不一致.
    """

    def __init__(self, root: str, wnid_to_idx: Dict[str, int], transform=None,
                 preload: bool = True):
        ann_path = os.path.join(root, "val", "val_annotations.txt")
        if not os.path.exists(ann_path):
            raise FileNotFoundError(f"Tiny ImageNet 标注文件不存在: {ann_path}")
        self.samples = []
        with open(ann_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) < 2:
                    continue
                img_name, wnid = parts[0], parts[1]
                if wnid not in wnid_to_idx:
                    raise ValueError(
                        f"val 标注中的 wnid {wnid} 不在 wnids.txt 中")
                self.samples.append(
                    (os.path.join(root, "val", "images", img_name),
                     wnid_to_idx[wnid]))
        # labels 列表 (与 samples 同序): 便于上层构造 targets 张量
        self.labels = [lbl for _, lbl in self.samples]
        self.transform = transform
        # 预载: 图像一次性解码驻留内存 (默认), 消除评估时的重复磁盘 IO.
        self._images = None
        if preload:
            self._images = []
            for path, _ in self.samples:
                with Image.open(path) as im:
                    self._images.append(im.convert("RGB"))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        if self._images is not None:
            img = self._images[index]
        else:
            path, _ = self.samples[index]
            img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[index]


def _prepare_tiny_imagenet(data_dir: str) -> str:
    """Tiny ImageNet 自动准备: 若解压目录缺失则从 zip 解包 (幂等).

    返回 tiny-imagenet-200 根目录.
    """
    root = os.path.join(data_dir, "tiny-imagenet-200")
    if os.path.isdir(os.path.join(root, "train")):
        return root
    zip_path = os.path.join(data_dir, "tiny-imagenet-200.zip")
    if not os.path.exists(zip_path):
        raise FileNotFoundError(
            f"Tiny ImageNet 数据未就绪: {data_dir} 下既无 tiny-imagenet-200/ "
            f"解压目录, 也无 tiny-imagenet-200.zip; 请先放置官方数据包 "
            f"(http://cs231n.stanford.edu/tiny-imagenet-200.zip)")
    print(f"[data] 首次运行自动解包 Tiny ImageNet: {zip_path}")
    import zipfile
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(data_dir)
    if not os.path.isdir(os.path.join(root, "train")):
        raise RuntimeError(f"解压后仍未找到 {root}/train, 请检查 zip 内容")
    return root


class _PreloadedDataset(torch.utils.data.Dataset):
    """一次性预载全部图像到内存 (PIL RGB), __getitem__ 直接应用 transform.

    动机 (ImageFolder 懒加载的重复开销): 每次 __getitem__ 都要 open 文件 +
    JPEG 解码, 实测约 0.13ms/张 (占数据管线 30%); 异步 DFL 中同一客户端分片
    每 epoch 被完整遍历一遍, 数百轮下来重复数百万次. 预载后该开销归零
    (增强变换仍需 0.30ms/张, 无法消除 — 那是计算而非 IO).

    内存代价: TinyImageNet 110k × 64×64×3 ≈ 1.35GB (uint8 PIL); 启动时
    一次性解码 ~9s. 系统 125GB 内存下即便多实验并行 (每实验一份) 也充裕.
    与 CIFAR (torchvision 本就全量载入内存) 行为一致.

    兼容性: 提供 samples/imgs/class_to_idx/targets/labels 等 ImageFolder
    式属性, 对上层 (dirichlet_partition / subset 构造器 / DataLoader) 透明.
    """

    def __init__(self, samples: List[tuple], transform=None,
                 class_to_idx: Optional[Dict[str, int]] = None):
        # samples: List[(path, label)] (ImageFolder.samples 格式)
        self.samples = list(samples)
        self.imgs = self.samples  # ImageFolder 别名兼容
        self.labels = [lbl for _, lbl in self.samples]
        self.targets = list(self.labels)
        self.class_to_idx = class_to_idx or {}
        # classes: 与 ImageFolder 一致 (按 class_to_idx 的值排序的类名列表)
        self.classes = sorted(self.class_to_idx,
                              key=lambda k: self.class_to_idx[k]) \
            if self.class_to_idx else []
        self.transform = transform
        # 预载: with 确保文件句柄及时关闭 (PIL 惰性加载需强制 load)
        self.images = []
        for path, _ in self.samples:
            with Image.open(path) as im:
                self.images.append(im.convert("RGB"))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        img = self.images[index]
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[index]


def load_tiny_imagenet(data_dir: str, download: bool = True,
                       preload: bool = True):
    """加载 Tiny ImageNet 200, 返回 (trainset, testset).

    - trainset: train split (100,000 张, ImageFolder 结构)
    - testset:  val split (10,000 张, 由 val_annotations.txt 提供标签)

    三个 split 的完整支持见 load_tiny_imagenet_splits (train/val/test);
    本函数遵循框架统一契约 (trainset, testset): val 作测试集 (官方 test
    split 无公开标签, 无法用于准确率评估, 故不使用 — 与 Tiny ImageNet 论文
    及 past_code 的划分口径一致).

    内存常驻 (preload=True, 默认): 启动时一次性解码全部图像驻留内存
    (~1.35GB, ~9s), 训练中按需直接应用增强变换, 消除重复磁盘 IO 与 JPEG
    解码 (每次访问原 ~0.13ms/张, 占数据管线 30%); 与 CIFAR 的全内存行为
    一致. preload=False 时回退 ImageFolder 懒加载 (省内存, 每次访问付 IO).

    预处理语义对齐 past_code (past_code/utils.py::load_data 的 IMAGENET 分支):
      - train: ColorJitter(hue=.05, saturation=.05) + RandomHorizontalFlip
               + RandomRotation(20, BILINEAR) + ToTensor, **无 Normalize**
               (与过去代码逐项一致, 保持训练分布可比);
      - test:  仅 ToTensor (去掉过去代码的 ColorJitter — 随机增强会使测试
               评估非确定、不可复现, 属于有意修正的明显 bug);
      - val 标签: val_annotations.txt 解析 (修正过去代码对平铺 val 目录使用
               ImageFolder 导致标签全为 0 的 bug);
      - 灰度图统一转 RGB (数据本身属性, 保证 batch 通道一致).

    复现性: ImageFolder 的类别扫描与 _TinyImageNetVal 的标注读取均为
    确定序 (sorted/文件序); 增强随机性由调用方种子经 torch 全局 RNG 驱动,
    同 seed 同数据序 => 完全可复现 (预载不改变数据内容与 RNG 消耗).
    """
    root = _prepare_tiny_imagenet(data_dir)

    # wnid -> 标签索引 (0..199); ImageFolder 按类名字典序分配, 二者必须一致
    wnids_path = os.path.join(root, "wnids.txt")
    with open(wnids_path, "r", encoding="utf-8") as f:
        wnids = [w.strip() for w in f if w.strip()]
    wnid_to_idx = {w: i for i, w in enumerate(sorted(wnids))}
    if len(wnid_to_idx) != 200:
        raise ValueError(f"wnids.txt 应含 200 个类别, 实际 {len(wnid_to_idx)}")

    # 少数灰度图统一转 3 通道 (须在 PIL 增强之前, 且 ColorJitter 等要求 RGB)
    to_rgb = transforms.Lambda(lambda img: img.convert("RGB"))

    # 训练增强: 与 past_code IMAGENET 分支逐项一致 (无 Normalize).
    # 注: past_code 写作 resample=PIL.Image.BILINEAR (旧 torchvision API),
    #     现版本参数名为 interpolation, 取值等价 (InterpolationMode.BILINEAR).
    transform_train = transforms.Compose([
        to_rgb,
        transforms.ColorJitter(hue=.05, saturation=.05),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
    ])
    # 测试: 仅 ToTensor — 确定性评估 (过去代码的 ColorJitter 属 bug, 已去除)
    transform_test = transforms.Compose([
        to_rgb,
        transforms.ToTensor(),
    ])

    if preload:
        folder = torchvision.datasets.ImageFolder(
            root=os.path.join(root, "train"), transform=None)
        trainset = _PreloadedDataset(folder.samples, transform=transform_train,
                                     class_to_idx=folder.class_to_idx)
    else:
        trainset = torchvision.datasets.ImageFolder(
            root=os.path.join(root, "train"), transform=transform_train)
    testset = _TinyImageNetVal(root, wnid_to_idx, transform=transform_test,
                               preload=preload)

    # 校验 ImageFolder 的类别映射与 wnids.txt 排序一致
    img_folder_idx = trainset.class_to_idx
    if img_folder_idx != wnid_to_idx:
        raise ValueError(
            "ImageFolder 类别映射与 wnids.txt 不一致, 请检查数据目录: "
            f"{img_folder_idx} vs {wnid_to_idx}")

    # targets 转 float Tensor (兼容 dirichlet_partition 的 nonzero 匹配),
    # 与其他数据集 (CIFAR/SVHN/QMNIST) 保持一致的属性约定.
    # ImageFolder 的 targets 即类别索引, 且 class_to_idx 已校验与 wnid_to_idx 一致.
    trainset.targets = torch.Tensor(trainset.targets)
    testset.targets = torch.Tensor(testset.labels)
    return trainset, testset


def load_tiny_imagenet_splits(data_dir: str, download: bool = True,
                              preload: bool = True):
    """加载 Tiny ImageNet 200 的三个 split, 返回 (trainset, valset, test_split).

    面向需要显式区分 验证/测试 的调用方 (框架内部统一使用
    load_data -> load_tiny_imagenet 的 (train, val-as-test) 契约):

      - trainset:  train split (100,000 张, 带标签, ImageFolder 结构);
      - valset:    val split (10,000 张, 带标签, val_annotations.txt);
      - test_split: dict, 官方 test split (10,000 张) 的描述信息 —
                   {"root": 路径, "num_images": 张数, "labeled": False}.
                   官方 test split 无公开标签, 不能用于准确率评估;
                   若需测试集, 请用 valset (Tiny ImageNet 论文标准口径).

    预处理与 load_tiny_imagenet 完全一致 (train 增强 / val 与 test 仅 ToTensor);
    preload 语义同 load_tiny_imagenet (默认内存常驻).
    """
    root = _prepare_tiny_imagenet(data_dir)

    wnids_path = os.path.join(root, "wnids.txt")
    with open(wnids_path, "r", encoding="utf-8") as f:
        wnids = [w.strip() for w in f if w.strip()]
    wnid_to_idx = {w: i for i, w in enumerate(sorted(wnids))}

    to_rgb = transforms.Lambda(lambda img: img.convert("RGB"))
    transform_train = transforms.Compose([
        to_rgb,
        transforms.ColorJitter(hue=.05, saturation=.05),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(20, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
    ])
    transform_test = transforms.Compose([to_rgb, transforms.ToTensor()])

    if preload:
        folder = torchvision.datasets.ImageFolder(
            root=os.path.join(root, "train"), transform=None)
        trainset = _PreloadedDataset(folder.samples, transform=transform_train,
                                     class_to_idx=folder.class_to_idx)
    else:
        trainset = torchvision.datasets.ImageFolder(
            root=os.path.join(root, "train"), transform=transform_train)
    valset = _TinyImageNetVal(root, wnid_to_idx, transform=transform_test,
                              preload=preload)
    trainset.targets = torch.Tensor(trainset.targets)
    valset.targets = torch.Tensor(valset.labels)

    test_root = os.path.join(root, "test", "images")
    if os.path.isdir(test_root):
        num_test = len([n for n in os.listdir(test_root)
                        if n.lower().endswith((".jpeg", ".jpg", ".png"))])
    else:
        num_test = 0
    test_split = {"root": test_root, "num_images": num_test, "labeled": False}
    return trainset, valset, test_split


def load_data(dataset_name: str, data_dir: str, download: bool = False,
              preload: bool = True):
    """统一数据加载入口: 按数据集名返回 (trainset, testset).

    各数据集 targets 均转为 float Tensor (兼容 dirichlet_partition).
    CIFAR10 保留既有增强 transform (与历史实验一致, 见 load_cifar10).

    Args:
        dataset_name: CIFAR10 / CIFAR100 / EMNIST / FashionMNIST /
                      QMNIST / SVHN / MNIST / TinyImageNet
        data_dir: 数据根目录 (config 的 system.data_dir)
        download: 是否允许 torchvision 下载 (默认 False, 离线环境)
        preload: TinyImageNet 是否内存常驻 (默认 true; 仅影响懒加载的
                 ImageFolder 路径, CIFAR/SVHN 本就全量载入内存)
    """
    name = dataset_name
    if name == "CIFAR10":
        return load_cifar10(data_dir, download=download)

    if name == "TinyImageNet":
        return load_tiny_imagenet(data_dir, download=download, preload=preload)

    if name == "CIFAR100":
        _prepare_cifar100(data_dir)
        # 训练增强 (CIFAR 标准配方): RandomCrop(32, padding=4) + RandomHorizontalFlip;
        # 归一化保持 past_code 对齐的 [0.5,0.5]/[0.5,0.5] (仅增加增强, 不改归一化).
        # 背景: 此前为与 past_code 可比曾移除增强 (commit a2dcb6d); 实测 E=5 配置下
        # 无增强会加剧客户端对本地 Non-IID 子集的记忆 (train loss->0 而 test 停滞),
        # 故在冲击 0.5 目标准确率的调优实验中启用增强.
        # 注意: 开启增强后与此前无增强的 CIFAR100 运行不可比 (有意行为).
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        # 测试: 仅 ToTensor + Normalize (确定性评估, 无增强)
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ])
        trainset = _CIFAR100NoIntegrityCheck(
            root=data_dir, train=True, download=False, transform=transform_train)
        testset = _CIFAR100NoIntegrityCheck(
            root=data_dir, train=False, download=False, transform=transform_test)
        trainset.targets = torch.Tensor(trainset.targets)
        testset.targets = torch.Tensor(testset.targets)
        return trainset, testset

    if name == "EMNIST":
        tf_train, tf_test = _basic_transforms(name)
        trainset, testset = _load_emnist(data_dir, tf_train, tf_test)
        trainset.targets = torch.Tensor(trainset.targets.tolist())
        testset.targets = torch.Tensor(testset.targets.tolist())
        return trainset, testset

    if name == "FashionMNIST":
        tf_train, tf_test = _basic_transforms(name)
        trainset = torchvision.datasets.FashionMNIST(
            root=data_dir, train=True, download=download, transform=tf_train)
        testset = torchvision.datasets.FashionMNIST(
            root=data_dir, train=False, download=download, transform=tf_test)
        trainset.targets = torch.Tensor(trainset.targets)
        testset.targets = torch.Tensor(testset.targets)
        return trainset, testset

    if name == "QMNIST":
        tf_train, tf_test = _basic_transforms(name)
        trainset, testset = _load_qmnist(data_dir, tf_train, tf_test)
        # QMNIST (compat=True) 的 targets 保持 torchvision 原生 (N,1) LongTensor:
        # 其 __getitem__ 依赖 target[0] 取类别号; dirichlet_partition 经
        # nonzero+squeeze 亦可正确处理 (N,1) 形态.
        return trainset, testset

    if name == "SVHN":
        tf_train, tf_test = _basic_transforms(name)
        trainset = _SVHNNoIntegrityCheck(
            root=data_dir, split="train", download=False, transform=tf_train)
        testset = _SVHNNoIntegrityCheck(
            root=data_dir, split="test", download=False, transform=tf_test)
        # SVHN 使用 labels 属性; torchvision 内部已将标签 10 重映射为 0
        trainset.targets = torch.Tensor(np.asarray(trainset.labels).reshape(-1))
        testset.targets = torch.Tensor(np.asarray(testset.labels).reshape(-1))
        return trainset, testset

    if name == "MNIST":
        tf_train, tf_test = _basic_transforms(name)
        trainset = torchvision.datasets.MNIST(
            root=data_dir, train=True, download=download, transform=tf_train)
        testset = torchvision.datasets.MNIST(
            root=data_dir, train=False, download=download, transform=tf_test)
        trainset.targets = torch.Tensor(trainset.targets)
        testset.targets = torch.Tensor(testset.targets)
        return trainset, testset

    raise ValueError(
        f"Unsupported dataset: {dataset_name} (支持: CIFAR10/CIFAR100/EMNIST/"
        f"FashionMNIST/QMNIST/SVHN/MNIST/TinyImageNet)")


def dirichlet_partition(trainset, num_clients: int, alpha: float,
                        seed: int = 414,
                        min_samples_per_client: int = 0,
                        num_classes: int = 10
                        ) -> Tuple[Dict[str, Subset], np.ndarray]:
    """Dirichlet Non-IID 划分.

    Args:
        trainset: 训练集 (需有 .targets, 标签 0..num_classes-1)
        num_clients: 客户端数量
        alpha: Dirichlet 浓度参数 (越小越 Non-IID)
        seed: 随机种子
        min_samples_per_client: 每客户端最少样本数 (不足时全局随机补足)
        num_classes: 数据集类别数 (默认 10; 由调用方按 assign_dataset 传入,
                      EMNIST=26 / CIFAR100=100 等, 决定 class_distribution 维度)

    返回:
        (client_data: {client_name: Subset}, class_distribution: np.ndarray[num_clients, num_classes])
    """
    from src.utils import Set_ClientName
    torch.manual_seed(seed)
    np.random.seed(seed)
    from scipy.stats import dirichlet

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
