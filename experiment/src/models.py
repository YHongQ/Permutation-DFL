# src/models.py
"""模型定义模块（迁移自 Energy_DFL + past_code 多数据集模型扩展）.

模型清单:
  - AlexCifarNet   : 基线网络 (CIFAR 32×32×3, num_classes 参数化, 默认 10)
  - AlexCifarNetPAN: 带位置感知神经元的位置编码版本 (CVPR 2022, FedPAN;
                     features 全部 Conv2d + classifier 隐藏 Linear 注入 PE,
                     输出层不加)
  - LeNet          : 28×28 灰度数据集 (MNIST/FashionMNIST/EMNIST/QMNIST)
  - LeNetPAN       : LeNet + PAN (conv1/conv2/fc1/fc2 注入 PE, fc3 输出层不加)
  - MLP            : 多层感知机 (28×28, 结构对齐官方 MLPPENet)
  - MLPPAN         : MLP + PAN (所有隐藏 Linear 注入 PE, 输出层不加)
  - CNN            : 32×32 通用 CNN (CIFAR/SVHN)
  - SVHNCNN        : SVHN 轻量 CNN (32×32, ~9.5 万参数, 来自 2026-12_prune)
  - ResNet8        : 轻量 ResNet (32×32 CIFAR / 64×64 TinyImageNet, 8 个权重层)
  - ResNet8PAN     : ResNet8 + PAN 残差块 (Conv→BN→PE→ReLU, shortcut 也加 PE)
  - MobileNetV2    : CIFAR 适配 MobileNetV2 (32×32×3, 倒残差块, ~350 万参数)
  - ResNet18/34/50/101/152 : torchvision ResNet (weights=None, 离线可用)
  - ResNet18/34/50/101/152PAN : 对应 ResNet + PAN 残差块 (state_dict 与基线一致)
  - VGG11/VGG11_bn : torchvision VGG (weights=None, 离线可用)

PAN 变体通过 src/pan/config.py::PAN_MODEL_MAP 自动切换 (method.name="pan"),
位置编码不进 state_dict, 通信量与对应基线完全一致; A=0 或 T=0 时前向与
基线逐元素一致 (退化自检, 见 tests/test_pan.py).

所有模型均提供 forward_with_features (返回倒数第二层特征), 以兼容
subset_constructor 的 PM 原型筛选路径.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

from src.pan import (PANConfig, apply_pe, build_pe_fc_masks, build_pe_masks,
                     load_default_pan_config)


class AlexCifarNet(nn.Module):
    """AlexNet for CIFAR-10, 1,756,426 parameters.

    num_classes 参数化 (默认 10): 默认取值下结构与历史版本完全一致
    (state_dict 键名/形状不变), 保证既有实验结果可复现; CIFAR100 等
    多类别数据集通过 num_classes=100 使用.
    """
    supported_dims = {32}

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=5, stride=1, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.LocalResponseNorm(4, alpha=0.001 / 9.0, beta=0.75, k=1),
            nn.Conv2d(64, 64, kernel_size=5, stride=1, padding=2),
            nn.ReLU(inplace=True),
            nn.LocalResponseNorm(4, alpha=0.001 / 9.0, beta=0.75, k=1),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.classifier = nn.Sequential(
            nn.Linear(4096, 384),
            nn.ReLU(inplace=True),
            nn.Linear(384, 192),
            nn.ReLU(inplace=True),
            nn.Linear(192, num_classes),
        )

    def forward(self, x):
        out = self.features(x)
        out = out.view(out.size(0), 4096)
        out = self.classifier(out)
        return out

    def forward_with_features(self, x):
        """前向推理, 同时返回倒数第二层特征.

        classifier = [Linear(4096,384), ReLU, Linear(384,192), ReLU, Linear(192,10)]
        倒数第二层特征 = 最后一个 Linear 之前的输出, 即 ReLU(Linear(384,192)) 的 192 维向量.

        Returns:
            (logits, features): logits 为最终分类输出, features 为倒数第二层特征
        """
        out = self.features(x)
        out = out.view(out.size(0), 4096)
        # 过除最后一层外的所有 classifier 层
        feat = out
        for layer in self.classifier[:-1]:
            feat = layer(feat)
        # 最后一层得到 logits
        logits = self.classifier[-1](feat)
        return logits, feat


class AlexCifarNetPAN(AlexCifarNet):
    """带位置感知神经元 (PAN) 的 AlexCifarNet, 1,756,426 parameters.

    来源: Li et al., "Federated Learning with Position-Aware Neurons", CVPR 2022.
    参考实现: FedPAN-main/FedPAN-main/networks/vgg.py::VGGPENet
              (Conv) + networks/mlp.py::MLPPENet (隐藏 Linear)

    论文定义 (Eq.2~Eq.5), f 为后继非线性:
        PAN+ (add): h = f(W·x + b + e),      e_j = A · sin(2π·T·j/J)
        PAN◦ (mul): h = f((W·x + b) ⊙ e),    e_j = 1 + A · sin(2π·T·j/J)
    AlexCifarNet 中 Conv2d 与 ReLU 是两个独立子层, 因此位置编码紧跟 Conv2d
    输出注入即等价于论文中"加到预激活值上"的语义.

    注入范围 (审计文档问题 2 修正): 论文要求 "apply PANs to ALL hidden
    layers", 官方 MLPPENet 对所有隐藏 Linear 加 PE 仅跳过输出层. 因此
    除 features 内全部 Conv2d 外, classifier 的两个隐藏 Linear
    (4096->384, 384->192) 也注入位置编码 (Linear 之后、ReLU 之前),
    末层输出 Linear (192->num_classes) 不加.

    设计要点:
        - 位置编码 self.pes / self.pes_fc 以普通 list[torch.Tensor] 保存,
          **不注册为 buffer 或 Parameter**: 因此不进 state_dict
          (DFedAvg 加权平均不受影响), get_model_size_bytes 也不计入,
          通信量与基线完全一致.
        - 位置编码固定不可学习, 由 pe_* 超参确定性生成, 各客户端天然一致,
          无需随模型传输.
        - A=0 或 T=0 时退化为普通神经元, 此时前向与 AlexCifarNet 完全一致
          (可用作自检, 见 tests/test_pan.py).
    """

    supported_dims = {32}

    def __init__(self, pan_cfg=None, num_classes: int = 10):
        super().__init__(num_classes=num_classes)
        cfg = _resolve_pan_cfg(pan_cfg)

        # 仅保存标量, 避免 whole-model pickle (信箱 torch.save) 依赖配置类
        self.pe_way = cfg.pe_way
        self.pe_t = cfg.pe_t
        self.pe_op = cfg.pe_op
        self.pe_alpha = cfg.pe_alpha
        self.pe_ratio = cfg.pe_ratio

        # 需要注入位置编码的层: 卷积层 -> 位置编码下标
        # {features 子层下标: pes 下标}
        self._pe_layer_map = {}
        pe_channel_sizes = []
        for idx, layer in enumerate(self.features):
            if isinstance(layer, nn.Conv2d):
                self._pe_layer_map[idx] = len(pe_channel_sizes)
                pe_channel_sizes.append(layer.out_channels)
        self.pe_channel_sizes = pe_channel_sizes

        # classifier 隐藏 Linear 层: {classifier 子层下标: pes_fc 下标}
        # 规则 (对齐官方 MLPPENet.pe_ids): 所有隐藏 Linear 都注入 PE,
        # 跳过最后一个 Linear (输出分类层, 论文约束).
        # AlexCifarNet classifier = [Linear(4096,384), ReLU,
        #                            Linear(384,192), ReLU, Linear(192,10)]
        # -> pe_fc_ids = [0, 2], pe_fc_sizes = [384, 192]
        self._pe_fc_layer_map = {}
        pe_fc_sizes = []
        linear_ids = [idx for idx, layer in enumerate(self.classifier)
                      if isinstance(layer, nn.Linear)]
        for idx in linear_ids[:-1]:
            self._pe_fc_layer_map[idx] = len(pe_fc_sizes)
            pe_fc_sizes.append(self.classifier[idx].out_features)
        self.pe_fc_sizes = pe_fc_sizes

        self.pes = build_pe_masks(
            sizes=pe_channel_sizes,
            pe_op=self.pe_op, pe_t=self.pe_t,
            pe_alpha=self.pe_alpha, pe_ratio=self.pe_ratio,
        )
        self.pes_fc = build_pe_fc_masks(
            sizes=pe_fc_sizes,
            pe_op=self.pe_op, pe_t=self.pe_t,
            pe_alpha=self.pe_alpha, pe_ratio=self.pe_ratio,
        )

    # ---------- 前向 ----------
    def _forward_features(self, x):
        for idx, layer in enumerate(self.features):
            x = layer(x)
            pe_idx = self._pe_layer_map.get(idx)
            if pe_idx is not None:
                x = apply_pe(x, self.pes[pe_idx], self.pe_op)
        return x

    def _forward_classifier(self, x):
        """过 classifier, 在隐藏 Linear 之后、ReLU 之前注入位置编码.

        输出层 (最后一个 Linear) 不加 PE (论文约束: PAN 只作用于隐藏层).
        """
        for idx, layer in enumerate(self.classifier):
            x = layer(x)
            pe_idx = self._pe_fc_layer_map.get(idx)
            if pe_idx is not None:
                x = apply_pe(x, self.pes_fc[pe_idx], self.pe_op)
        return x

    def forward(self, x):
        out = self._forward_features(x)
        out = out.view(out.size(0), 4096)
        out = self._forward_classifier(out)
        return out

    def forward_with_features(self, x):
        """前向推理, 同时返回倒数第二层特征 (192 维)."""
        out = self._forward_features(x)
        out = out.view(out.size(0), 4096)
        feat = out
        for idx, layer in enumerate(self.classifier[:-1]):
            feat = layer(feat)
            pe_idx = self._pe_fc_layer_map.get(idx)
            if pe_idx is not None:
                feat = apply_pe(feat, self.pes_fc[pe_idx], self.pe_op)
        logits = self.classifier[-1](feat)
        return logits, feat


def _resolve_pan_cfg(pan_cfg) -> PANConfig:
    """把传入的 pan_cfg 归一化为 PANConfig.

    Args:
        pan_cfg: None (自动加载默认 config/config_pan.yaml) / dict / PANConfig
    """
    if pan_cfg is None:
        return load_default_pan_config()
    if isinstance(pan_cfg, PANConfig):
        return pan_cfg
    return PANConfig.from_dict(pan_cfg)


# ----------------------------------------------------------------------
# 多数据集模型 (迁移自 past_code/models.py, 参数化 + forward_with_features)
# ----------------------------------------------------------------------

class LeNet(nn.Module):
    """LeNet for 28×28 灰度数据集 (MNIST/FashionMNIST/EMNIST/QMNIST), ~61K 参数.

    注意: LeNet 的全连接层按 28×28 输入设计 (16×5×5=400), 不适用于
    32×32 数据集 — init_model 会依据 supported_dims 给出友好报错.
    """
    supported_dims = {28}

    def __init__(self, num_classes=10, in_channels=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 6, 5, padding=2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        out = F.relu(self.conv1(x), inplace=True)   # 6×28×28
        out = F.max_pool2d(out, 2)                  # 6×14×14
        out = F.relu(self.conv2(out), inplace=True)  # 16×10×10
        out = F.max_pool2d(out, 2)                  # 16×5×5
        out = out.view(out.size(0), -1)
        out = F.relu(self.fc1(out), inplace=True)
        out = F.relu(self.fc2(out), inplace=True)
        out = self.fc3(out)
        return out

    def forward_with_features(self, x):
        """返回 (logits, features): features 为 fc3 的输入 (84 维)."""
        out = F.relu(self.conv1(x), inplace=True)
        out = F.max_pool2d(out, 2)
        out = F.relu(self.conv2(out), inplace=True)
        out = F.max_pool2d(out, 2)
        out = out.view(out.size(0), -1)
        out = F.relu(self.fc1(out), inplace=True)
        feat = F.relu(self.fc2(out), inplace=True)
        logits = self.fc3(feat)
        return logits, feat


class LeNetPAN(LeNet):
    """带位置感知神经元 (PAN) 的 LeNet (28×28 灰度数据集).

    注入范围 (论文 "apply PANs to ALL hidden layers" + 官方
    VGGPENet/MLPPENet 语义): conv1 (6 通道) / conv2 (16 通道) /
    fc1 (120) / fc2 (84) 均注入位置编码; fc3 为输出分类层, 不加 PE.
    注入位置: Conv2d/Linear 输出之后、ReLU 之前 (即预激活值上, 论文
    Eq.2~Eq.5); Conv 用 (1, C, 1, 1) 掩码, FC 用 (1, J) 掩码.
    位置编码以普通 tensor 属性保存, 不进 state_dict, 通信量与基线一致.
    """

    supported_dims = {28}

    def __init__(self, pan_cfg=None, num_classes=10, in_channels=1):
        super().__init__(num_classes=num_classes, in_channels=in_channels)
        cfg = _resolve_pan_cfg(pan_cfg)

        # 仅保存标量, 避免 whole-model pickle 依赖配置类
        self.pe_way = cfg.pe_way
        self.pe_t = cfg.pe_t
        self.pe_op = cfg.pe_op
        self.pe_alpha = cfg.pe_alpha
        self.pe_ratio = cfg.pe_ratio

        # 隐藏层输出维度: [conv1, conv2, fc1, fc2] (fc3 为输出层, 不加)
        self.pe_channel_sizes = [self.conv1.out_channels,
                                 self.conv2.out_channels]
        self.pe_fc_sizes = [self.fc1.out_features, self.fc2.out_features]

        self.pes = build_pe_masks(
            sizes=self.pe_channel_sizes,
            pe_op=self.pe_op, pe_t=self.pe_t,
            pe_alpha=self.pe_alpha, pe_ratio=self.pe_ratio,
        )
        self.pes_fc = build_pe_fc_masks(
            sizes=self.pe_fc_sizes,
            pe_op=self.pe_op, pe_t=self.pe_t,
            pe_alpha=self.pe_alpha, pe_ratio=self.pe_ratio,
        )

    def forward(self, x):
        out = F.relu(apply_pe(self.conv1(x), self.pes[0], self.pe_op),
                     inplace=True)                                   # 6×28×28
        out = F.max_pool2d(out, 2)                                   # 6×14×14
        out = F.relu(apply_pe(self.conv2(out), self.pes[1], self.pe_op),
                     inplace=True)                                   # 16×10×10
        out = F.max_pool2d(out, 2)                                   # 16×5×5
        out = out.view(out.size(0), -1)
        out = F.relu(apply_pe(self.fc1(out), self.pes_fc[0], self.pe_op),
                     inplace=True)
        feat = F.relu(apply_pe(self.fc2(out), self.pes_fc[1], self.pe_op),
                      inplace=True)
        logits = self.fc3(feat)
        return logits

    def forward_with_features(self, x):
        """返回 (logits, features): features 为 fc3 的输入 (84 维)."""
        out = F.relu(apply_pe(self.conv1(x), self.pes[0], self.pe_op),
                     inplace=True)
        out = F.max_pool2d(out, 2)
        out = F.relu(apply_pe(self.conv2(out), self.pes[1], self.pe_op),
                     inplace=True)
        out = F.max_pool2d(out, 2)
        out = out.view(out.size(0), -1)
        out = F.relu(apply_pe(self.fc1(out), self.pes_fc[0], self.pe_op),
                     inplace=True)
        feat = F.relu(apply_pe(self.fc2(out), self.pes_fc[1], self.pe_op),
                      inplace=True)
        logits = self.fc3(feat)
        return logits, feat


class MLP(nn.Module):
    """多层感知机 (28×28 灰度数据集: MNIST/FashionMNIST/QMNIST/EMNIST).

    结构对齐官方 FedPAN MLPPENet (networks/mlp.py):
        Linear(784, n_hidden) -> ReLU
        Linear(n_hidden, n_hidden) -> ReLU
        Linear(n_hidden, n_hidden) -> ReLU
        Linear(n_hidden, num_classes)
    前三个 Linear 为隐藏层 (PAN 注入对象), 最后一个为输出分类层.
    """

    supported_dims = {28}

    def __init__(self, num_classes: int = 10, n_hidden: int = 1024):
        super().__init__()
        self.n_hidden = n_hidden
        self.layers = nn.Sequential(
            nn.Linear(784, n_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(n_hidden, n_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(n_hidden, n_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(n_hidden, num_classes),
        )

    def forward(self, x):
        return self.layers(x.view(x.size(0), -1))

    def forward_with_features(self, x):
        """返回 (logits, features): features 为最后隐藏 ReLU 输出 (n_hidden 维)."""
        feat = x.view(x.size(0), -1)
        for layer in self.layers[:-1]:
            feat = layer(feat)
        logits = self.layers[-1](feat)
        return logits, feat


class MLPPAN(MLP):
    """带位置感知神经元 (PAN) 的 MLP (移植自官方 MLPPENet).

    注入规则与官方完全一致 (官方 pe_ids=[0,2,4]): 所有隐藏 Linear 层
    注入位置编码, 唯独跳过最后的输出 Linear; 注入位置为 Linear 之后、
    ReLU 之前, mask 形状 (1, J). 位置编码不进 state_dict.
    """

    supported_dims = {28}

    def __init__(self, pan_cfg=None, num_classes: int = 10, n_hidden: int = 1024):
        super().__init__(num_classes=num_classes, n_hidden=n_hidden)
        cfg = _resolve_pan_cfg(pan_cfg)

        self.pe_way = cfg.pe_way
        self.pe_t = cfg.pe_t
        self.pe_op = cfg.pe_op
        self.pe_alpha = cfg.pe_alpha
        self.pe_ratio = cfg.pe_ratio

        # {layers 子层下标: pes_fc 下标}; 末个 Linear 为输出层, 不加 PE
        self._pe_fc_layer_map = {}
        pe_fc_sizes = []
        linear_ids = [idx for idx, layer in enumerate(self.layers)
                      if isinstance(layer, nn.Linear)]
        for idx in linear_ids[:-1]:
            self._pe_fc_layer_map[idx] = len(pe_fc_sizes)
            pe_fc_sizes.append(self.layers[idx].out_features)
        self.pe_fc_sizes = pe_fc_sizes

        self.pes_fc = build_pe_fc_masks(
            sizes=pe_fc_sizes,
            pe_op=self.pe_op, pe_t=self.pe_t,
            pe_alpha=self.pe_alpha, pe_ratio=self.pe_ratio,
        )

    def forward(self, x):
        hs = x.view(x.size(0), -1)
        for idx, layer in enumerate(self.layers):
            hs = layer(hs)
            pe_idx = self._pe_fc_layer_map.get(idx)
            if pe_idx is not None:
                hs = apply_pe(hs, self.pes_fc[pe_idx], self.pe_op)
        return hs

    def forward_with_features(self, x):
        """返回 (logits, features): features 为最后隐藏 ReLU 输出 (n_hidden 维)."""
        feat = x.view(x.size(0), -1)
        for idx, layer in enumerate(self.layers[:-1]):
            feat = layer(feat)
            pe_idx = self._pe_fc_layer_map.get(idx)
            if pe_idx is not None:
                feat = apply_pe(feat, self.pes_fc[pe_idx], self.pe_op)
        logits = self.layers[-1](feat)
        return logits, feat


class CNN(nn.Module):
    """通用 CNN (32×32 输入, 迁移自 past_code/models.py)."""
    supported_dims = {32}

    def __init__(self, num_classes=10, in_channels=3):
        super().__init__()
        from collections import OrderedDict
        self.fp_con1 = nn.Sequential(OrderedDict([
            ('con0', nn.Conv2d(in_channels=in_channels, out_channels=32,
                               kernel_size=3, padding=1)),
            ('relu0', nn.ReLU(inplace=True)),
        ]))
        self.ternary_con2 = nn.Sequential(OrderedDict([
            ('conv1', nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False)),
            ('norm1', nn.BatchNorm2d(64)),
            ('relu1', nn.ReLU(inplace=True)),
            ('pool1', nn.MaxPool2d(kernel_size=2, stride=2)),
            ('conv2', nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False)),
            ('norm2', nn.BatchNorm2d(128)),
            ('relu2', nn.ReLU(inplace=True)),
            ('conv3', nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False)),
            ('norm3', nn.BatchNorm2d(128)),
            ('relu3', nn.ReLU(inplace=True)),
            ('pool2', nn.MaxPool2d(kernel_size=2, stride=2)),
            ('conv3', nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False)),
            ('norm3', nn.BatchNorm2d(256)),
            ('relu3', nn.ReLU(inplace=True)),
            ('conv4', nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False)),
            ('norm4', nn.BatchNorm2d(256)),
            ('relu4', nn.ReLU(inplace=True)),
            ('pool4', nn.MaxPool2d(kernel_size=2, stride=2)),
        ]))
        self.fp_fc = nn.Linear(4096, num_classes, bias=False)

    def forward(self, x):
        x = self.fp_con1(x)
        x = self.ternary_con2(x)
        x = x.view(x.size(0), -1)
        x = self.fp_fc(x)
        return F.log_softmax(x, dim=1)

    def forward_with_features(self, x):
        """返回 (logits, features): features 为 fp_fc 的输入 (4096 维)."""
        x = self.fp_con1(x)
        x = self.ternary_con2(x)
        x = x.view(x.size(0), -1)
        logits = self.fp_fc(x)
        return logits, x


class SVHNCNN(nn.Module):
    """SVHN 轻量 CNN (复制自 2026-12_prune/models.py, 不引入跨工程依赖).

    3 个 3×3 卷积 + BN + GAP + Linear, 约 9.5 万参数; 输出 raw logits
    (与 client.py 的 CrossEntropyLoss 配套), 并提供 forward_with_features.
    """

    supported_dims = {32}

    def __init__(self, num_classes: int = 10, in_channels: int = 3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),          # 32 -> 16
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),          # 16 -> 8
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(128, num_classes)

    def _forward_features(self, x):
        return torch.flatten(self.pool(self.features(x)), 1)

    def forward(self, x):
        return self.fc(self._forward_features(x))

    def forward_with_features(self, x):
        feat = self._forward_features(x)
        return self.fc(feat), feat


class _ResNet8BasicBlock(nn.Module):
    """ResNet8 基础残差块: 两个 3×3 卷积 + BN, 恒等 shortcuts (尺寸变化时用 1×1 卷积对齐).

    Args:
        in_planes: 输入通道数
        planes: 输出通道数
        stride: 第一个卷积的步长 (2 表示该块负责下采样)
    """

    def __init__(self, in_planes: int, planes: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        # 恒等 shortcuts: 输入输出尺寸一致时直接相加, 否则用 1×1 卷积对齐
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride,
                          bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        out = self.relu(out)
        return out


class ResNet8(nn.Module):
    """ResNet8 for CIFAR (32×32×3) 与 TinyImageNet (64×64×3), 类别数参数化.

    结构 (8 个权重层, FL 文献常用轻量骨干):
        conv1: 3×3, 16 通道 (保留输入分辨率, 不用 ImageNet 7×7 stem)
        stage1: BasicBlock(16->16, stride 1)   边长不变
        stage2: BasicBlock(16->32, stride 2)   边长 /2
        stage3: BasicBlock(32->64, stride 2)   边长 /2
        全局平均池化 -> fc(64 -> num_classes)
    参数量约 7.8 万 (CIFAR10) / 8.4 万 (CIFAR100), 单样本前向约 7.5e7 FLOPs
    (32×32 实测; 64×64 约 4 倍, 见 time_estimator.MODEL_FLOPS_BY_DIM),
    通信量极小 (~0.3MB), 适合作为异步 DFL 的轻量基线骨干.

    注: 含 BatchNorm, 依赖 client.py 训练循环中"尾批 <2 样本则跳过"的保护
    (BN 训练模式要求每通道 >1 个值).
    """

    supported_dims = {32, 64}

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.in_planes = 16
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1,
                               bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(16, num_blocks=1, stride=1)
        self.layer2 = self._make_layer(32, num_blocks=1, stride=2)
        self.layer3 = self._make_layer(64, num_blocks=1, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, num_classes)

    def _make_layer(self, planes: int, num_blocks: int, stride: int):
        """构建一个 stage (标准 ResNet 接口形式, ResNet8 每 stage 仅 1 个块)."""
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(_ResNet8BasicBlock(self.in_planes, planes, stride=s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.avgpool(out)
        feat = torch.flatten(out, 1)
        logits = self.fc(feat)
        return logits

    def forward_with_features(self, x):
        """返回 (logits, features): features 为全局平均池化后的 64 维向量.

        与 AlexCifarNet/ResNet 系列保持同语义, 兼容 subset_constructor 的
        PM 原型筛选路径.
        """
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.avgpool(out)
        feat = torch.flatten(out, 1)
        logits = self.fc(feat)
        return logits, feat


class _MobileNetV2Block(nn.Module):
    """MobileNetV2 倒残差块: expand(1×1) -> depthwise(3×3) -> project(1×1).

    - 中间通道 = in_planes × expansion;
    - stride 仅作用于 depthwise 卷积 (标准 MobileNetV2 行为);
    - stride=1 且 in/out通道一致时使用恒等残差 (use_res).
    """

    def __init__(self, in_planes: int, out_planes: int, expansion: int,
                 stride: int = 1):
        super().__init__()
        self.stride = stride
        self.use_res = (stride == 1 and in_planes == out_planes)
        hidden = in_planes * expansion
        layers = []
        if expansion != 1:
            layers += [nn.Conv2d(in_planes, hidden, kernel_size=1, bias=False),
                       nn.BatchNorm2d(hidden),
                       nn.ReLU6(inplace=True)]
        layers += [
            nn.Conv2d(hidden, hidden, kernel_size=3, stride=stride, padding=1,
                      groups=hidden, bias=False),   # depthwise
            nn.BatchNorm2d(hidden),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden, out_planes, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_planes),
        ]
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res:
            return x + self.conv(x)
        return self.conv(x)


class MobileNetV2(nn.Module):
    """MobileNetV2 (CIFAR 适配版, 32×32×3, 类别数参数化, 默认 10).

    CIFAR 适配 (与 kuangliu/pytorch-cifar 及大量 FL 论文的标准做法一致):
      - conv1: 3×3 stride 1 (保留输入分辨率, 不用 ImageNet 的 stride 2);
      - 第 2 个 stage 的 stride 由 2 改为 1.
    结构: conv1(32) -> 7 组倒残差块 (通道 16->320, expansion 1/6) ->
          conv2(1280) -> 全局平均池化 -> fc(1280 -> num_classes).
    参数量约 350 万 (CIFAR-100 口径), 单样本前向约 1.2e8 FLOPs (实测见
    time_estimator.MODEL_FLOPS), 是轻量级骨干的常用选择.

    注: 含 BatchNorm, 依赖 client.py 训练循环中"尾批 <2 样本则跳过"的保护
    (BN 训练模式要求每通道 >1 个值).
    """

    supported_dims = {32}

    # (expansion, out_planes, num_blocks, stride); 第 2 组 stride=1 为 CIFAR 适配
    CFG = [(1, 16, 1, 1),
           (6, 24, 2, 1),
           (6, 32, 3, 2),
           (6, 64, 4, 2),
           (6, 96, 3, 1),
           (6, 160, 3, 2),
           (6, 320, 1, 1)]

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1,
                               bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu6 = nn.ReLU6(inplace=True)
        self.layers = self._make_layers(in_planes=32)
        self.conv2 = nn.Conv2d(320, 1280, kernel_size=1, stride=1, padding=0,
                               bias=False)
        self.bn2 = nn.BatchNorm2d(1280)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(1280, num_classes)

    def _make_layers(self, in_planes: int) -> nn.Sequential:
        layers = []
        for expansion, out_planes, num_blocks, stride in self.CFG:
            strides = [stride] + [1] * (num_blocks - 1)
            for s in strides:
                layers.append(_MobileNetV2Block(in_planes, out_planes,
                                                expansion, s))
                in_planes = out_planes
        return nn.Sequential(*layers)

    def _features(self, x):
        out = self.relu6(self.bn1(self.conv1(x)))
        out = self.layers(out)
        out = self.relu6(self.bn2(self.conv2(out)))
        return out

    def forward(self, x):
        out = self._features(x)
        out = self.avgpool(out)
        feat = torch.flatten(out, 1)
        logits = self.fc(feat)
        return logits

    def forward_with_features(self, x):
        """返回 (logits, features): features 为全局平均池化后的 1280 维向量.

        与 AlexCifarNet/ResNet 系列保持同语义, 兼容 subset_constructor 的
        PM 原型筛选路径.
        """
        out = self._features(x)
        out = self.avgpool(out)
        feat = torch.flatten(out, 1)
        logits = self.fc(feat)
        return logits, feat


_RESNET_FACTORY = {
    "ResNet18": tv_models.resnet18,
    "ResNet34": tv_models.resnet34,
    "ResNet50": tv_models.resnet50,
    "ResNet101": tv_models.resnet101,
    "ResNet152": tv_models.resnet152,
}


class _ResNetWithFeatures(tv_models.ResNet):
    """torchvision ResNet + forward_with_features (全局平均池化后的特征).

    通过把工厂函数返回实例的 __class__ 切换为本类实现 (实例布局兼容),
    避免依赖 torchvision 内部构造签名, 同时保持正常 deepcopy/pickle.
    ResNet 经全局平均池化, 对输入边长不敏感 (≥7 即可), 故不设 supported_dims.
    """

    def forward_with_features(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        feat = torch.flatten(x, 1)
        logits = self.fc(feat)
        return logits, feat


# ----------------------------------------------------------------------
# PAN 残差块 (审计文档问题 3)
# ----------------------------------------------------------------------
# 注入位置严格对齐官方 FedPAN PEBasicBlock/PEBottleneck
# (FedPAN-main/FedPAN-main/networks/resnet.py):
#   - 块内: Conv -> BN -> PE -> ReLU (PE 加在 BN 输出上, 不是残差和上);
#   - 第二个 BN 的输出加 pe2 后参与残差相加, 残差相加之后才 ReLU;
#   - shortcut/downsample 分支 (stride≠1 或 in≠out 的 1×1 Conv) 的输出
#     也加 sc_pe (官方 sc_pe);
#   - stem 与输出 fc 不加 PE (官方 CifarPEResNet 对 stem 用 pe_ratio=0.0
#     即 no-op; 论文约束输出层不加).
# 实现方式: 子类化 torchvision/本仓库的残差块 + __class__ 切换 (复刻
# _ResNetWithFeatures 的既有模式), 不新增任何参数, state_dict 与基线
# 完全一致; PE 为普通 tensor 属性, 不进 state_dict, 通信量零增加.


def _pe_block_store_scalars(block: nn.Module, pe_cfg: dict):
    """把 PAN 标量超参存到残差块上 (避免 pickle 依赖配置类)."""
    block.pe_way = pe_cfg["pe_way"]
    block.pe_t = pe_cfg["pe_t"]
    block.pe_op = pe_cfg["pe_op"]
    block.pe_alpha = pe_cfg["pe_alpha"]
    block.pe_ratio = pe_cfg["pe_ratio"]


def _pe_conv_mask(num_features: int, pe_cfg: dict):
    """生成 (1, C, 1, 1) 卷积位置编码掩码 (广播到 (B, C, H, W))."""
    return build_pe_masks(
        sizes=[num_features],
        pe_op=pe_cfg["pe_op"], pe_t=pe_cfg["pe_t"],
        pe_alpha=pe_cfg["pe_alpha"], pe_ratio=pe_cfg["pe_ratio"],
    )[0]


class _PEBasicBlock(tv_models.resnet.BasicBlock):
    """PAN 版 torchvision BasicBlock (ResNet18/34), 语义见模块注释.

    用法: 对已有块实例 `block.__class__ = _PEBasicBlock` 后调用
    `block._attach_pe(pe_cfg)`, 权重与参数名保持不变.
    """

    def _attach_pe(self, pe_cfg: dict):
        _pe_block_store_scalars(self, pe_cfg)
        self.pe1 = _pe_conv_mask(self.bn1.num_features, pe_cfg)
        self.pe2 = _pe_conv_mask(self.bn2.num_features, pe_cfg)
        if self.downsample is not None:
            # downsample = Sequential(conv1x1, BN): PE 加在 BN 输出上 (官方 sc_pe)
            self.sc_pe = _pe_conv_mask(self.downsample[-1].num_features, pe_cfg)

    def forward(self, x):
        identity = x
        out = apply_pe(self.bn1(self.conv1(x)), self.pe1, self.pe_op)
        out = self.relu(out)
        out = apply_pe(self.bn2(self.conv2(out)), self.pe2, self.pe_op)
        if self.downsample is not None:
            identity = apply_pe(self.downsample(x), self.sc_pe, self.pe_op)
        out = out + identity
        out = self.relu(out)
        return out


class _PEBottleneck(tv_models.resnet.Bottleneck):
    """PAN 版 torchvision Bottleneck (ResNet50/101/152), 语义同 _PEBasicBlock."""

    def _attach_pe(self, pe_cfg: dict):
        _pe_block_store_scalars(self, pe_cfg)
        self.pe1 = _pe_conv_mask(self.bn1.num_features, pe_cfg)
        self.pe2 = _pe_conv_mask(self.bn2.num_features, pe_cfg)
        self.pe3 = _pe_conv_mask(self.bn3.num_features, pe_cfg)
        if self.downsample is not None:
            self.sc_pe = _pe_conv_mask(self.downsample[-1].num_features, pe_cfg)

    def forward(self, x):
        identity = x
        out = self.relu(apply_pe(self.bn1(self.conv1(x)), self.pe1, self.pe_op))
        out = self.relu(apply_pe(self.bn2(self.conv2(out)), self.pe2, self.pe_op))
        out = apply_pe(self.bn3(self.conv3(out)), self.pe3, self.pe_op)
        if self.downsample is not None:
            identity = apply_pe(self.downsample(x), self.sc_pe, self.pe_op)
        out = out + identity
        out = self.relu(out)
        return out


class _ResNet8PEBasicBlock(_ResNet8BasicBlock):
    """PAN 版 ResNet8 基础残差块, 语义同官方 PEBasicBlock.

    ResNet8 的 shortcut 为 nn.Sequential (恒等时为空 Sequential),
    故仅当 len(self.shortcut) > 0 时注入 sc_pe.
    """

    def _attach_pe(self, pe_cfg: dict):
        _pe_block_store_scalars(self, pe_cfg)
        self.pe1 = _pe_conv_mask(self.bn1.num_features, pe_cfg)
        self.pe2 = _pe_conv_mask(self.bn2.num_features, pe_cfg)
        if len(self.shortcut) > 0:
            self.sc_pe = _pe_conv_mask(self.shortcut[-1].num_features, pe_cfg)

    def forward(self, x):
        out = apply_pe(self.bn1(self.conv1(x)), self.pe1, self.pe_op)
        out = self.relu(out)
        out = apply_pe(self.bn2(self.conv2(out)), self.pe2, self.pe_op)
        if len(self.shortcut) > 0:
            out = out + apply_pe(self.shortcut(x), self.sc_pe, self.pe_op)
        else:
            out = out + x
        out = self.relu(out)
        return out


def _panify_resnet_blocks(model: nn.Module, pe_cfg: dict) -> nn.Module:
    """把 ResNet 系模型的所有残差块切换为 PAN 变体 (__class__ 切换, 权重不变).

    覆盖 torchvision ResNet (layer1..layer4: BasicBlock/Bottleneck) 与
    ResNet8 (layer1..layer3: _ResNet8BasicBlock). stem 与输出 fc 不加 PE.

    Args:
        model: 已构造好的基线模型 (权重/结构保持不变)
        pe_cfg: PAN 超参 dict (见 PANConfig.to_dict)

    Returns:
        同一 model 实例 (其残差块已被 PAN 化)
    """
    for layer_name in ("layer1", "layer2", "layer3", "layer4"):
        layer = getattr(model, layer_name, None)
        if layer is None:
            continue
        for block in layer:
            if isinstance(block, _ResNet8BasicBlock):
                block.__class__ = _ResNet8PEBasicBlock
            elif isinstance(block, tv_models.resnet.BasicBlock):
                block.__class__ = _PEBasicBlock
            elif isinstance(block, tv_models.resnet.Bottleneck):
                block.__class__ = _PEBottleneck
            else:
                raise TypeError(
                    f"_panify_resnet_blocks: 不支持的残差块类型 "
                    f"{type(block).__name__} ({layer_name})")
            block._attach_pe(pe_cfg)
    return model


# PAN 版 torchvision ResNet 变体名 -> 基础变体名 (后缀 "PAN" 剥离即得)
_PAN_RESNET_NAMES = ("ResNet18PAN", "ResNet34PAN", "ResNet50PAN",
                     "ResNet101PAN", "ResNet152PAN")


def generate_resnet(num_classes=10, in_channels=3, model_name="ResNet18",
                    image_dim: int = 32):
    """构造 torchvision ResNet (weights=None, 不依赖预训练权重下载).

    stem 按输入边长自适应 (与主流论文一致):
      - image_dim <= 32 (CIFAR/SVHN): CIFAR stem (He et al. 2016 标准做法)
          conv1 7×7 stride2 → 3×3 stride1, maxpool → Identity;
          特征图 32→32→16→8→4 (原 ImageNet stem 会压到 1×1, 丢信息且使
          BatchNorm 对尾批=1 样本脆弱).
      - image_dim >= 64 (TinyImageNet): 保留 torchvision 标准 ImageNet stem
          (7×7 stride2 + 3×3 stride2 maxpool), 64→32→16→8→4;
          与 Tiny ImageNet 论文中 ResNet 系列的标准用法完全一致.
    """
    if model_name not in _RESNET_FACTORY:
        raise ValueError(f"Unsupported ResNet variant: {model_name}")
    model = _RESNET_FACTORY[model_name](weights=None)
    model.__class__ = _ResNetWithFeatures
    if image_dim is not None and image_dim <= 32:
        # --- CIFAR (32×32) stem 适配: 3×3/s1 conv1 + 去掉 maxpool ---
        model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=3, stride=1,
                                padding=1, bias=False)
        model.maxpool = nn.Identity()
    elif in_channels != 3:
        # 64×64 输入但非 3 通道 (灰度等): 仅替换首 conv 的输入通道,
        # 保留 ImageNet stem 结构 (7×7/s2 + maxpool)
        model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2,
                                padding=3, bias=False)
    # 3 通道 64×64: 完全保留 torchvision 默认 ImageNet stem
    fc_features = model.fc.in_features
    model.fc = nn.Linear(fc_features, num_classes)
    return model


_VGG_FACTORY = {
    "VGG11": tv_models.vgg11,
    "VGG11_bn": tv_models.vgg11_bn,
    "VGG13": tv_models.vgg13,
    "VGG13_bn": tv_models.vgg13_bn,
    "VGG16": tv_models.vgg16,
    "VGG16_bn": tv_models.vgg16_bn,
    "VGG19": tv_models.vgg19,
    "VGG19_bn": tv_models.vgg19_bn,
}


class _VGGWithFeatures(tv_models.VGG):
    """torchvision VGG + forward_with_features (分类头输入特征).

    VGG 的 avgpool 为 AdaptiveAvgPool2d((7,7)), 对输入边长不敏感
    (≥7 即可), 故不设 supported_dims.
    """

    def forward_with_features(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        feat = torch.flatten(x, 1)
        logits = self.classifier(feat)
        return logits, feat


def generate_vgg(num_classes=10, in_channels=3, model_name="VGG11"):
    """构造 torchvision VGG (weights=None, 不依赖预训练权重下载)."""
    if model_name not in _VGG_FACTORY:
        raise ValueError(f"Unsupported VGG variant: {model_name}")
    model = _VGG_FACTORY[model_name](weights=None)
    model.__class__ = _VGGWithFeatures
    if in_channels != 3:
        first_conv = [nn.Conv2d(in_channels, 3, kernel_size=3, stride=1,
                                padding=1, dilation=1, groups=1, bias=True)]
        first_conv.extend(list(model.features))
        model.features = nn.Sequential(*first_conv)
    fc_features = model.classifier[6].in_features
    model.classifier[6] = nn.Linear(fc_features, num_classes)
    return model


def init_model(model_name: str, num_class: int, image_channel: int,
               image_dim: int = None, pan_cfg=None) -> nn.Module:
    """初始化模型（Xavier 初始化）.

    Args:
        model_name: 模型名称, 见模块 docstring 的模型清单
        num_class: 类别数
        image_channel: 输入通道数
        image_dim: 输入边长 (28/32); 提供时按 supported_dims 做友好校验,
                   None 时跳过校验 (向后兼容)
        pan_cfg: PAN 超参 (None=自动加载 config/config_pan.yaml 默认值;
                 也可传 dict 或 PANConfig, 用于实验组覆写)
    """
    if model_name == "AlexCifarNet":
        model = AlexCifarNet(num_classes=num_class)
    elif model_name == "AlexCifarNetPAN":
        model = AlexCifarNetPAN(pan_cfg=pan_cfg, num_classes=num_class)
    elif model_name == "LeNet":
        model = LeNet(num_classes=num_class, in_channels=image_channel)
    elif model_name == "LeNetPAN":
        model = LeNetPAN(pan_cfg=pan_cfg, num_classes=num_class,
                         in_channels=image_channel)
    elif model_name == "MLPPAN":
        model = MLPPAN(pan_cfg=pan_cfg, num_classes=num_class)
    elif model_name == "CNN":
        model = CNN(num_classes=num_class, in_channels=image_channel)
    elif model_name in ("SVHNCNN", "SVHN_CNN"):
        model = SVHNCNN(num_classes=num_class, in_channels=image_channel)
    elif model_name == "ResNet8":
        model = ResNet8(num_classes=num_class)
    elif model_name == "ResNet8PAN":
        # ResNet8 + PAN 残差块 (PE: Conv→BN→PE→ReLU, shortcut 也加)
        model = _panify_resnet_blocks(
            ResNet8(num_classes=num_class),
            _resolve_pan_cfg(pan_cfg).to_dict())
    elif model_name in _PAN_RESNET_NAMES:
        # torchvision ResNet18/34/50/101/152 + PAN 残差块 (权重不变)
        base_name = model_name[:-len("PAN")]
        model = generate_resnet(num_classes=num_class,
                                in_channels=image_channel,
                                model_name=base_name, image_dim=image_dim)
        model = _panify_resnet_blocks(model,
                                      _resolve_pan_cfg(pan_cfg).to_dict())
    elif model_name in ("MobileNetV2", "MobileNet"):
        model = MobileNetV2(num_classes=num_class)
    elif model_name in _RESNET_FACTORY:
        model = generate_resnet(num_classes=num_class, in_channels=image_channel,
                                model_name=model_name, image_dim=image_dim)
    elif model_name in _VGG_FACTORY:
        model = generate_vgg(num_classes=num_class, in_channels=image_channel,
                             model_name=model_name)
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    # 模型-数据集维度友好校验 (如 LeNet 配 32×32 数据集时给出明确提示)
    supported = getattr(model, "supported_dims", None)
    if image_dim is not None and supported and image_dim not in supported:
        raise ValueError(
            f"模型 {model_name} 仅支持输入边长 {sorted(supported)}, "
            f"但数据集图像边长为 {image_dim}; 请在 config 的 system.model "
            f"中更换匹配的模型 (28×28→LeNet, 32×32→AlexCifarNet/CNN/ResNet/VGG)")

    # Xavier 初始化 (历史行为, 保证既有 AlexCifarNet/LeNet/CNN/ResNet 实验可比).
    # VGG 族例外: torchvision VGG 的分类头为 3 层无 BN 的 Linear 堆叠
    # (25088->4096->4096->num_classes), 对其施加 xavier_normal_ 会使初始 logits
    # 方差过大 — 实证 VGG16_bn 初始 loss 7.15 (默认初始化仅 4.94), 即"过度自信的
    # 错误预测", 800 步内无法恢复 (test_acc 0.9%); 保留 torchvision 默认
    # kaiming_uniform 初始化则可正常训练 (同条件 test_acc 12.7%).
    if model_name not in _VGG_FACTORY:
        for m in model.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    return model
