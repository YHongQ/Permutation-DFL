# src/models.py
"""模型定义模块（迁移自 Energy_DFL）.

模型清单:
  - AlexCifarNet   : 基线网络
  - AlexCifarNetPAN: 带位置感知神经元的位置编码版本 (CVPR 2022, FedPAN)
"""

import torch
import torch.nn as nn

from src.pan import PANConfig, apply_pe, build_pe_masks, load_default_pan_config


class AlexCifarNet(nn.Module):
    """AlexNet for CIFAR-10, 1,756,426 parameters."""
    supported_dims = {32}

    def __init__(self):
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
            nn.Linear(192, 10),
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

    论文定义 (Eq.2~Eq.5), f 为后继非线性:
        PAN+ (add): h = f(W·x + b + e),      e_j = A · sin(2π·T·j/J)
        PAN◦ (mul): h = f((W·x + b) ⊙ e),    e_j = 1 + A · sin(2π·T·j/J)
    AlexCifarNet 中 Conv2d 与 ReLU 是两个独立子层, 因此位置编码紧跟 Conv2d
    输出注入即等价于论文中"加到预激活值上"的语义.

    设计要点:
        - 位置编码 self.pes 以普通 list[torch.Tensor] 保存, **不注册为 buffer
          或 Parameter**: 因此不进 state_dict (DFedAvg 加权平均不受影响),
          get_model_size_bytes 也不计入, 通信量与基线完全一致.
        - 位置编码固定不可学习, 由 pe_* 超参确定性生成, 各客户端天然一致,
          无需随模型传输.
        - A=0 或 T=0 时退化为普通神经元, 此时前向与 AlexCifarNet 完全一致
          (可用作自检).
    """

    supported_dims = {32}

    def __init__(self, pan_cfg=None):
        super().__init__()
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

        self.pes = build_pe_masks(
            sizes=pe_channel_sizes,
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

    def forward(self, x):
        out = self._forward_features(x)
        out = out.view(out.size(0), 4096)
        out = self.classifier(out)
        return out

    def forward_with_features(self, x):
        """前向推理, 同时返回倒数第二层特征 (192 维)."""
        out = self._forward_features(x)
        out = out.view(out.size(0), 4096)
        feat = out
        for layer in self.classifier[:-1]:
            feat = layer(feat)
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


def init_model(model_name: str, num_class: int, image_channel: int,
               pan_cfg=None) -> nn.Module:
    """初始化模型（Xavier 初始化）.

    Args:
        model_name: 模型名称, "AlexCifarNet" 或 "AlexCifarNetPAN"
        num_class: 类别数
        image_channel: 输入通道数
        pan_cfg: PAN 超参 (None=自动加载 config/config_pan.yaml 默认值;
                 也可传 dict 或 PANConfig, 用于实验组覆写)
    """
    if model_name == "AlexCifarNet":
        model = AlexCifarNet()
    elif model_name == "AlexCifarNetPAN":
        model = AlexCifarNetPAN(pan_cfg=pan_cfg)
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    return model
