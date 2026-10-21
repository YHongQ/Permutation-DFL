# tests/test_mobilenetv2.py
"""MobileNetV2 (CIFAR 适配版) 模型结构与前向/反向传播测试.

覆盖:
  1. 结构与参数量: 倒残差块配置 (7 组), ~235 万参数 (CIFAR-100 口径)
  2. CIFAR-100 前向: 输出形状 (B, 100), 特征图 32→16→8→4 (CIFAR 适配)
  3. 前向+反向传播: loss 可反传, 梯度非零且覆盖所有参数
  4. BatchNorm 尾批保护: batch=1 在最小特征图 4×4 下仍可前向 (64 值/通道)
  5. forward_with_features: (logits, 1280 维特征), 兼容 subset 构造器
  6. init_model 集成: 类别数参数化 + "MobileNet" 别名 + 32×32 维度校验
  7. depthwise 卷积正确性: groups == hidden channels
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models import MobileNetV2, init_model, _MobileNetV2Block


def test_structure_and_param_count():
    """结构: 7 组 stage (共 17 个倒残差块), 参数量约 235 万."""
    model = MobileNetV2(num_classes=100)
    n_blocks = sum(1 for m in model.modules() if isinstance(m, _MobileNetV2Block))
    # 1+2+3+4+3+3+1 = 17
    assert n_blocks == 17, f"期望 17 个倒残差块, 实际 {n_blocks}"
    n_params = sum(p.numel() for p in model.parameters())
    assert 2.0e6 < n_params < 2.8e6, f"参数量异常: {n_params}"
    assert model.supported_dims == {32}


def test_depthwise_conv_groups():
    """depthwise 卷积: groups 等于隐藏通道数 (分组卷积语义)."""
    block = _MobileNetV2Block(in_planes=16, out_planes=24, expansion=6, stride=2)
    dw = None
    for m in block.conv.modules():
        if isinstance(m, nn.Conv2d) and m.kernel_size == (3, 3):
            dw = m
            break
    assert dw is not None
    assert dw.groups == 16 * 6, f"depthwise groups 异常: {dw.groups}"
    assert dw.in_channels == dw.out_channels == dw.groups


def test_cifar100_forward_shape():
    """CIFAR-100: 前向输出 (B, 100)."""
    model = MobileNetV2(num_classes=100)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(4, 3, 32, 32))
    assert out.shape == (4, 100), f"输出形状异常: {tuple(out.shape)}"


def test_feature_map_shapes_cifar_adapted():
    """CIFAR 适配: conv1 stride 1 (32×32 保持), 最终特征 4×4."""
    model = MobileNetV2(num_classes=100)
    model.eval()
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        h = model.relu6(model.bn1(model.conv1(x)))
        assert h.shape == (1, 32, 32, 32), f"stem 输出异常: {tuple(h.shape)}"
        h = model.layers(h)
        assert h.shape == (1, 320, 4, 4), f"stage 输出异常: {tuple(h.shape)} (CIFAR 适配应为 4×4)"
        h = model.relu6(model.bn2(model.conv2(h)))
        assert h.shape == (1, 1280, 4, 4), f"投影层输出异常: {tuple(h.shape)}"


def test_forward_backward_cifar100():
    """前向 + 反向传播: loss 可反传, 梯度非零且覆盖所有可训练参数."""
    torch.manual_seed(0)
    model = MobileNetV2(num_classes=100)
    model.train()
    x = torch.randn(8, 3, 32, 32)
    y = torch.randint(0, 100, (8,))
    loss = nn.CrossEntropyLoss()(model(x), y)
    assert loss.item() > 0
    loss.backward()
    params_with_grad = 0
    for p in model.parameters():
        if p.grad is not None and p.grad.abs().sum().item() > 0:
            params_with_grad += 1
    total_params = sum(1 for _ in model.parameters())
    assert params_with_grad == total_params, \
        f"仅 {params_with_grad}/{total_params} 个参数获得非零梯度"


def test_batchnorm_robust_to_batch1():
    """最小特征图 4×4: batch=1 时 BN 每通道仍有 16 个值, 可正常前向."""
    model = MobileNetV2(num_classes=100)
    model.train()
    with torch.no_grad():
        out = model(torch.randn(1, 3, 32, 32))
    assert out.shape == (1, 100)


def test_forward_with_features():
    """forward_with_features: (logits, 1280 维特征), 兼容 subset 构造器."""
    model = MobileNetV2(num_classes=100)
    model.eval()
    with torch.no_grad():
        logits, feat = model.forward_with_features(torch.randn(4, 3, 32, 32))
    assert logits.shape == (4, 100)
    assert feat.shape == (4, 1280), f"特征维度异常: {tuple(feat.shape)}"


def test_init_model_integration():
    """init_model: 类别数参数化 + MobileNet 别名 + 32×32 维度校验."""
    m100 = init_model("MobileNetV2", num_class=100, image_channel=3, image_dim=32)
    assert m100.fc.out_features == 100
    m10 = init_model("MobileNet", num_class=10, image_channel=3, image_dim=32)
    assert m10.fc.out_features == 10
    # 64×64 输入应被拒绝 (supported_dims={32})
    try:
        init_model("MobileNetV2", num_class=200, image_channel=3, image_dim=64)
        raise AssertionError("64×64 未被拒绝")
    except ValueError:
        pass


def test_training_step_updates_weights():
    """一次完整 SGD step 后权重发生变化 (训练有效性)."""
    torch.manual_seed(1)
    model = MobileNetV2(num_classes=100)
    model.train()
    before = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    x = torch.randn(8, 3, 32, 32)
    y = torch.randint(0, 100, (8,))
    loss = nn.CrossEntropyLoss()(model(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    changed = sum(1 for b, p in zip(before, model.parameters())
                  if not torch.equal(b, p))
    assert changed > 0, "SGD step 后权重未变化"
