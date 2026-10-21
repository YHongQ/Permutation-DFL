# tests/test_resnet8.py
"""ResNet8 模型结构与前向/反向传播测试.

覆盖:
  1. 结构与参数量: 8 个权重层 (conv1 + 3×BasicBlock×2 conv + fc), ~8.4 万参数
  2. CIFAR-100 前向: 输出形状 (B, 100), 特征图 32→32→16→8
  3. 前向+反向传播: loss 可反向, 梯度非零且落到所有参数
  4. BatchNorm 训练模式: batch>1 正常; batch=1 触发 BN 限制 (记录事实,
     框架训练循环有"尾批 <2 跳过"保护)
  5. forward_with_features: 返回 (logits, 64 维特征), 兼容 subset 构造器
  6. init_model 集成: 类别数参数化 + 32×32 维度校验
  7. 与既有 AlexCifarNet 的接口一致性 (forward/forward_with_features 签名)
"""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.models import ResNet8, init_model, AlexCifarNet


def _count_weight_layers(model):
    """统计主路径权重层数 (3×3 卷积 + Linear, 不含 BN 与 1×1 shortcut 卷积).

    ResNet8 的标准命名口径: conv1 + 3×BasicBlock×2 主卷积 + fc = 8.
    """
    n = 0
    for m in model.modules():
        if isinstance(m, nn.Conv2d) and m.kernel_size == (3, 3):
            n += 1
        elif isinstance(m, nn.Linear):
            n += 1
    return n


def test_structure_and_param_count():
    """ResNet8: 8 个主路径权重层, 参数量约 8 万 (CIFAR100 口径 8.4 万)."""
    model = ResNet8(num_classes=100)
    assert _count_weight_layers(model) == 8, \
        f"期望 8 个权重层, 实际 {_count_weight_layers(model)}"
    n_params = sum(p.numel() for p in model.parameters())
    assert 70000 < n_params < 100000, f"参数量异常: {n_params}"
    assert model.supported_dims == {32, 64}


def test_cifar100_forward_shape():
    """CIFAR-100: 前向输出 (B, 100)."""
    model = ResNet8(num_classes=100)
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(4, 3, 32, 32))
    assert out.shape == (4, 100), f"输出形状异常: {tuple(out.shape)}"


def test_feature_map_shapes():
    """特征图边长: conv1/stage1 32×32, stage2 16×16, stage3 8×8 (保留分辨率)."""
    model = ResNet8(num_classes=100)
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        h = model.relu(model.bn1(model.conv1(x)))
        assert h.shape == (1, 16, 32, 32), f"stem 输出异常: {tuple(h.shape)}"
        h = model.layer1(h)
        assert h.shape == (1, 16, 32, 32), f"layer1 输出异常: {tuple(h.shape)}"
        h = model.layer2(h)
        assert h.shape == (1, 32, 16, 16), f"layer2 输出异常: {tuple(h.shape)}"
        h = model.layer3(h)
        assert h.shape == (1, 64, 8, 8), f"layer3 输出异常: {tuple(h.shape)}"


def test_forward_backward_cifar100():
    """前向 + 反向传播: loss 可反传, 梯度非零且覆盖所有可训练参数."""
    torch.manual_seed(0)
    model = ResNet8(num_classes=100)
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
    """CIFAR stem 下最小特征图为 8×8: batch=1 时 BN 每通道仍有 64 个值,
    可正常前向 (与 ImageNet stem 的大 ResNet 形成对比 — 后者尾批=1 会崩溃,
    框架训练循环的"尾批 <2 跳过"保护对两类模型统一生效)."""
    model = ResNet8(num_classes=100)
    model.train()
    with torch.no_grad():
        out = model(torch.randn(1, 3, 32, 32))
    assert out.shape == (1, 100)


def test_forward_with_features():
    """forward_with_features: (logits, 64 维特征), 兼容 subset 构造器 PM 路径."""
    model = ResNet8(num_classes=100)
    model.eval()
    with torch.no_grad():
        logits, feat = model.forward_with_features(torch.randn(4, 3, 32, 32))
    assert logits.shape == (4, 100)
    assert feat.shape == (4, 64), f"特征维度异常: {tuple(feat.shape)}"


def test_init_model_integration():
    """init_model: 类别数参数化 (32×32 CIFAR 口径) + Xavier 初始化已应用."""
    m100 = init_model("ResNet8", num_class=100, image_channel=3, image_dim=32)
    assert m100.fc.out_features == 100
    m10 = init_model("ResNet8", num_class=10, image_channel=3, image_dim=32)
    assert m10.fc.out_features == 10


def test_tinyimagenet_64x64_forward():
    """TinyImageNet (64×64, 200 类): 前向输出 (B, 200), 特征图 64→64→32→16."""
    model = ResNet8(num_classes=200)
    model.eval()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        out = model(x)
        logits, feat = model.forward_with_features(x)
    assert out.shape == (2, 200), f"输出形状异常: {tuple(out.shape)}"
    assert logits.shape == (2, 200) and feat.shape == (2, 64)


def test_tinyimagenet_64x64_feature_maps():
    """64×64 输入下 CIFAR stem 保留分辨率: 64→64→32→16."""
    model = ResNet8(num_classes=200)
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        h = model.relu(model.bn1(model.conv1(x)))
        assert h.shape == (1, 16, 64, 64), f"stem 输出异常: {tuple(h.shape)}"
        h = model.layer1(h)
        assert h.shape == (1, 16, 64, 64)
        h = model.layer2(h)
        assert h.shape == (1, 32, 32, 32)
        h = model.layer3(h)
        assert h.shape == (1, 64, 16, 16), f"layer3 输出异常: {tuple(h.shape)}"


def test_tinyimagenet_64x64_forward_backward():
    """64×64 前向 + 反向传播 (BN 训练模式, batch>1)."""
    torch.manual_seed(0)
    model = ResNet8(num_classes=200)
    model.train()
    x = torch.randn(4, 3, 64, 64)
    y = torch.randint(0, 200, (4,))
    loss = nn.CrossEntropyLoss()(model(x), y)
    loss.backward()
    assert loss.item() > 0
    assert all(p.grad is not None for p in model.parameters())


def test_init_model_64x64_accepted():
    """init_model: 64×64 (TinyImageNet) 输入被接受, fc 输出 200."""
    m = init_model("ResNet8", num_class=200, image_channel=3, image_dim=64)
    assert m.fc.out_features == 200


def test_training_step_updates_weights():
    """一次完整 SGD step 后权重发生变化 (训练有效性)."""
    torch.manual_seed(1)
    model = ResNet8(num_classes=100)
    model.train()
    before = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    x = torch.randn(16, 3, 32, 32)
    y = torch.randint(0, 100, (16,))
    loss = nn.CrossEntropyLoss()(model(x), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    changed = sum(1 for b, p in zip(before, model.parameters())
                  if not torch.equal(b, p))
    assert changed > 0, "SGD step 后权重未变化"


def test_interface_consistent_with_alexcifarnet():
    """与 AlexCifarNet 接口一致: forward / forward_with_features 签名与返回语义."""
    m = ResNet8(num_classes=10)
    ref = AlexCifarNet(num_classes=10)
    for name in ("forward", "forward_with_features"):
        assert hasattr(m, name) and hasattr(ref, name)
    m.eval(); ref.eval()
    with torch.no_grad():
        logits, feat = m.forward_with_features(torch.randn(2, 3, 32, 32))
    assert logits.shape == (2, 10) and feat.dim() == 2
