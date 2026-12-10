# tests/test_pan.py
"""PAN (位置感知神经元) 功能完整性测试.

依据 PAN_Consistency_Audit.md 的问题清单与修正方案, 覆盖:
  1. 配置层: config_default.yaml 仅保留 method 段 (默认 none);
     method.name 五值解析 (none/pan/subset/dimat/tna); dimat/tna
     未实现时明确报错; 非法值报错; pan 模式模型无 PAN 变体时报错.
  2. 默认超参: pe_op="mul", pe_alpha=0.1 (论文主实验对齐, 审计问题 1).
  3. AlexCifarNetPAN: classifier 隐藏 Linear 注入 PE (审计问题 2),
     mask 形状 (1, J); 输出层不加.
  4. LeNetPAN / MLPPAN / ResNet8PAN / ResNet18PAN: 注入范围与
     退化自检 (A=0 时前向与基线逐元素一致, 审计 §5.3).
  5. PE 不进 state_dict (键集合与基线完全一致), 通信量零增加.

运行 (服务器 Py310 + torch 环境):
    cd experiment && python -m pytest tests/test_pan.py -v
"""

import os
import sys

import torch
import torch.nn as nn
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config_loader import (VALID_METHOD_NAMES, UNIMPLEMENTED_METHOD_DOCS,
                               load_config, resolve_method)
from src.models import (AlexCifarNet, AlexCifarNetPAN, LeNet, LeNetPAN, MLP,
                        MLPPAN, ResNet8, init_model)
from src.pan import PANConfig, PAN_MODEL_MAP, build_pe_fc_masks
from src.pan.pe_func import sin_pe_func

CONFIG_DIR = os.path.join(os.path.dirname(__file__), "..", "config")


def _load_yaml(name):
    with open(os.path.join(CONFIG_DIR, name), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _degenerate_cfg(**overrides):
    """退化配置: A=0 (PE 退化为常数), 用于与基线做逐元素对比."""
    cfg = {"pe_op": "mul", "pe_alpha": 0.0, "pe_t": 1.0, "pe_ratio": 1.0}
    cfg.update(overrides)
    return cfg


def _assert_degenerate_equivalent(baseline, pan_model, x):
    """A=0 时 PAN 变体前向与基线逐元素一致, 且 state_dict 键完全一致."""
    pan_model.load_state_dict(baseline.state_dict())
    baseline.eval()
    pan_model.eval()
    with torch.no_grad():
        out_base = baseline(x)
        out_pan = pan_model(x)
    assert torch.allclose(out_base, out_pan, rtol=1e-5, atol=1e-7), \
        f"退化不一致: max diff = {(out_base - out_pan).abs().max().item()}"

    keys_base = set(baseline.state_dict().keys())
    keys_pan = set(pan_model.state_dict().keys())
    assert keys_base == keys_pan, \
        f"state_dict 键不一致: 仅基线 {keys_base - keys_pan}, " \
        f"仅 PAN {keys_pan - keys_base}"


# ======================================================================
# 1. 配置层
# ======================================================================

def test_valid_method_names():
    """method.name 枚举为六值; tna/svd 均已实现 (不在 UNIMPLEMENTED_METHOD_DOCS 中)."""
    assert VALID_METHOD_NAMES == ("none", "pan", "subset", "dimat", "tna", "svd")
    assert "tna" not in UNIMPLEMENTED_METHOD_DOCS, \
        "tna 已实现 (见 src/fedpfn/), 不应再列为预留方法"


def test_tna_implemented_and_resolves():
    """tna 已实现: 正常解析并加载参数, 不再抛预留错误."""
    cfg = {"method": {"name": "tna"}, "system": {"model": "AlexCifarNet"}}
    result = resolve_method(cfg)
    assert result == "tna"
    assert cfg["tna"]["enabled"] is True
    params = cfg["tna"]["params"]
    assert params["variant"] == "fedpfn"
    assert params["rho"] == 0.4


def test_config_default_only_method_section():
    """config_default.yaml 仅保留 method 一项方法层配置, 默认 none 生效."""
    cfg = _load_yaml("config_default.yaml")
    assert "pan" not in cfg, "config_default.yaml 不应再包含 pan 旧开关段"
    assert "subset_construct" not in cfg, \
        "config_default.yaml 不应再包含 subset_construct 旧开关段"
    assert cfg["method"]["name"] == "none"
    # 其余取值以注释示例保留 (YAML 注释不进解析结果, 由文档说明保证)


def test_resolve_method_none_and_subset():
    """none / subset 正常解析并回写归一化开关."""
    for name in ("none", "subset"):
        cfg = {"method": {"name": name}, "system": {"model": "AlexCifarNet"}}
        assert resolve_method(cfg) == name
        assert cfg["method"] == {"name": name}
        assert cfg["pan"]["enabled"] is (name == "pan")
        assert cfg["subset_construct"]["enabled"] is (name == "subset")


def test_resolve_method_default_is_none():
    """method 段缺省时按 none 生效."""
    cfg = {"system": {"model": "AlexCifarNet"}}
    assert resolve_method(cfg) == "none"


def test_resolve_method_tna_implemented():
    """tna 已完整实现: 正常解析为 'tna' 并加载 config_tna.yaml 参数.

    注: dimat 已完整实现 (见 tests/test_dimat.py), tna 也已实现
    (见 tests/test_fedpfn.py 与 src/fedpfn/).
    """
    cfg = {"method": {"name": "tna"}, "system": {"model": "AlexCifarNet"}}
    result = resolve_method(cfg)
    assert result == "tna"
    assert cfg["tna"]["enabled"] is True
    params = cfg["tna"]["params"]
    assert params["variant"] == "fedpfn"
    assert params["rho"] == 0.4
    assert params["delta_t"] == 500.0


def test_resolve_method_invalid_name():
    """非法取值抛 ValueError 并列出五值."""
    cfg = {"method": {"name": "bogus"}, "system": {"model": "AlexCifarNet"}}
    try:
        resolve_method(cfg)
        raise AssertionError("非法 method.name 应抛 ValueError")
    except ValueError as e:
        for name in VALID_METHOD_NAMES:
            assert name in str(e)


def test_resolve_method_pan_requires_variant():
    """pan 模式下模型无 PAN 变体 (如 VGG11) 时明确报错, 不静默跑基线."""
    cfg = {"method": {"name": "pan"}, "system": {"model": "VGG11"}}
    try:
        resolve_method(cfg)
        raise AssertionError("无 PAN 变体的模型应抛 ValueError")
    except ValueError as e:
        assert "AlexCifarNet" in str(e)


def test_resolve_method_pan_end_to_end():
    """pan 模式端到端: 模型自动切换 + config_pan.yaml 自动导入回填."""
    default_path = os.path.join(CONFIG_DIR, "config_default.yaml")
    config = load_config(default_path)
    config["method"] = {"name": "pan"}
    # 显式指定 AlexCifarNet (config_default 的默认模型可能随实验调整)
    config["system"]["model"] = "AlexCifarNet"
    name = resolve_method(config)
    assert name == "pan"
    assert config["system"]["model"] == "AlexCifarNetPAN"
    params = config["pan"]["params"]
    assert params["pe_op"] == "mul" and params["pe_alpha"] == 0.1
    assert config["pan"]["base_model"] == "AlexCifarNet"
    # 幂等: 重复调用不改变结果
    assert resolve_method(config) == "pan"
    assert config["pan"]["base_model"] == "AlexCifarNet"


# ======================================================================
# 2. 默认超参 (审计问题 1)
# ======================================================================

def test_pan_config_defaults():
    """PANConfig 与 config_pan.yaml 默认: pe_op=mul, pe_alpha=0.1."""
    cfg = PANConfig()
    assert cfg.pe_op == "mul" and cfg.pe_alpha == 0.1
    assert cfg.pe_t == 1.0 and cfg.pe_ratio == 1.0

    from_file = PANConfig.from_yaml(os.path.join(CONFIG_DIR, "config_pan.yaml"))
    assert from_file.pe_op == "mul" and from_file.pe_alpha == 0.1

    from_dict = PANConfig.from_dict({})
    assert from_dict.pe_op == "mul" and from_dict.pe_alpha == 0.1


def test_pan_model_map_covers_backbones():
    """PAN_MODEL_MAP 覆盖 AlexCifarNet/LeNet/MLP/ResNet8/ResNet18-152."""
    expected = {
        "AlexCifarNet": "AlexCifarNetPAN",
        "LeNet": "LeNetPAN",
        "MLP": "MLPPAN",
        "ResNet8": "ResNet8PAN",
        "ResNet18": "ResNet18PAN",
        "ResNet34": "ResNet34PAN",
        "ResNet50": "ResNet50PAN",
        "ResNet101": "ResNet101PAN",
        "ResNet152": "ResNet152PAN",
    }
    assert PAN_MODEL_MAP == expected


def test_build_pe_fc_masks_shape():
    """FC 掩码形状 (1, J), 数值与 sin_pe_func 一致 (mul: 1+A·sin)."""
    masks = build_pe_fc_masks(sizes=[384, 192], pe_op="mul", pe_t=1.0,
                              pe_alpha=0.1, pe_ratio=1.0)
    assert len(masks) == 2
    assert masks[0].shape == (1, 384) and masks[1].shape == (1, 192)
    ref = sin_pe_func("mul", 1.0, 0.1, 1.0, 384)
    assert torch.equal(masks[0], ref.reshape(1, -1))


# ======================================================================
# 3. AlexCifarNetPAN: classifier 隐藏 FC 层 PE (审计问题 2)
# ======================================================================

def test_alexcifarnet_fc_pe_registration():
    """classifier 两个隐藏 Linear (384/192) 注册 PE, 输出层不加."""
    model = AlexCifarNetPAN(pan_cfg={"pe_op": "mul", "pe_alpha": 0.1})
    # classifier = [Linear(4096,384), ReLU, Linear(384,192), ReLU, Linear(192,10)]
    assert model._pe_fc_layer_map == {0: 0, 2: 1}
    assert model.pe_fc_sizes == [384, 192]
    assert model.pes_fc[0].shape == (1, 384)
    assert model.pes_fc[1].shape == (1, 192)
    # features 内两个 Conv2d 仍注入 PE
    assert model.pe_channel_sizes == [64, 64]
    assert model._pe_layer_map == {0: 0, 4: 1}


def test_alexcifarnet_pan_active_changes_output():
    """默认超参下 PAN 生效: 输出与同权重基线不同 (PE 真的注入前向)."""
    torch.manual_seed(0)
    baseline = AlexCifarNet(num_classes=10)
    pan_model = AlexCifarNetPAN(pan_cfg={"pe_op": "mul", "pe_alpha": 0.1},
                                num_classes=10)
    pan_model.load_state_dict(baseline.state_dict())
    baseline.eval()
    pan_model.eval()
    x = torch.randn(4, 3, 32, 32)
    with torch.no_grad():
        out_base = baseline(x)
        out_pan = pan_model(x)
    assert not torch.allclose(out_base, out_pan), "PAN 注入后输出应与基线不同"


def test_alexcifarnet_degenerate_equivalence():
    """A=0 退化自检 (审计 §5.3): 前向与基线一致, state_dict 键一致."""
    baseline = AlexCifarNet(num_classes=10)
    pan_model = AlexCifarNetPAN(pan_cfg=_degenerate_cfg(), num_classes=10)
    x = torch.randn(4, 3, 32, 32)
    _assert_degenerate_equivalent(baseline, pan_model, x)


def test_alexcifarnet_pan_forward_with_features():
    """forward_with_features 也注入 FC PE, 特征为 192 维."""
    model = AlexCifarNetPAN(pan_cfg={"pe_op": "mul", "pe_alpha": 0.1})
    model.eval()
    with torch.no_grad():
        logits, feat = model.forward_with_features(torch.randn(4, 3, 32, 32))
    assert logits.shape == (4, 10) and feat.shape == (4, 192)


# ======================================================================
# 4. LeNetPAN / MLPPAN / ResNet 族 PAN 变体 (审计问题 3/4)
# ======================================================================

def test_lenet_pan():
    """LeNetPAN: 隐藏层 (conv1/conv2/fc1/fc2) 注入 PE, fc3 输出层不加."""
    baseline = LeNet(num_classes=10)
    pan_model = LeNetPAN(pan_cfg={"pe_op": "mul", "pe_alpha": 0.1})
    assert pan_model.pe_channel_sizes == [6, 16]
    assert pan_model.pe_fc_sizes == [120, 84]
    x = torch.randn(4, 1, 28, 28)
    pan_model.eval()
    with torch.no_grad():
        logits, feat = pan_model.forward_with_features(x)
    assert logits.shape == (4, 10) and feat.shape == (4, 84)

    # 退化自检
    pan_deg = LeNetPAN(pan_cfg=_degenerate_cfg())
    _assert_degenerate_equivalent(baseline, pan_deg, x)


def test_mlp_pan():
    """MLPPAN: 三个隐藏 Linear 注入 PE (官方 pe_ids=[0,2,4]), 输出层不加."""
    baseline = MLP(num_classes=10, n_hidden=256)
    pan_model = MLPPAN(pan_cfg={"pe_op": "mul", "pe_alpha": 0.1},
                       num_classes=10, n_hidden=256)
    assert pan_model._pe_fc_layer_map == {0: 0, 2: 1, 4: 2}
    assert pan_model.pe_fc_sizes == [256, 256, 256]
    x = torch.randn(4, 1, 28, 28)
    pan_model.eval()
    with torch.no_grad():
        logits, feat = pan_model.forward_with_features(x)
    assert logits.shape == (4, 10) and feat.shape == (4, 256)

    pan_deg = MLPPAN(pan_cfg=_degenerate_cfg(), num_classes=10, n_hidden=256)
    _assert_degenerate_equivalent(baseline, pan_deg, x)


def test_resnet8_pan():
    """ResNet8PAN: 残差块 PAN 化 (Conv→BN→PE→ReLU), 退化自检 + 键一致."""
    baseline = ResNet8(num_classes=100)
    pan_model = init_model("ResNet8PAN", 100, 3, image_dim=32,
                           pan_cfg={"pe_op": "mul", "pe_alpha": 0.1})
    assert type(pan_model.layer1[0]).__name__ == "_ResNet8PEBasicBlock"
    # 有 downsample 的块 (layer2/layer3) 应带 sc_pe
    assert hasattr(pan_model.layer2[0], "sc_pe")
    assert not hasattr(pan_model.layer1[0], "sc_pe")  # 恒等 shortcut 无 sc_pe
    x = torch.randn(2, 3, 32, 32)
    _assert_degenerate_equivalent(
        baseline, init_model("ResNet8PAN", 100, 3, image_dim=32,
                             pan_cfg=_degenerate_cfg()), x)


def test_resnet18_pan():
    """ResNet18PAN: BasicBlock PAN 化, downsample 块带 sc_pe, 退化自检."""
    from src.models import generate_resnet

    baseline = generate_resnet(num_classes=10, in_channels=3,
                               model_name="ResNet18", image_dim=32)
    pan_model = init_model("ResNet18PAN", 10, 3, image_dim=32,
                           pan_cfg={"pe_op": "mul", "pe_alpha": 0.1})
    assert type(pan_model.layer1[0]).__name__ == "_PEBasicBlock"
    # layer1 首块 stride=1 且 in==out: 无 downsample, 也不应有 sc_pe
    assert pan_model.layer1[0].downsample is None
    assert not hasattr(pan_model.layer1[0], "sc_pe")
    # layer2 首个块 stride=2, downsample 存在且带 sc_pe
    assert pan_model.layer2[0].downsample is not None
    assert hasattr(pan_model.layer2[0], "sc_pe")
    x = torch.randn(2, 3, 32, 32)
    _assert_degenerate_equivalent(
        baseline, init_model("ResNet18PAN", 10, 3, image_dim=32,
                             pan_cfg=_degenerate_cfg()), x)


def test_resnet50_pan_bottleneck():
    """ResNet50PAN: Bottleneck PAN 化 (pe1/pe2/pe3), 退化自检."""
    from src.models import generate_resnet

    baseline = generate_resnet(num_classes=10, in_channels=3,
                               model_name="ResNet50", image_dim=32)
    pan_model = init_model("ResNet50PAN", 10, 3, image_dim=32,
                           pan_cfg={"pe_op": "mul", "pe_alpha": 0.1})
    assert type(pan_model.layer1[0]).__name__ == "_PEBottleneck"
    assert hasattr(pan_model.layer1[0], "pe3")
    x = torch.randn(2, 3, 32, 32)
    _assert_degenerate_equivalent(
        baseline, init_model("ResNet50PAN", 10, 3, image_dim=32,
                             pan_cfg=_degenerate_cfg()), x)


def test_pan_pe_not_in_state_dict():
    """PE 掩码不以 buffer/Parameter 注册: state_dict 无 pe* 键."""
    model = AlexCifarNetPAN(pan_cfg={"pe_op": "mul", "pe_alpha": 0.1})
    keys = list(model.state_dict().keys())
    assert not [k for k in keys if "pe" in k.split(".")], \
        f"state_dict 不应包含 PE 掩码: {keys}"
    # 也不在 parameters (不可学习)
    param_names = [n for n, _ in model.named_parameters()]
    assert not [n for n in param_names if "pe" in n.split(".")]


def test_init_model_pan_variants_smoke():
    """init_model 对全部 PAN 变体名可构造并前向 (CPU, 小批量)."""
    cases = [
        ("AlexCifarNetPAN", 10, 3, 32),
        ("LeNetPAN", 10, 1, 28),
        ("MLPPAN", 10, 1, 28),
        ("ResNet8PAN", 10, 3, 32),
        ("ResNet18PAN", 10, 3, 32),
        ("ResNet34PAN", 10, 3, 32),
        ("ResNet50PAN", 10, 3, 32),
        ("ResNet101PAN", 10, 3, 32),
        ("ResNet152PAN", 10, 3, 32),
    ]
    pan_cfg = {"pe_op": "mul", "pe_alpha": 0.1}
    for name, num_class, channel, dim in cases:
        model = init_model(name, num_class, channel, image_dim=dim,
                           pan_cfg=pan_cfg)
        model.eval()
        with torch.no_grad():
            out = model(torch.randn(2, channel, dim, dim))
        assert out.shape == (2, num_class), f"{name} 输出形状异常: {tuple(out.shape)}"
