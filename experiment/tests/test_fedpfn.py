# tests/test_fedpfn.py
"""TNA-PFN (FedPFN) 训练时神经元对齐 + 固定神经元锚点 功能测试.

依据 TNA-PFN_DFL_Implementation.md, 覆盖:
  1. 配置层: FedPFNConfig 默认值/校验/序列化;
     resolve_method 的 tna 分支 (参数回填/旧开关互斥/幂等)
  2. 掩码确定性: 同 (seed, version, layer_name) → 逐比特相同;
     版本演化时掩码变化; rho 比例精确性
  3. 退化一致性: rho=0 退化为全 1 掩码 (与 method.name="none" 一致)
  4. 调度器: version = floor(t_sim / delta_t); 版本缓存; 反转掩码
  5. 注入点: apply_gradient_mask 梯度正确置零; mask=None 为 no-op
  6. 客户端集成: set_fedpfn_config 装配; 训练循环注入端到端

运行 (Py310 + torch + numpy 环境):
    cd experiment && python -m pytest tests/test_fedpfn.py -v
"""

import os
import sys
import tempfile
import hashlib

import torch
import torch.nn as nn
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config_loader import resolve_method, VALID_METHOD_NAMES, UNIMPLEMENTED_METHOD_DOCS
from src.fedpfn import (
    FedPFNConfig, MaskScheduler,
    apply_gradient_mask, generate_mask, generate_mask_magnitude,
    select_maskable_params, load_default_fedpfn_config,
)
from src.models import AlexCifarNet, LeNet, ResNet8, init_model

CONFIG_DIR = os.path.join(os.path.dirname(__file__), "..", "config")


# ======================================================================
# 1. 配置层测试
# ======================================================================

def test_fedpfn_config_defaults():
    """默认值对齐 config_tna.yaml."""
    cfg = FedPFNConfig()
    assert cfg.variant == "fedpfn"
    assert cfg.rho == 0.4
    assert cfg.delta_t == 500.0
    assert cfg.anchor == "random"
    assert cfg.mask_bias is False
    assert tuple(cfg.exclude_patterns) == ("bn", "norm")
    assert cfg.mask_seed_offset == 1000003
    assert cfg.log.verbose is True


def test_fedpfn_config_from_yaml():
    """从 config_tna.yaml 加载默认值."""
    cfg = load_default_fedpfn_config(refresh=True)
    assert cfg.variant == "fedpfn"
    assert cfg.rho == 0.4
    assert cfg.delta_t == 500.0
    assert cfg.anchor == "random"


def test_fedpfn_config_validation():
    """非法参数明确报错."""
    bad_cases = [
        {"variant": "invalid"},
        {"anchor": "invalid"},
        {"rho": -0.1},
        {"rho": 1.0},
        {"delta_t": 0},
        {"delta_t": -1},
    ]
    for data in bad_cases:
        try:
            FedPFNConfig.from_dict(data)
            raise AssertionError(f"{data} 应抛 ValueError")
        except ValueError:
            pass


def test_fedpfn_config_serialization():
    """to_dict / from_dict 往返一致."""
    cfg = FedPFNConfig(rho=0.3, delta_t=200.0)
    cfg_dict = cfg.to_dict()
    restored = FedPFNConfig.from_dict(cfg_dict)
    assert restored.rho == 0.3
    assert restored.delta_t == 200.0
    assert restored.variant == "fedpfn"


def test_fedpfn_config_is_disabled():
    """rho=0 时 is_disabled 返回 True."""
    cfg = FedPFNConfig(rho=0.0)
    assert cfg.is_disabled() is True
    cfg2 = FedPFNConfig(rho=0.1)
    assert cfg2.is_disabled() is False


# ======================================================================
# 2. 方法层解析测试
# ======================================================================

def test_tna_in_valid_method_names():
    """tna 是合法方法名."""
    assert "tna" in VALID_METHOD_NAMES


def test_tna_not_in_unimplemented():
    """tna 已实现, 不在 UNIMPLEMENTED_METHOD_DOCS 中."""
    assert "tna" not in UNIMPLEMENTED_METHOD_DOCS


def test_resolve_method_tna_branch():
    """resolve_method tna 分支: 参数回填 + 幂等 + 与其他方法互斥置位."""
    cfg = {"method": {"name": "tna"}, "system": {"model": "AlexCifarNet"}}
    assert resolve_method(cfg) == "tna"
    assert cfg["tna"]["enabled"] is True
    assert cfg["pan"]["enabled"] is False
    assert cfg["subset_construct"]["enabled"] is False
    assert cfg["dimat"]["enabled"] is False
    params = cfg["tna"]["params"]
    assert params["variant"] == "fedpfn"
    assert params["rho"] == 0.4
    # 幂等
    assert resolve_method(cfg) == "tna"
    assert cfg["tna"]["params"] == params


def test_resolve_method_tna_override():
    """实验组在 tna 段覆写单参数."""
    cfg = {"method": {"name": "tna"}, "system": {"model": "AlexCifarNet"},
           "tna": {"rho": 0.3, "delta_t": 200.0, "enabled": True}}
    assert resolve_method(cfg) == "tna"
    p = cfg["tna"]["params"]
    assert p["rho"] == 0.3
    assert p["delta_t"] == 200.0
    # 未覆写字段保持默认
    assert p["variant"] == "fedpfn"
    assert p["anchor"] == "random"
    assert "rho" in cfg["tna"]["overrides"]


def test_resolve_method_tna_no_auto_switch_model():
    """TNA 不改模型结构: 模型名不变."""
    cfg = {"method": {"name": "tna"}, "system": {"model": "AlexCifarNet"}}
    resolve_method(cfg)
    assert cfg["system"]["model"] == "AlexCifarNet"


# ======================================================================
# 3. 掩码确定性测试
# ======================================================================

def test_mask_determinism():
    """同 (seed, version, layer_name) → 逐比特相同."""
    param_shapes = {"layer1.weight": (64, 3, 3, 3), "layer2.weight": (128, 64, 3, 3)}
    mask1 = generate_mask(seed=42, version=0, rho=0.4, param_shapes=param_shapes)
    mask2 = generate_mask(seed=42, version=0, rho=0.4, param_shapes=param_shapes)
    for name in param_shapes:
        assert torch.equal(mask1[name], mask2[name]), f"{name} 掩码应逐比特相同"


def test_mask_different_seeds_differ():
    """不同 seed → 掩码不同."""
    shapes = {"w": (100,)}
    m1 = generate_seed(seed=1, version=0, rho=0.5, param_shapes=shapes)
    m2 = generate_seed(seed=2, version=0, rho=0.5, param_shapes=shapes)
    assert not torch.equal(m1["w"], m2["w"])


def test_mask_different_versions_differ():
    """不同 version → 掩码不同."""
    shapes = {"w": (1000,)}
    m1 = generate_mask(seed=42, version=0, rho=0.5, param_shapes=shapes)
    m2 = generate_mask(seed=42, version=1, rho=0.5, param_shapes=shapes)
    assert not torch.equal(m1["w"], m2["w"])


def test_mask_different_layers_differ():
    """不同 layer_name → 掩码不相关."""
    shapes = {"layer_a.weight": (500,), "layer_b.weight": (500,)}
    masks = generate_mask(seed=42, version=0, rho=0.5, param_shapes=shapes)
    assert not torch.equal(masks["layer_a.weight"], masks["layer_b.weight"])


def test_mask_rho_accuracy():
    """冻结比例 rho 的精确性."""
    shapes = {"w": (10000,)}
    for rho in [0.0, 0.2, 0.4, 0.6, 0.8]:
        masks = generate_mask(seed=42, version=0, rho=rho, param_shapes=shapes)
        actual = 1.0 - masks["w"].mean().item()
        assert abs(actual - rho) < 0.01, f"rho={rho}, actual={actual}"


def test_mask_values_binary():
    """掩码值仅为 0 或 1."""
    shapes = {"w": (100,)}
    masks = generate_mask(seed=42, version=0, rho=0.5, param_shapes=shapes)
    unique = masks["w"].unique()
    assert len(unique) <= 2
    assert all(v in [0.0, 1.0] for v in unique)


# ======================================================================
# 4. 退化一致性测试 (rho=0)
# ======================================================================

def test_rho_0_mask_all_ones():
    """rho=0 退化为全 1 掩码."""
    shapes = {"w": (100,)}
    masks = generate_mask(seed=42, version=0, rho=0.0, param_shapes=shapes)
    assert torch.all(masks["w"] == 1.0)


def test_rho_0_apply_gradient_mask_no_op():
    """rho=0 时梯度不被修改."""
    model = nn.Linear(10, 5)
    x = torch.randn(4, 10)
    y = model(x)
    loss = y.sum()
    loss.backward()
    grad_before = model.weight.grad.clone()
    masks = generate_mask(seed=42, version=0, rho=0.0,
                         param_shapes={"weight": model.weight.shape})
    apply_gradient_mask(model, masks)
    assert torch.equal(model.weight.grad, grad_before)


# ======================================================================
# 5. 调度器测试
# ======================================================================

def test_version_at():
    """version = floor(t_sim / delta_t)."""
    shapes = {"w": (10,)}
    scheduler = MaskScheduler(seed=42, rho=0.4, delta_t=100.0, param_shapes=shapes)
    assert scheduler.version_at(0.0) == 0
    assert scheduler.version_at(50.0) == 0
    assert scheduler.version_at(99.9) == 0
    assert scheduler.version_at(100.0) == 1
    assert scheduler.version_at(150.0) == 1
    assert scheduler.version_at(200.0) == 2


def test_mask_caching():
    """同版本不重复生成掩码."""
    shapes = {"w": (100,)}
    scheduler = MaskScheduler(seed=42, rho=0.4, delta_t=100.0, param_shapes=shapes)
    m1 = scheduler.mask_at(50.0)
    m2 = scheduler.mask_at(80.0)  # 同 version=0
    assert m1 is m2  # 同一对象 (缓存命中)


def test_mask_version_change():
    """版本切换时掩码更新."""
    shapes = {"w": (100,)}
    scheduler = MaskScheduler(seed=42, rho=0.4, delta_t=100.0, param_shapes=shapes)
    m1 = scheduler.mask_at(50.0)   # version=0
    m2 = scheduler.mask_at(150.0)  # version=1
    assert m1 is not m2


def test_reverse_mask():
    """FedPNU 反转掩码."""
    shapes = {"w": (100,)}
    scheduler = MaskScheduler(seed=42, rho=0.4, delta_t=100.0, param_shapes=shapes)
    m1 = scheduler.mask_at(50.0)
    reversed_m = scheduler.reverse_mask(m1)
    # 反转后 0→1, 1→0
    assert torch.allclose(m1["w"] + reversed_m["w"], torch.ones_like(m1["w"]))


# ======================================================================
# 6. 注入点测试
# ======================================================================

def test_apply_gradient_mask():
    """梯度被正确置零."""
    model = nn.Linear(10, 5)
    x = torch.randn(4, 10)
    y = model(x)
    loss = y.sum()
    loss.backward()
    # 生成掩码, 将一半的梯度置零
    shapes = {"weight": model.weight.shape, "bias": model.bias.shape}
    masks = generate_mask(seed=42, version=0, rho=0.5, param_shapes=shapes)
    apply_gradient_mask(model, masks)
    # 被掩码为 0 的位置梯度应为 0
    for name, param in model.named_parameters():
        if name in masks and param.grad is not None:
            zero_positions = masks[name] == 0
            assert torch.all(param.grad[zero_positions] == 0)


def test_apply_gradient_mask_none():
    """mask_dict=None 为 no-op."""
    model = nn.Linear(10, 5)
    x = torch.randn(4, 10)
    y = model(x)
    loss = y.sum()
    loss.backward()
    grad_before = model.weight.grad.clone()
    apply_gradient_mask(model, None)
    assert torch.equal(model.weight.grad, grad_before)


def test_apply_gradient_mask_no_grad():
    """无梯度的参数不处理."""
    model = nn.Linear(10, 5)
    shapes = {"weight": model.weight.shape}
    masks = generate_mask(seed=42, version=0, rho=0.5, param_shapes=shapes)
    # 未调用 backward, grad=None
    apply_gradient_mask(model, masks)  # 不崩溃


# ======================================================================
# 7. 参数选择测试
# ======================================================================

def test_select_maskable_params():
    """按作用范围筛选参数."""
    model = AlexCifarNet(num_classes=10)
    shapes = select_maskable_params(model, mask_bias=False, exclude_patterns=("bn", "norm"))
    for name in shapes:
        assert not name.endswith(".bias")
        assert "bn" not in name.lower()
        assert "norm" not in name.lower()


def test_select_maskable_params_include_bias():
    """包含 bias."""
    model = nn.Linear(10, 5)
    shapes = select_maskable_params(model, mask_bias=True, exclude_patterns=())
    assert "weight" in shapes
    assert "bias" in shapes


def test_select_maskable_params_exclude_patterns():
    """排除含指定模式的参数."""
    model = ResNet8(num_classes=10)
    shapes = select_maskable_params(model, mask_bias=False, exclude_patterns=("bn", "norm"))
    for name in shapes:
        assert "bn" not in name.lower()


# ======================================================================
# 8. 客户端集成测试
# ======================================================================

def _make_client_with_tna(tmpdir, tna_cfg, model="AlexCifarNet", dataset="CIFAR10"):
    """创建启用 TNA 的客户端."""
    from src.client import AsyncDFLClient
    config = {
        "system": {"num_round": 50, "dataset": dataset, "model": model},
        "client": {"batch_size": 32, "num_local_epoch": 2, "lr": 0.01,
                   "momentum": 0.9, "aggregation_weight": "total",
                   "weight_decay": 0.0},
        "algorithm": "dfedavg",
        "method": {"name": "tna"},
        "tna": {"enabled": True, "params": tna_cfg},
    }
    return AsyncDFLClient(
        client_id=0, model_name=model, dataset_name=dataset,
        batch_size=32, num_local_epoch=2, lr=0.01, momentum=0.9,
        device=torch.device("cpu"), config=config, result_dir=tmpdir,
        init_seed=1114)


def _close_client_logger(client):
    """关闭客户端日志文件句柄，避免 Windows  tempfile 清理时 PermissionError."""
    for handler in client.logger.handlers[:]:
        try:
            handler.close()
        except Exception:
            pass
        client.logger.removeHandler(handler)


def test_client_set_fedpfn_config():
    """set_fedpfn_config 装配正确."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = FedPFNConfig(rho=0.4)
        client = _make_client_with_tna(tmpdir, cfg.to_dict())
        try:
            assert client._fedpfn_enabled is True
            assert client._mask_scheduler is not None
            # 验证调度器参数
            assert client._mask_scheduler.rho == 0.4
        finally:
            _close_client_logger(client)


def test_client_tna_mask_schedule():
    """客户端掩码版本随虚拟时间更新."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = FedPFNConfig(rho=0.4, delta_t=100.0)
        client = _make_client_with_tna(tmpdir, cfg.to_dict())
        try:
            # version 0
            client._current_sim_time = 50.0
            mask0 = client._mask_scheduler.mask_at(50.0)
            assert client._mask_scheduler.version_at(50.0) == 0
            # version 1
            client._current_sim_time = 150.0
            mask1 = client._mask_scheduler.mask_at(150.0)
            assert client._mask_scheduler.version_at(150.0) == 1
            # 不同版本掩码不同
            for name in mask0:
                if mask0[name].numel() > 10:  # 小张量可能随机相同
                    assert not torch.equal(mask0[name], mask1[name])
                    break
        finally:
            _close_client_logger(client)


def test_client_fedpnu_variant():
    """FedPNU 变体: 后半 epoch 使用反转掩码."""
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg = FedPFNConfig(rho=0.4, variant="fedpnu")
        client = _make_client_with_tna(tmpdir, cfg.to_dict())
        try:
            client._current_sim_time = 50.0
            client._fedpfn_base_mask = client._mask_scheduler.mask_at(50.0)
            # 前半 epoch
            mask_first = client._fedpfn_active_mask(ep=0, local_epochs=4)
            # 后半 epoch
            mask_second = client._fedpfn_active_mask(ep=3, local_epochs=4)
            # 后半应为反转
            for name in mask_first:
                assert torch.allclose(mask_first[name] + mask_second[name], torch.ones_like(mask_first[name]))
                break
        finally:
            _close_client_logger(client)


# ======================================================================
# 9. 跨进程确定性测试 (模拟)
# ======================================================================

def test_cross_process_determinism():
    """模拟两个独立进程生成相同掩码."""
    shapes = {"conv1.weight": (64, 3, 3, 3), "fc.weight": (10, 384)}
    # 进程 A
    mask_a = generate_mask(seed=12345, version=7, rho=0.4, param_shapes=shapes)
    # 进程 B (独立调用)
    mask_b = generate_mask(seed=12345, version=7, rho=0.4, param_shapes=shapes)
    for name in shapes:
        assert torch.equal(mask_a[name], mask_b[name])


# ======================================================================
# 10. 端到端烟雾测试
# ======================================================================

def test_smoke_gradient_mask_training():
    """完整训练循环中掩码正确应用."""
    model = nn.Linear(20, 5)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    shapes = {"weight": model.weight.shape, "bias": model.bias.shape}
    masks = generate_mask(seed=42, version=0, rho=0.4, param_shapes=shapes)
    # 模拟一步训练
    x = torch.randn(8, 20)
    y = torch.randint(0, 5, (8,))
    optimizer.zero_grad()
    out = model(x)
    loss = nn.CrossEntropyLoss()(out, y)
    loss.backward()
    # 应用掩码
    apply_gradient_mask(model, masks)
    # 验证冻结位置梯度为0
    zero_pos = masks["weight"] == 0
    assert torch.all(model.weight.grad[zero_pos] == 0)
    optimizer.step()
    # 训练后模型权重应有更新 (非冻结位置)
    assert model.weight.grad is not None


# 辅助函数
def generate_seed(seed, version, rho, param_shapes):
    """兼容性辅助: 直接调用 generate_mask."""
    return generate_mask(seed, version, rho, param_shapes)
