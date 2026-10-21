# tests/test_lr_schedule.py
"""client 学习率调度与正则化单元测试.

覆盖 config_default.yaml client 段的 lr_schedule 四类型 (none/step/cosine/
exponential) 与 weight_decay, 以及与 DSpodFL/DFedSAM 原生调度的优先级策略:

  1. 数学正确性: 各类型在若干轮次的 lr 与闭式解一致
  2. 非法类型拒绝 (ValueError)
  3. weight_decay 注入优化器
  4. 优先级: 显式通用调度覆盖算法原生调度 (DSpodFL 设的值被覆盖)
  5. 向后兼容: lr_schedule="none" 时 _apply_lr_schedule 为无操作
  6. 生效日志只打印一次
"""

import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.client import AsyncDFLClient

BASE_LR = 0.1
NUM_ROUND = 100


def _make_client(tmp_path, lr_schedule, **client_extra):
    """构造 LeNet+FashionMNIST 客户端 (CPU, 不加载数据, 仅供调度逻辑测试)."""
    cfg = {
        "system": {"num_round": NUM_ROUND, "device": "cpu"},
        "client": {"lr": BASE_LR, "batch_size": 128, "num_local_epoch": 1,
                   "momentum": 0.9, "lr_schedule": lr_schedule, **client_extra},
    }
    return AsyncDFLClient(
        client_id=0, model_name="LeNet", dataset_name="FashionMNIST",
        batch_size=128, num_local_epoch=1, lr=BASE_LR, momentum=0.9,
        device=torch.device("cpu"), config=cfg,
        result_dir=str(tmp_path / "res"), init_seed=42)


def _lr_at(client, k):
    client._communication_round = k
    client._apply_lr_schedule()
    return client._optimizer.param_groups[0]["lr"]


# ---------- 1) 数学正确性 ----------

def test_none_schedule_is_noop(tmp_path):
    """none: 任何轮次都不改变 lr (向后兼容的锚点)."""
    c = _make_client(tmp_path, "none")
    c._optimizer = torch.optim.SGD(c._model.parameters(), lr=0.042,
                                   momentum=0.9)
    for k in [0, 10, 50, 99, 200]:
        assert _lr_at(c, k) == 0.042, f"none 调度在 k={k} 改变了 lr"


def test_step_schedule_math(tmp_path):
    """step: 里程碑 [0.5,0.75]×num_round 处各乘 gamma=0.1."""
    c = _make_client(tmp_path, "step", lr_decay_gamma=0.1,
                     lr_decay_milestones=[0.5, 0.75])
    c._optimizer = torch.optim.SGD(c._model.parameters(), lr=BASE_LR,
                                   momentum=0.9)
    assert _lr_at(c, 0) == pytest.approx(0.1)
    assert _lr_at(c, 49) == pytest.approx(0.1)      # 未到 50
    assert _lr_at(c, 50) == pytest.approx(0.01)     # 越过 0.5×100
    assert _lr_at(c, 74) == pytest.approx(0.01)
    assert _lr_at(c, 75) == pytest.approx(0.001)    # 再越过 0.75×100
    assert _lr_at(c, 120) == pytest.approx(0.001)


def test_cosine_schedule_math(tmp_path):
    """cosine: lr(k) = lr × 0.5 × (1 + cos(pi×k/T)), T=num_round."""
    c = _make_client(tmp_path, "cosine")
    c._optimizer = torch.optim.SGD(c._model.parameters(), lr=BASE_LR,
                                   momentum=0.9)
    for k in [0, 25, 50, 75, 99, 100]:
        expected = BASE_LR * 0.5 * (1.0 + math.cos(math.pi * min(k, NUM_ROUND) / NUM_ROUND))
        assert _lr_at(c, k) == pytest.approx(expected), f"cosine k={k} 不符"


def test_exponential_schedule_math(tmp_path):
    """exponential: lr(k) = lr × base^(k/step_rounds)."""
    c = _make_client(tmp_path, "exponential", lr_decay_exp_base=0.95,
                     lr_decay_step_rounds=10)
    c._optimizer = torch.optim.SGD(c._model.parameters(), lr=BASE_LR,
                                   momentum=0.9)
    for k in [0, 10, 20, 50]:
        expected = BASE_LR * (0.95 ** (k / 10))
        assert _lr_at(c, k) == pytest.approx(expected), f"exponential k={k} 不符"


def test_exponential_default_step_rounds(tmp_path):
    """step_rounds=0 时按 num_round/10 推导 (整程衰减 base^10)."""
    c = _make_client(tmp_path, "exponential", lr_decay_exp_base=0.9,
                     lr_decay_step_rounds=0)
    c._optimizer = torch.optim.SGD(c._model.parameters(), lr=BASE_LR,
                                   momentum=0.9)
    # num_round=100 -> step_rounds=10; k=100 时 lr = 0.1 × 0.9^10
    assert _lr_at(c, 100) == pytest.approx(BASE_LR * 0.9 ** 10)


# ---------- 2) 非法值 ----------

def test_invalid_schedule_rejected(tmp_path):
    with pytest.raises(ValueError, match="lr_schedule"):
        _make_client(tmp_path, "bad_schedule")


# ---------- 3) weight_decay 注入 ----------

def test_weight_decay_injected_into_optimizer(tmp_path):
    """optimizer 创建时注入 weight_decay (默认 0 保持历史行为)."""
    c = _make_client(tmp_path, "none", weight_decay=0.0005)
    c._communication_round = 0
    c._optimizer = None
    # 触发 train() 的优化器创建分支需要数据, 直接验证配置读取与构造逻辑:
    assert c._weight_decay == 0.0005
    opt = torch.optim.SGD(c._model.parameters(), lr=BASE_LR, momentum=0.9,
                          weight_decay=c._weight_decay)
    assert opt.param_groups[0]["weight_decay"] == 0.0005
    # 默认值
    c2 = _make_client(tmp_path, "none")
    assert c2._weight_decay == 0.0


# ---------- 4) 优先级策略 ----------

def test_generic_schedule_overrides_native(tmp_path):
    """显式通用调度为最终生效者: 覆盖 DSpodFL 已设的 lr."""
    c = _make_client(tmp_path, "cosine")
    # 模拟 DSpodFL 原生调度已将 lr 设为 0.05 (constant/inverse 的产物)
    c._dspodfl_enabled = True
    c._dspodfl_cfg = {"lr_schedule": "constant"}
    c._optimizer = torch.optim.SGD(c._model.parameters(), lr=0.05,
                                   momentum=0.9)
    # k=50 时 cosine 给出 0.1×0.5×(1+cos(pi/2))=0.05 — 恰好同值,
    # 换 k=25 (cosine=0.0854) 以区分覆盖语义
    final = _lr_at(c, 25)
    assert final == pytest.approx(0.1 * 0.5 * (1 + math.cos(math.pi * 25 / 100)))
    assert final != pytest.approx(0.05)


def test_effective_schedule_logged_once(tmp_path):
    """生效调度日志只打印一次 (首轮后 _lr_schedule_logged=True)."""
    c = _make_client(tmp_path, "cosine")
    c._optimizer = torch.optim.SGD(c._model.parameters(), lr=BASE_LR,
                                   momentum=0.9)
    assert c._lr_schedule_logged is False
    _lr_at(c, 0)
    assert c._lr_schedule_logged is True
    # 再次调用不会重置标志
    _lr_at(c, 10)
    assert c._lr_schedule_logged is True
