# tests/test_aligners.py
"""对齐模块单元测试."""
import copy
import torch
import pytest
from src.models import init_model
from src.aligners.activation_matcher import LayerwiseActivationAligner


def test_align_identity():
    """相同模型对齐后应功能等价."""
    model = init_model("AlexCifarNet", 10, 3)
    x = torch.randn(8, 3, 32, 32)
    aligner = LayerwiseActivationAligner(device=torch.device("cpu"))
    aligned = aligner.align(model, copy.deepcopy(model), probe_input=x)
    with torch.no_grad():
        assert torch.allclose(model(x), aligned(x), atol=1e-4)


def test_align_recovers_permutation():
    """对置换后的模型对齐, 应恢复功能等价."""
    model_a = init_model("AlexCifarNet", 10, 3)
    model_b = copy.deepcopy(model_a)
    # 置换 features.0 的输出和 features.4 的输入
    perm = torch.randperm(64)
    with torch.no_grad():
        model_b.features[0].weight.data = model_b.features[0].weight.data[perm]
        model_b.features[0].bias.data = model_b.features[0].bias.data[perm]
        model_b.features[4].weight.data = model_b.features[4].weight.data[:, perm]
    x = torch.randn(16, 3, 32, 32)
    aligner = LayerwiseActivationAligner(device=torch.device("cpu"))
    aligned = aligner.align(model_a, model_b, probe_input=x)
    with torch.no_grad():
        assert torch.allclose(model_a(x), aligned(x), atol=1e-3)
