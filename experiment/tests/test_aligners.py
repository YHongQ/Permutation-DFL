# tests/test_aligners.py
"""对齐模块单元测试."""
import copy
import torch
import pytest
import torch.nn as nn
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


def _equivariant_cnn():
    """置换等变小 CNN (无 LRN/BN): Conv->ReLU->Conv->ReLU->Flatten->Linear->ReLU->Linear."""
    net = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(),
        nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(),
        nn.Flatten(),
        nn.Linear(16 * 8 * 8, 24), nn.ReLU(),
        nn.Linear(24, 10),
    )
    return net


def _consistent_permute(model, seed=0):
    """对隐藏层施加一致的神经元置换 (末层输出不动), 保持函数等价."""
    g = torch.Generator().manual_seed(seed)
    m = copy.deepcopy(model)
    prev_perm = None
    prev_is_conv = False
    prev_out_ch = 0
    for module in m.modules():
        if not isinstance(module, (nn.Conv2d, nn.Linear)):
            continue
        out_dim, in_dim = module.weight.size(0), module.weight.size(1)
        if prev_perm is not None and len(prev_perm) == in_dim:
            with torch.no_grad():
                module.weight.data = module.weight.data[:, prev_perm]
        elif prev_perm is not None and in_dim > len(prev_perm) and prev_is_conv and in_dim % prev_out_ch == 0:
            S = in_dim // prev_out_ch
            idx = torch.arange(in_dim)
            with torch.no_grad():
                fp = prev_perm[idx // S] * S + (idx % S)
                module.weight.data = module.weight.data[:, fp]
        p = None
        if isinstance(module, nn.Linear) and out_dim != 10:  # 末层输出不动
            pass
        else:
            p = torch.randperm(out_dim, generator=g)
            with torch.no_grad():
                module.weight.data = module.weight.data[p]
                if module.bias is not None:
                    module.bias.data = module.bias.data[p]
        prev_perm, prev_is_conv, prev_out_ch = p, isinstance(module, nn.Conv2d), (out_dim if isinstance(module, nn.Conv2d) else 0)
    return m


def test_align_permutation_direction_and_merge():
    """回归测试: 置换等变模型对齐后须精确落回 anchor 空间, 且权重平均合并正确.

    旧实现 (perm[source]=target 约定) 因逆置换在输入/输出侧相互抵消, 虽能保持
    函数, 但对齐模型落回 perm^2 空间, 破坏 DIMAT 的权重平均合并. 本测试同时
    断言 (1) 权重精确恢复 anchor, (2) (anchor + aligned)/2 == anchor.
    """
    torch.manual_seed(0)
    base = _equivariant_cnn().eval()
    with torch.no_grad():
        for p in base.parameters():
            p.copy_(torch.randn_like(p) * 0.5)
    x = torch.randn(128, 3, 8, 8)
    with torch.no_grad():
        ref = base(x)

    aligner = LayerwiseActivationAligner(device=torch.device("cpu"))
    for seed in range(3):
        src = _consistent_permute(base, seed=100 + seed)
        aligned = aligner.align(base, src, probe_input=x)
        # (1) 权重须精确恢复 anchor 空间
        w_err = 0.0
        sdict, bdict = dict(aligned.named_parameters()), dict(base.named_parameters())
        for k in bdict:
            w_err = max(w_err, (sdict[k] - bdict[k]).abs().max().item())
        assert w_err < 1e-4, f"seed={seed}: 权重未落回 anchor 空间, 误差={w_err:.2e}"
        # (2) 合并正确性: (anchor + aligned)/2 须 ≈ anchor
        merged = copy.deepcopy(base)
        with torch.no_grad():
            for k, mp in merged.named_parameters():
                mp.data.copy_((bdict[k].data + sdict[k].data) / 2)
            mf = merged(x)
        assert torch.allclose(mf, ref, atol=1e-4), f"seed={seed}: 合并后函数偏离 anchor"

