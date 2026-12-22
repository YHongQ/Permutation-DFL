"""Unit tests for SAPO's shared asymmetric preconditioner."""

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.sapo import SAPOConfig, build_shared_preconditioner


class TinyMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(5, 7), nn.ReLU(),
            nn.Linear(7, 6), nn.ReLU(),
            nn.Linear(6, 3),
        )

    def forward(self, x):
        return self.layers(x)


def test_peer_scales_are_identical_for_same_seed_and_architecture():
    cfg = SAPOConfig(strength=0.08)
    model_a, model_b = TinyMLP(), TinyMLP()
    pre_a = build_shared_preconditioner(model_a, "MLP", cfg, global_seed=17)
    pre_b = build_shared_preconditioner(model_b, "MLP", cfg, global_seed=17)
    assert pre_a.layer_scales.keys() == pre_b.layer_scales.keys()
    for key in pre_a.layer_scales:
        assert torch.equal(pre_a.layer_scales[key], pre_b.layer_scales[key])


def test_strength_zero_matches_vanilla_sgd_with_momentum_and_weight_decay():
    torch.manual_seed(5)
    model_ref, model_sapo = TinyMLP(), TinyMLP()
    model_sapo.load_state_dict(model_ref.state_dict())
    pre = build_shared_preconditioner(
        model_sapo, "MLP", SAPOConfig(strength=0.0), global_seed=5
    )
    opt_ref = torch.optim.SGD(
        model_ref.parameters(), lr=0.03, momentum=0.9, weight_decay=0.02
    )
    opt_sapo = torch.optim.SGD(
        model_sapo.parameters(), lr=0.03, momentum=0.9, weight_decay=0.02
    )
    x, y = torch.randn(9, 5), torch.randint(0, 3, (9,))
    nn.CrossEntropyLoss()(model_ref(x), y).backward()
    nn.CrossEntropyLoss()(model_sapo(x), y).backward()
    opt_ref.step()
    pre.step(opt_sapo)
    for a, b in zip(model_ref.parameters(), model_sapo.parameters()):
        assert torch.allclose(a, b, atol=1e-7, rtol=1e-6)


def test_distinct_scales_do_not_commute_with_nontrivial_permutation():
    model = TinyMLP()
    pre = build_shared_preconditioner(
        model, "MLP", SAPOConfig(strength=0.12), global_seed=9
    )
    d = pre.layer_scales["mlp.0"]
    assert torch.unique(d).numel() == d.numel()
    perm = torch.eye(d.numel())[[1, 0] + list(range(2, d.numel()))]
    assert not torch.allclose(torch.diag(d) @ perm, perm @ torch.diag(d))


def test_all_parameters_are_trainable_and_covered():
    model = TinyMLP()
    pre = build_shared_preconditioner(
        model, "MLP", SAPOConfig(strength=0.08), global_seed=8
    )
    before = [p.detach().clone() for p in model.parameters()]
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    nn.CrossEntropyLoss()(model(torch.randn(10, 5)),
                          torch.randint(0, 3, (10,))).backward()
    pre.step(optimizer)
    assert pre.missing_parameters(model) == []
    for old, new in zip(before, model.parameters()):
        assert new.requires_grad
        assert not torch.equal(old, new)


def test_layer_scales_respect_configured_bounds():
    pre = build_shared_preconditioner(
        TinyMLP(), "MLP",
        SAPOConfig(strength=0.4, scale_min=0.9, scale_max=1.1),
        global_seed=8,
    )
    for scale in pre.layer_scales.values():
        assert float(scale.min()) >= 0.9 - 1e-6
        assert float(scale.max()) <= 1.1 + 1e-6


def test_preconditioner_must_be_rebound_after_model_replacement():
    """An aggregated model has new Parameter objects and needs a fresh adapter."""
    cfg = SAPOConfig(strength=0.08)
    old_model = TinyMLP()
    stale_preconditioner = build_shared_preconditioner(
        old_model, "MLP", cfg, global_seed=31
    )

    # Simulate aggregation: a new Module is created, then receives merged weights.
    aggregated_model = TinyMLP()
    aggregated_model.load_state_dict(old_model.state_dict())
    optimizer = torch.optim.SGD(
        aggregated_model.parameters(), lr=0.03, momentum=0.9,
        weight_decay=0.01,
    )
    x, y = torch.randn(8, 5), torch.randint(0, 3, (8,))
    nn.CrossEntropyLoss()(aggregated_model(x), y).backward()

    try:
        stale_preconditioner.step(optimizer)
    except RuntimeError as exc:
        assert "not covered by its architecture adapter" in str(exc)
    else:
        raise AssertionError("stale SAPO mapping unexpectedly accepted new Parameters")

    # Rebuilding against the replacement model restores complete coverage.
    rebound_preconditioner = build_shared_preconditioner(
        aggregated_model, "MLP", cfg, global_seed=31
    )
    rebound_preconditioner.step(optimizer)
    assert rebound_preconditioner.missing_parameters(aggregated_model) == []


class TinyLeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)


class TinyAlexCifarNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.LocalResponseNorm(4),
            nn.Conv2d(64, 64, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.LocalResponseNorm(4),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.classifier = nn.Sequential(
            nn.Linear(4096, 384), nn.ReLU(inplace=True),
            nn.Linear(384, 192), nn.ReLU(inplace=True),
            nn.Linear(192, 10),
        )


def test_lenet_adapter_covers_all_trainable_parameters():
    model = TinyLeNet()
    pre = build_shared_preconditioner(
        model, "LeNet", SAPOConfig(strength=0.08), global_seed=21
    )
    assert pre.missing_parameters(model) == []


def test_alex_cifarnet_adapter_covers_all_trainable_parameters():
    model = TinyAlexCifarNet()
    pre = build_shared_preconditioner(
        model, "AlexCifarNet", SAPOConfig(strength=0.08), global_seed=22
    )
    assert pre.missing_parameters(model) == []
