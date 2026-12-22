"""Shared asymmetric neuron-wise preconditioning for asynchronous DFL.

SAPO keeps the model forward pass and communication payload unchanged. A fixed,
deterministic, client-shared diagonal preconditioner is attached to hidden-neuron
coordinates and applied to gradients before the persistent SGD momentum state.
It does not freeze parameters or claim to remove the network's functional
permutation symmetry; it breaks permutation equivariance of the optimizer update.
"""

import hashlib
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .config import SAPOConfig


class SharedAsymmetricPreconditioner:
    """A deterministic, shared diagonal update preconditioner."""

    def __init__(self, seed: int, config: SAPOConfig):
        self.seed = int(seed)
        self.config = config
        self._entries: Dict[int, Tuple[str, nn.Parameter, torch.Tensor]] = {}
        self.layer_scales: Dict[str, torch.Tensor] = {}

    def _scale(self, width: int, key: str) -> torch.Tensor:
        if width <= 0:
            raise ValueError(f"SAPO: invalid width for {key}: {width}")
        if width == 1 or self.config.strength == 0:
            value = torch.ones(width, dtype=torch.float32)
        else:
            # Stable layer-specific seed; never use Python hash(), which is
            # randomized between interpreter processes.
            digest = hashlib.sha256(f"{self.seed}:{key}".encode("utf-8")).digest()
            layer_seed = int.from_bytes(digest[:8], "big") % (2**63 - 1)
            generator = torch.Generator(device="cpu")
            generator.manual_seed(layer_seed)

            # Symmetric log-scales have geometric mean one. They are shuffled
            # over neuron indices so the shared optimizer geometry is asymmetric.
            lower = abs(float(torch.log(torch.tensor(self.config.scale_min))))
            upper = abs(float(torch.log(torch.tensor(self.config.scale_max))))
            span = min(self.config.strength, lower, upper)
            levels = torch.linspace(-span, span, steps=width)
            value = torch.exp(levels[torch.randperm(width, generator=generator)])

        self.layer_scales[key] = value.detach().clone()
        return value

    def _register(self, name: str, param: Optional[nn.Parameter],
                  scale: torch.Tensor) -> None:
        if param is None or not param.requires_grad:
            return
        if tuple(scale.shape) != tuple(param.shape):
            try:
                scale = scale.expand_as(param).contiguous()
            except RuntimeError as exc:
                raise ValueError(
                    f"SAPO scale for {name} has shape {tuple(scale.shape)}, "
                    f"but parameter has shape {tuple(param.shape)}"
                ) from exc
        self._entries[id(param)] = (
            name, param, scale.detach().to(dtype=torch.float32, device="cpu").clone()
        )

    def register_linear(self, name: str, layer: nn.Linear,
                        d_in: torch.Tensor, d_out: torch.Tensor) -> None:
        if d_in.numel() != layer.in_features or d_out.numel() != layer.out_features:
            raise ValueError(f"SAPO Linear coordinate mismatch at {name}")
        # G_tilde = D_out @ G @ D_in; broadcast over [out_features, in_features].
        weight_scale = d_out.view(-1, 1) * d_in.view(1, -1)
        self._register(f"{name}.weight", layer.weight, weight_scale)
        self._register(f"{name}.bias", layer.bias, d_out)

    def register_conv2d(self, name: str, layer: nn.Conv2d,
                        d_in: torch.Tensor, d_out: torch.Tensor) -> None:
        if layer.groups != 1:
            raise NotImplementedError(
                f"SAPO v1 does not support grouped/depthwise Conv2d: {name}, "
                f"groups={layer.groups}"
            )
        if d_in.numel() != layer.in_channels or d_out.numel() != layer.out_channels:
            raise ValueError(f"SAPO Conv2d coordinate mismatch at {name}")
        weight_scale = d_out[:, None, None, None] * d_in[None, :, None, None]
        self._register(f"{name}.weight", layer.weight, weight_scale)
        self._register(f"{name}.bias", layer.bias, d_out)

    def missing_parameters(self, model: nn.Module) -> List[str]:
        return [
            name for name, param in model.named_parameters()
            if param.requires_grad and id(param) not in self._entries
        ]

    def assert_full_coverage(self, model: nn.Module) -> None:
        missing = self.missing_parameters(model)
        if missing:
            raise NotImplementedError(
                "SAPO v1 has no explicit neuron-coordinate mapping for: "
                + ", ".join(missing)
                + ". Supported first-version models: MLP, LeNet, AlexCifarNet."
            )

    @torch.no_grad()
    def step(self, optimizer: torch.optim.Optimizer) -> None:
        """Precondition (grad + coupled weight decay), then call base SGD step.

        Applying the preconditioner before optimizer.step() means the persistent
        SGD momentum buffer receives the preconditioned gradient. Weight decay is
        folded into that same gradient and the optimizer's own decay is temporarily
        disabled, avoiding a second, unpreconditioned decay contribution.
        """
        original_decays = []
        try:
            for group in optimizer.param_groups:
                decay = float(group.get("weight_decay", 0.0))
                original_decays.append(decay)
                group["weight_decay"] = 0.0
                for param in group["params"]:
                    if param.grad is None:
                        continue
                    entry = self._entries.get(id(param))
                    if entry is None:
                        raise RuntimeError(
                            "SAPO optimizer contains a parameter not covered by its architecture adapter"
                        )
                    if decay:
                        param.grad.add_(param, alpha=decay)
                    scale = entry[2].to(device=param.device, dtype=param.dtype)
                    param.grad.mul_(scale)
            optimizer.step()
        finally:
            for group, decay in zip(optimizer.param_groups, original_decays):
                group["weight_decay"] = decay

    def summary(self) -> str:
        return (
            f"mapped_parameters={len(self._entries)}, "
            f"coded_hidden_layers={len(self.layer_scales)}, seed={self.seed}"
        )


def _ones(width: int) -> torch.Tensor:
    return torch.ones(width, dtype=torch.float32)


def _register_linear_chain(pre: SharedAsymmetricPreconditioner,
                           layers: List[nn.Linear], input_scale: torch.Tensor,
                           prefix: str) -> None:
    current_in = input_scale
    for index, layer in enumerate(layers):
        # External input and classifier output coordinates are not permuted.
        is_classifier_output = index == len(layers) - 1
        current_out = (
            _ones(layer.out_features) if is_classifier_output
            else pre._scale(layer.out_features, f"{prefix}.{index}")
        )
        pre.register_linear(f"{prefix}.{index}", layer, current_in, current_out)
        current_in = current_out


def build_shared_preconditioner(model: nn.Module, model_name: str,
                                config: SAPOConfig, global_seed: int
                                ) -> SharedAsymmetricPreconditioner:
    """Build an explicit architecture adapter for MLP, LeNet, or AlexCifarNet.

    Hidden channels share one scale on the output axis of their producing layer
    and the input axis of their consuming layer. Flattened NCHW feature maps use
    channel-major repeat_interleave(spatial_size) to match PyTorch tensor layout.
    """
    pre = SharedAsymmetricPreconditioner(
        seed=int(global_seed) + config.seed_offset, config=config
    )

    if model_name == "MLP":
        linears = [m for m in model.layers if isinstance(m, nn.Linear)]
        if len(linears) < 2:
            raise ValueError("SAPO MLP adapter expects hidden Linear(s) and classifier")
        _register_linear_chain(
            pre, linears, _ones(linears[0].in_features), "mlp"
        )

    elif model_name == "LeNet":
        d_input = _ones(model.conv1.in_channels)
        d_conv1 = pre._scale(model.conv1.out_channels, "lenet.conv1")
        pre.register_conv2d("conv1", model.conv1, d_input, d_conv1)

        d_conv2 = pre._scale(model.conv2.out_channels, "lenet.conv2")
        pre.register_conv2d("conv2", model.conv2, d_conv1, d_conv2)

        if model.fc1.in_features % model.conv2.out_channels != 0:
            raise ValueError("SAPO LeNet flatten width is not divisible by channels")
        spatial = model.fc1.in_features // model.conv2.out_channels
        flattened_scale = d_conv2.repeat_interleave(spatial)
        _register_linear_chain(
            pre, [model.fc1, model.fc2, model.fc3],
            flattened_scale, "lenet.fc"
        )

    elif model_name == "AlexCifarNet":
        convs = [m for m in model.features if isinstance(m, nn.Conv2d)]
        linears = [m for m in model.classifier if isinstance(m, nn.Linear)]
        if len(convs) != 2 or len(linears) != 3:
            raise ValueError(
                "SAPO AlexCifarNet adapter expects 2 Conv2d and 3 Linear modules"
            )

        d_input = _ones(convs[0].in_channels)
        d_conv1 = pre._scale(convs[0].out_channels, "alex.conv1")
        pre.register_conv2d("features.conv1", convs[0], d_input, d_conv1)

        d_conv2 = pre._scale(convs[1].out_channels, "alex.conv2")
        pre.register_conv2d("features.conv2", convs[1], d_conv1, d_conv2)

        if linears[0].in_features % convs[-1].out_channels != 0:
            raise ValueError("SAPO AlexCifarNet flatten width is not divisible by channels")
        spatial = linears[0].in_features // convs[-1].out_channels
        flattened_scale = d_conv2.repeat_interleave(spatial)
        _register_linear_chain(
            pre, linears, flattened_scale, "alex.classifier"
        )

    else:
        raise NotImplementedError(
            f"SAPO v1 does not yet support {model_name!r}. "
            "Supported: MLP, LeNet, AlexCifarNet. ResNet needs tied scales across "
            "residual branches; MobileNet needs grouped/depthwise adapters."
        )

    pre.assert_full_coverage(model)
    return pre
