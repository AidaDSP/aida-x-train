#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Feed-forward (non-autoregressive) conditional WaveNet with summed skip connections.

The architecture is a stack of layer arrays. Each layer applies a causal
dilated convolution, adds a 1x1 projection of the conditioning signal, applies
an activation, accumulates the result into a summed skip bus ("head"), and
passes a 1x1 projection on to the next layer as a residual. Each layer array
ends with a convolution that re-channels the skip bus.

Lineage: van den Oord et al. 2016 introduced dilated causal convolutions with
summed skip connections and local conditioning; Rethage, Pons & Serra 2018 made
the network feed-forward (a discriminative regressor rather than a generative
model); Damskaegg et al. 2019 and Wright, Damskaegg & Vaelimaeki 2020 applied it
to virtual-analog circuit and amplifier modelling.

Everything is configurable - per-layer kernel sizes, arbitrary (not just
power-of-two) dilations, the output head's kernel size, dilation and bias, and
the activation - so new topologies are a configuration change rather than a
code change. Two widely referenced configurations correspond to:
- A1: two layer arrays with tanh activation, uniform kernel size 3,
  power-of-two dilations (1, 2, 4, ..., 512), and a 1x1 dense head.
- A2: a single layer array with LeakyReLU(alpha=0.01) activation, mixed
  per-layer kernel sizes (6 and 15), an irregular dilation schedule
  (1, 3, 7, 17, 41, 101, 239), and a dilated convolutional head (kernel size 16).

Copyright (c) 2025 Aida DSP (Massimo Pennazio)
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn

from . import ModelError, register

# Options the runtime engine can represent. Anything outside this set may be
# trained for research but will be refused at export.
DEPLOYABLE_ACTIVATIONS = ("tanh", "leaky_relu", "relu", "sigmoid")


def _make_activation(name: str, alpha: float) -> nn.Module:
    name = name.lower()
    if name == "tanh":
        return nn.Tanh()
    if name in ("leaky_relu", "prelu"):
        return nn.LeakyReLU(negative_slope=alpha)
    if name == "relu":
        return nn.ReLU()
    if name == "sigmoid":
        return nn.Sigmoid()
    if name == "gelu":
        return nn.GELU()
    if name in ("", "linear", "identity"):
        return nn.Identity()
    raise ModelError(f"unknown activation: {name!r}")


class _Layer(nn.Module):
    """One WaveNet layer: dilated conv + conditioning mixin + residual + skip."""

    def __init__(
        self,
        condition_size: int,
        channels: int,
        kernel_size: int,
        dilation: int,
        activation: nn.Module,
        gated: bool = False,
    ):
        super().__init__()

        self.kernel_size = kernel_size
        self.dilation = dilation
        self.gated = gated

        # A gated layer produces two half-width streams, tanh(a) * sigmoid(b),
        # as in the original formulation. Non-gated is the common choice for
        # virtual-analog work and is what the runtime engine supports.
        conv_out = 2 * channels if gated else channels

        self.conv = nn.Conv1d(
            channels, conv_out, kernel_size, dilation=dilation, bias=True
        )
        # Local conditioning: the model input is re-injected at every layer.
        self.mixin = nn.Conv1d(condition_size, conv_out, 1, bias=False)
        self.one_by_one = nn.Conv1d(channels, channels, 1, bias=True)
        self.activation = activation

        self.channels = channels

    @property
    def receptive_field(self) -> int:
        return (self.kernel_size - 1) * self.dilation

    def forward(
        self, x: torch.Tensor, condition: torch.Tensor, head: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Causal: pad only on the left, so no output depends on future input.
        z = self.conv(nn.functional.pad(x, (self.receptive_field, 0)))
        z = z + self.mixin(condition)

        if self.gated:
            a, b = z.split(self.channels, dim=1)
            activated = torch.tanh(a) * torch.sigmoid(b)
        else:
            activated = self.activation(z)

        return x + self.one_by_one(activated), head + activated


class _LayerArray(nn.Module):
    """A stack of layers sharing one summed skip bus."""

    def __init__(
        self,
        input_size: int,
        condition_size: int,
        head_size: int,
        channels: int,
        kernel_sizes: Sequence[int],
        dilations: Sequence[int],
        head_kernel_size: int = 1,
        head_dilation: int = 1,
        head_bias: bool = False,
        activation: str = "tanh",
        activation_alpha: float = 0.01,
        gated: bool = False,
    ):
        super().__init__()

        if len(kernel_sizes) != len(dilations):
            raise ModelError(
                f"kernel_sizes has {len(kernel_sizes)} entries but dilations has "
                f"{len(dilations)}; they must match one-to-one"
            )
        if not kernel_sizes:
            raise ModelError("a layer array needs at least one layer")

        self.channels = channels
        self.head_size = head_size
        self.head_kernel_size = head_kernel_size
        self.head_dilation = head_dilation
        self.activation_name = activation
        self.activation_alpha = activation_alpha
        self.gated = gated

        # Bias-free, as the following layers all carry their own bias.
        self.rechannel = nn.Conv1d(input_size, channels, 1, bias=False)

        self.layers = nn.ModuleList(
            _Layer(
                condition_size,
                channels,
                k,
                d,
                _make_activation(activation, activation_alpha),
                gated=gated,
            )
            for k, d in zip(kernel_sizes, dilations)
        )

        self.head = nn.Conv1d(
            channels,
            head_size,
            head_kernel_size,
            dilation=head_dilation,
            bias=head_bias,
        )

    @property
    def receptive_field(self) -> int:
        layers = sum(layer.receptive_field for layer in self.layers)
        return layers + (self.head_kernel_size - 1) * self.head_dilation

    def forward(
        self, x: torch.Tensor, condition: torch.Tensor, head: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        y = self.rechannel(x)
        for layer in self.layers:
            y, head = layer(y, condition, head)

        pad = (self.head_kernel_size - 1) * self.head_dilation
        return y, self.head(nn.functional.pad(head, (pad, 0)))

    def describe(self) -> Dict[str, Any]:
        """The layer array as it appears in the model file."""
        return {
            "type": "wavenet-layer-array",
            "input_size": self.rechannel.in_channels,
            "condition_size": self.layers[0].mixin.in_channels,
            "channels": self.channels,
            "head_size": self.head_size,
            "kernel_sizes": [layer.kernel_size for layer in self.layers],
            "dilations": [layer.dilation for layer in self.layers],
            "head_kernel_size": self.head_kernel_size,
            "head_dilation": self.head_dilation,
            "head_bias": self.head.bias is not None,
            "activation": self.activation_name,
            "activation_alpha": self.activation_alpha,
        }


class WaveNet(nn.Module):
    """A feed-forward conditional WaveNet.

    Tensors are (batch, channels, samples), the layout `nn.Conv1d` expects.
    """

    def __init__(
        self,
        layer_arrays: List[Dict[str, Any]],
        condition_size: int = 1,
        head_scale: float = 1.0,
    ):
        super().__init__()

        if not layer_arrays:
            raise ModelError("a wavenet needs at least one layer array")

        # Consecutive arrays are linked twice over: the residual stream carries
        # `channels` into the next array's input, and the skip bus carries
        # `head_size` into the next array's accumulator, which is `channels`
        # wide there. Both must line up or the model is not connected.
        for i in range(1, len(layer_arrays)):
            previous, current = layer_arrays[i - 1], layer_arrays[i]
            if current["input_size"] != previous["channels"]:
                raise ModelError(
                    f"layers[{i}].input_size is {current['input_size']} but must equal "
                    f"layers[{i - 1}].channels ({previous['channels']}): the residual "
                    "stream of one layer array is the input of the next"
                )
            if current["channels"] != previous["head_size"]:
                raise ModelError(
                    f"layers[{i}].channels is {current['channels']} but must equal "
                    f"layers[{i - 1}].head_size ({previous['head_size']}): the skip bus "
                    "of one layer array is accumulated into the next"
                )

        self.condition_size = condition_size
        self.arrays = nn.ModuleList(
            _LayerArray(condition_size=condition_size, **spec) for spec in layer_arrays
        )
        self.head_scale = nn.Parameter(torch.tensor(float(head_scale)))

    @property
    def receptive_field(self) -> int:
        """Samples of history the model needs, matching the runtime engine's definition.

        Feeding this many samples of silence puts the delay lines into exactly
        the state they would have after running on silence forever, so no
        state needs to be stored with the model.
        """
        return sum(array.receptive_field for array in self.arrays)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        condition = x
        head = torch.zeros(
            x.shape[0], self.arrays[0].channels, x.shape[2], device=x.device, dtype=x.dtype
        )

        y = x
        for i, array in enumerate(self.arrays):
            # Each array after the first starts from the previous array's head
            # output rather than a zeroed bus.
            y, head = array(y, condition, head)

        return head * self.head_scale

    def describe(self) -> Dict[str, Any]:
        return {
            "architecture": "wavenet",
            "in_shape": [None, None, self.condition_size],
            "head_scale": float(self.head_scale.detach().cpu()),
            "layers": [array.describe() for array in self.arrays],
        }

    def deployability_report(self) -> Tuple[bool, List[str]]:
        reasons: List[str] = []

        for i, array in enumerate(self.arrays):
            if array.gated:
                reasons.append(
                    f"layer array {i} uses gated activations, which the runtime "
                    "engine does not implement"
                )
            if array.activation_name.lower() not in DEPLOYABLE_ACTIVATIONS:
                reasons.append(
                    f"layer array {i} uses activation '{array.activation_name}'; "
                    f"the runtime engine supports: {', '.join(DEPLOYABLE_ACTIVATIONS)}"
                )

        return (not reasons), reasons


@register("WaveNet")
def _build(config: Dict[str, Any], input_size: int = 1) -> WaveNet:
    layers = config.get("layers")
    if not layers:
        raise ModelError(
            "wavenet config must contain a 'layers' list describing each layer array"
        )

    specs = []
    for i, raw in enumerate(layers):
        spec = dict(raw)
        spec.pop("type", None)
        spec.pop("condition_size", None)

        # A scalar kernel_size applied to every layer is accepted as shorthand.
        if "kernel_sizes" not in spec:
            if "kernel_size" not in spec:
                raise ModelError(
                    f"layers[{i}] needs 'kernel_sizes' (or a scalar 'kernel_size')"
                )
            dilations = spec.get("dilations")
            if dilations is None:
                raise ModelError(f"layers[{i}] needs 'dilations'")
            spec["kernel_sizes"] = [int(spec.pop("kernel_size"))] * len(dilations)

        # The first array takes the model input; later ones take the previous
        # array's residual stream, which is `channels` wide.
        if "input_size" not in spec:
            spec["input_size"] = input_size if i == 0 else specs[-1]["channels"]

        specs.append(spec)

    return WaveNet(
        layer_arrays=specs,
        condition_size=input_size,
        head_scale=float(config.get("head_scale", 1.0)),
    )
