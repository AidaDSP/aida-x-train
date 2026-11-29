#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Recurrent models (LSTM / GRU), equivalent to Automated-GuitarAmpModelling's SimpleRNN.

`nn.LSTM` / `nn.GRU` are used directly rather than hand-written cells so that
cuDNN's fused kernels are available, which is a large speedup on GPU.

Copyright (c) 2025 Aida DSP (Massimo Pennazio)
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from . import ModelError, register

UNIT_TYPES = {"LSTM": nn.LSTM, "GRU": nn.GRU}


class SimpleRNN(nn.Module):
    """One or more recurrent layers followed by a linear mixer.

    Tensors are (seq_len, batch, channels) throughout, matching the recurrent
    modules' default layout and avoiding transposes in the training loop.
    """

    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 12,
        num_layers: int = 1,
        unit_type: str = "LSTM",
        out_bias: bool = False,
        dropout: float = 0.0,
        output_size: int = 1,
    ):
        super().__init__()

        unit_type = unit_type.upper()
        if unit_type not in UNIT_TYPES:
            raise ModelError(
                f"unit_type must be one of {sorted(UNIT_TYPES)}, got {unit_type!r}"
            )

        self.unit_type = unit_type
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.rec = UNIT_TYPES[unit_type](
            input_size, hidden_size, num_layers, batch_first=False, dropout=dropout
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lin = nn.Linear(hidden_size, output_size, bias=out_bias)

        self.hidden: Optional[Any] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y, self.hidden = self.rec(x, self.hidden)
        return self.lin(self.dropout(y))

    def detach_hidden(self) -> None:
        """Cuts the autograd graph between truncated BPTT segments."""
        if self.hidden is None:
            return
        if isinstance(self.hidden, tuple):
            self.hidden = tuple(h.detach() for h in self.hidden)
        else:
            self.hidden = self.hidden.detach()

    def reset_hidden(self) -> None:
        """Returns to a zeroed state, as PyTorch does for a `None` hidden state."""
        self.hidden = None

    @torch.no_grad()
    def settled_state(self, num_samples: int = 48000) -> Tuple[torch.Tensor, ...]:
        """Runs the network on silence and returns the state it settles at.

        A trained network's response to silence is not zero, so a model whose
        state has merely been zeroed produces an incorrect transient until it
        has run long enough to settle. Storing this state lets a host start
        from it directly. It must be computed on silence, not taken from the
        end of training, where it would correspond to the last batch.
        """
        was_training = self.training
        self.eval()

        device = next(self.parameters()).device
        silence = torch.zeros(
            num_samples, 1, self.rec.input_size, device=device, dtype=torch.float32
        )

        _, state = self.rec(silence, None)

        self.train(was_training)
        return state if isinstance(state, tuple) else (state,)


@register("SimpleRNN")
def _build(config: Dict[str, Any], input_size: int = 1) -> SimpleRNN:
    # Input-to-output skip connections used to be supported. They add the raw
    # input to the output, which turns the model into amp + dry signal and
    # comb-filters unless carefully calibrated, so they were removed.
    for key in ("skip", "skip_con"):
        if config.get(key):
            raise ModelError(
                f"'{key}' is no longer supported: input skip connections have been "
                "removed from the trainer; remove it from the config"
            )
    return SimpleRNN(
        input_size=input_size,
        hidden_size=int(config.get("hidden_size", 12)),
        num_layers=int(config.get("num_layers", 1)),
        unit_type=str(config.get("unit_type", "LSTM")),
        out_bias=bool(config.get("out_bias", False)),
        dropout=float(config.get("dropout", 0.0)),
        output_size=int(config.get("output_size", 1)),
    )
