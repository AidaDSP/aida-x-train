#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase: evaluate.

Measures a trained model on the test split and reports the numbers used to
compare amplifier models:

  - ESR, the error-to-signal ratio, computed on the raw signals. This is the
    figure quoted in the literature and in released model statistics, so it is
    deliberately *not* pre-emphasised and not weighted, unlike the training
    loss. A training loss and an ESR are not comparable numbers.
  - the pre-emphasised ESR, which is what the training loss actually minimises.
  - DC, the mean-offset error.
  - SNR in dB, which is just ESR expressed logarithmically and is easier to
    reason about by ear: -10*log10(ESR).

The whole test split is processed in one pass, after prewarming the model on
silence, exactly as a plugin would after loading it.

Copyright (c) 2025 Aida DSP (Massimo Pennazio)
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch

from . import losses, models

LOGGER = logging.getLogger("core")

# Chunk size for streaming the test signal through the model. Large enough to
# keep the GPU busy, small enough that a long test split does not run out of
# memory. It is also bounded by cuDNN, which refuses recurrent calls over very
# long sequences with CUDNN_STATUS_NOT_SUPPORTED.
CHUNK = 1 << 14

# cuDNN rejects recurrent calls over very long sequences with
# CUDNN_STATUS_NOT_SUPPORTED, so recurrent rendering is capped independently of
# the chunk size chosen for feed-forward models.
RECURRENT_CHUNK_LIMIT = 1 << 14


def esr(predicted: torch.Tensor, target: torch.Tensor) -> float:
    """Error-to-signal ratio, the standard figure of merit for these models."""
    energy = float(torch.sum(target**2))
    if energy <= 0.0:
        return math.inf
    return float(torch.sum((target - predicted) ** 2)) / energy


def dc_error(predicted: torch.Tensor, target: torch.Tensor) -> float:
    energy = float(torch.sum(target**2))
    if energy <= 0.0:
        return math.inf
    return float(torch.sum(torch.mean(target - predicted, dim=0) ** 2)) / energy


def snr_db(ratio: float) -> float:
    return math.inf if ratio <= 0.0 else -10.0 * math.log10(ratio)


@torch.no_grad()
def _render(model, x: torch.Tensor, recurrent: bool) -> torch.Tensor:
    """Runs a whole signal through the model in chunks.

    A recurrent model carries its state from one chunk to the next, so plain
    chunking is exact. A feed-forward model has no state: it zero-pads its
    input on the left, so each fresh chunk fabricates a silent history and
    injects a transient one receptive field long at every boundary. The
    measured error then depends on the chunk size, which is plainly wrong.
    Each chunk is therefore handed the preceding `receptive_field` samples as
    context and their outputs are discarded. For the first chunk the model's
    own zero padding is correct, since silence genuinely precedes the signal.
    """
    out = []
    if recurrent:
        step = min(CHUNK, RECURRENT_CHUNK_LIMIT)
        for start in range(0, x.shape[0], step):
            out.append(model(x[start : start + step].contiguous()))
        return torch.cat(out, dim=0)

    context = model.receptive_field
    for start in range(0, x.shape[0], CHUNK):
        low = max(0, start - context)
        chunk = x[low : start + CHUNK].contiguous()
        rendered = model(chunk.permute(1, 2, 0)).permute(2, 0, 1)
        out.append(rendered[start - low :])
    return torch.cat(out, dim=0)


@torch.no_grad()
def _prewarm(model, channels: int, samples: int, device, recurrent: bool) -> None:
    """Settles a recurrent model on silence, as a host does after loading it.

    Without this the opening samples are a startup transient that says nothing
    about model quality. Feed-forward models need no equivalent: their left
    zero padding already is the settled silent state, exactly.
    """
    if not recurrent or samples <= 0:
        return
    silence = torch.zeros(samples, 1, channels, device=device)
    _render(model, silence, recurrent)


def run(
    experiment,
    checkpoint: str = "best",
    audio: Optional[str] = None,
    split: str = "test",
) -> Dict[str, Any]:
    config = experiment.config
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(experiment.dataset_dir / "manifest.json") as handle:
        manifest = json.load(handle)
    channels = manifest["input_channels"]

    model = models.build(config.model, input_size=channels).to(device)
    recurrent = hasattr(model, "detach_hidden")

    path = (
        experiment.best_checkpoint if checkpoint == "best" else experiment.last_checkpoint
    )
    if not path.is_file():
        raise RuntimeError(f"no {checkpoint} checkpoint in {experiment.checkpoint_dir}")
    state = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()

    x_path = experiment.dataset_dir / f"x_{split}.npy"
    y_path = experiment.dataset_dir / f"y_{split}.npy"
    if not x_path.is_file():
        raise RuntimeError(f"no '{split}' split; re-run prepare with a csv defining one")

    x = torch.from_numpy(np.load(x_path)).to(device).unsqueeze(1)
    y = torch.from_numpy(np.load(y_path)).to(device).unsqueeze(1)

    if recurrent:
        model.reset_hidden()
        _prewarm(model, channels, config.samplerate, device, recurrent)

    predicted = _render(model, x, recurrent)

    raw_esr = esr(predicted, y)
    raw_dc = dc_error(predicted, y)

    # The same quantity the training loss sees, for continuity with the logs.
    criterion = losses.build(config.model, samplerate=config.samplerate).to(device)
    total, terms = criterion.compute(predicted, y)

    pre_filt = config.model.get("pre_filt")
    pre_esr = float("nan")
    if pre_filt and pre_filt != "none":
        from .losses import PreEmphasis

        emphasis = PreEmphasis(pre_filt, config.samplerate).to(device)
        pre_esr = esr(*emphasis(predicted, y))

    results = {
        "split": split,
        "checkpoint": checkpoint,
        "samples": int(x.shape[0]),
        "seconds": round(x.shape[0] / config.samplerate, 2),
        "esr": raw_esr,
        "esr_pre_emphasised": pre_esr,
        "dc": raw_dc,
        "snr_db": snr_db(raw_esr),
        "training_loss": float(total),
        "training_loss_terms": {k: float(v) for k, v in terms.items()},
        "epoch": int(state.get("epoch", -1)) + 1,
    }

    LOGGER.info("Evaluated %s split (%.2f s, %s checkpoint)", split, results["seconds"], checkpoint)
    LOGGER.info("  ESR            %.6f   (SNR %.2f dB)", raw_esr, results["snr_db"])
    if pre_filt and pre_filt != "none":
        LOGGER.info("  ESR pre-emph   %.6f   (filter '%s')", pre_esr, pre_filt)
    LOGGER.info("  DC             %.6f", raw_dc)
    LOGGER.info("  training loss  %.6f", results["training_loss"])

    out_path = experiment.log_dir / f"evaluation_{split}_{checkpoint}.json"
    with open(out_path, "w") as handle:
        json.dump(results, handle, indent=2)

    return results
