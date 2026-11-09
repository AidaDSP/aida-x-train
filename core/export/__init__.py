#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase: export - write an RTNeural-compatible .aidax / .json model file.

The weight layout for RTNeural is documented in:
  RTNeural-Workspace/neural/Automated-GuitarAmpModelling/modelToRTNeural.py

LSTM weights from PyTorch state_dict:
  rec.weight_ih_l{n}  shape (4*H, I)  – input  kernel,  gate order i,f,g,o
  rec.weight_hh_l{n}  shape (4*H, H)  – hidden kernel,  same gate order
  rec.bias_ih_l{n}    shape (4*H,)
  rec.bias_hh_l{n}    shape (4*H,)
RTNeural expects: [W^T, U^T, bias_ih + bias_hh]  (transposed, biases summed)

GRU weights from PyTorch state_dict:
  rec.weight_ih_l{n}  shape (3*H, I)  – gate order r,z,n
  rec.weight_hh_l{n}  shape (3*H, H)
  rec.bias_ih_l{n}    shape (3*H,)
  rec.bias_hh_l{n}    shape (3*H,)
RTNeural expects gate order z,r,n so we permute [H:2H, 0:H, 2H:] on all rows.

Dense layer:
  lin.weight  shape (1, H)
  lin.bias    shape (1,)
RTNeural expects [weight.reshape(H,1), bias]

Copyright (c) 2025 Aida DSP (Massimo Pennazio)
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from ..experiment import Experiment
from ..models import build as build_model, deployability

LOGGER = logging.getLogger("core")


class ExportError(RuntimeError):
    pass


def _to_list(obj: Any) -> Any:
    """Recursively convert numpy arrays / tensors to plain Python lists."""
    if isinstance(obj, (np.ndarray, torch.Tensor)):
        return obj.tolist()
    if isinstance(obj, list):
        return [_to_list(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _to_list(v) for k, v in obj.items()}
    return obj


def _lstm_layer(state: Dict[str, torch.Tensor], n: int, hidden_size: int) -> Dict:
    W = state[f"rec.weight_ih_l{n}"].cpu().numpy()   # (4H, I)
    U = state[f"rec.weight_hh_l{n}"].cpu().numpy()   # (4H, H)
    b_ih = state[f"rec.bias_ih_l{n}"].cpu().numpy()  # (4H,)
    b_hh = state[f"rec.bias_hh_l{n}"].cpu().numpy()  # (4H,)
    return {
        "type": "lstm",
        "activation": "",
        "shape": [None, None, hidden_size],
        "weights": [W.T, U.T, b_ih + b_hh],
    }


def _gru_layer(state: Dict[str, torch.Tensor], n: int, hidden_size: int) -> Dict:
    W = state[f"rec.weight_ih_l{n}"].cpu().numpy().T   # (I, 3H)
    U = state[f"rec.weight_hh_l{n}"].cpu().numpy().T   # (H, 3H)
    b_ih = state[f"rec.bias_ih_l{n}"].cpu().numpy()    # (3H,)
    b_hh = state[f"rec.bias_hh_l{n}"].cpu().numpy()    # (3H,)
    H = hidden_size

    def _permute_rows(mat: np.ndarray) -> np.ndarray:
        # PyTorch gate order r,z,n  →  RTNeural gate order z,r,n
        return np.concatenate([mat[:, H:2*H], mat[:, :H], mat[:, 2*H:]], axis=1)

    def _permute_bias(b: np.ndarray) -> np.ndarray:
        return np.concatenate([b[H:2*H], b[:H], b[2*H:]])

    B = np.stack([_permute_bias(b_ih), _permute_bias(b_hh)])  # (2, 3H)
    return {
        "type": "gru",
        "activation": "",
        "shape": [None, None, hidden_size],
        "weights": [_permute_rows(W), _permute_rows(U), B],
    }


def _build_model_dict(
    state: Dict[str, torch.Tensor],
    unit_type: str,
    input_size: int,
    hidden_size: int,
    num_layers: int,
    skip: int,
) -> Dict:
    layers: List[Dict] = []

    for n in range(num_layers):
        if unit_type == "LSTM":
            layers.append(_lstm_layer(state, n, hidden_size))
        elif unit_type == "GRU":
            layers.append(_gru_layer(state, n, hidden_size))
        else:
            raise ExportError(f"unsupported unit_type: {unit_type!r}")

    lin_w = state["lin.weight"].cpu().numpy()   # (1, H)  or  (out, H)
    lin_b = state["lin.bias"].cpu().numpy() if "lin.bias" in state else np.zeros(1)
    out_size = lin_w.shape[0]
    layers.append({
        "type": "dense",
        "activation": "",
        "shape": [None, None, out_size],
        "weights": [lin_w.reshape(hidden_size, out_size), lin_b],
    })

    model_dict: Dict[str, Any] = {
        "in_shape": [None, None, input_size],
        "layers": layers,
    }
    if skip > 0:
        model_dict["in_skip"] = skip

    return model_dict


def run(
    experiment: Experiment,
    allow_undeployable: bool = False,
    settle_samples: int = 48000,
) -> Dict[str, Any]:
    config = experiment.config
    mc = config.model  # plain dict from config.json model_config block

    # --- deployability check -------------------------------------------
    model = build_model(mc, input_size=int(mc.get("input_size", 1)))
    deployable, reasons = deployability(model)
    if not deployable:
        msg = "model is not deployable: " + "; ".join(reasons)
        if allow_undeployable:
            LOGGER.warning("%s (--allow-undeployable set, continuing)", msg)
        else:
            raise ExportError(msg)

    # --- load best checkpoint ------------------------------------------
    ckpt_path = experiment.best_checkpoint
    if not ckpt_path.is_file():
        raise ExportError(f"no best checkpoint found at {ckpt_path}")

    LOGGER.info("Loading checkpoint: %s", ckpt_path)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt["model"]

    unit_type   = str(mc.get("unit_type", "LSTM")).upper()
    hidden_size = int(mc.get("hidden_size", 12))
    num_layers  = int(mc.get("num_layers", 1))
    skip        = int(mc.get("skip_con", 0))
    input_size  = int(mc.get("input_size", 1))

    model_dict = _build_model_dict(state, unit_type, input_size, hidden_size, num_layers, skip)
    model_dict = _to_list(model_dict)

    # --- write artifact ------------------------------------------------
    artifact_dir = experiment.artifact_dir
    artifact_dir.mkdir(parents=True, exist_ok=True)
    out_path = artifact_dir / "model.aidax"
    with open(out_path, "w") as f:
        json.dump(model_dict, f, indent=4)
    LOGGER.info("Exported model to %s", out_path)

    return {"artifact": str(out_path)}
