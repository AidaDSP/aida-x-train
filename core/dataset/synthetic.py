#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Synthetic EI dataset generation.

Produces Edge Impulse Data Acquisition CBOR or JSON files with N parameter axes
(N <= 2, matching the practical limit of real captures — more parameters
mean a Cartesian explosion of recording sessions that most builders
cannot fulfil).

The excitation signal features logarithmic sweeps modulated by an exponential/power
growth curve, engineered to systematically probe amplifier edge-of-breakup
non-linearities across dynamic ranges and frequencies. This approach is inspired
by Oleg Kapitonov's tubeAmp-Designer project (https://github.com/olegkapitonov/tubeAmp-Designer.git).

Sensor axis layout matches the fixed 4-sensor schema:
    [input_audio, param_0, param_1, target_audio]
Unused parameter channels are zero-padded.

Copyright (c) 2026 Aida DSP (Massimo Pennazio)
SPDX-License-Identifier: MIT
"""

import itertools
import json
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

try:
    import cbor2
except ImportError:
    cbor2 = None

# Practical upper limit: 2 params → 5×5 = 25 combinations.
# 3 params → 125 combinations, recording sessions become impractical.
MAX_PARAMS = 2
FIXED_EI_SENSORS = [
    {"name": "input_audio", "units": "wav"},
    {"name": "param_0",     "units": "knob"},
    {"name": "param_1",     "units": "knob"},
    {"name": "target_audio", "units": "wav"},
]

# Default parameter grid: 5 evenly-spaced values skipping 0.0 (mute/noise).
DEFAULT_PARAM_STEPS = [0.1, 0.3, 0.5, 0.8, 1.0]


def _build_payload(
    param_values: List[float],
    duration_sec: float,
    sr: int,
) -> dict:
    """Build one EI Data Acquisition payload conforming to fixed 4-sensor schema.

    param_values: list of up to MAX_PARAMS normalised parameter values in [0, 1].
    """
    n = int(round(duration_sec * sr))
    t = np.arange(n) / sr

    # Dry input: logarithmic sine sweep modulated by an exponential/quadratic amplitude
    # envelope, engineered to stimulate the edge of breakup across frequencies and levels.
    silence_samples = int(0.05 * sr)  # 50 ms leading silence
    sweep_samples = n - silence_samples
    if sweep_samples > 0:
        t_sweep = np.linspace(0, sweep_samples / sr, sweep_samples, endpoint=False)
        f0, f1 = 40.0, min(12000.0, sr / 2.0 - 500.0)
        beta = (sweep_samples / sr) / np.log(f1 / f0)
        phi = 2 * np.pi * beta * f0 * (np.power(f1 / f0, t_sweep / (sweep_samples / sr)) - 1.0)
        raw_sweep = np.sin(phi)
        amp_env = (np.arange(sweep_samples) / max(1, sweep_samples - 1)) ** 2
        drive = np.zeros(n, dtype=np.float32)
        drive[silence_samples:] = (
            raw_sweep * amp_env * 0.7 + np.random.normal(0, 0.01, sweep_samples)
        ).astype(np.float32)
    else:
        drive = np.zeros(n, dtype=np.float32)

    # Target: tanh non-linearity scaled by each param in sequence.
    gain_factor = 1.0 + param_values[0] * 5.0 if param_values else 1.0
    amp_scale = float(np.prod(param_values[1:])) if len(param_values) > 1 else 1.0

    delay = 137  # samples — simulates a small amp propagation delay
    processed = np.tanh(drive * gain_factor)
    tgt = np.zeros_like(drive)
    tgt[delay:] = (processed[:-delay] * amp_scale).astype(np.float32)

    # Fixed 4-sensor layout: [input_audio, param_0, param_1, target_audio]
    p0 = param_values[0] if len(param_values) > 0 else 0.0
    p1 = param_values[1] if len(param_values) > 1 else 0.0

    cols = [
        drive.astype(np.float32),
        np.full(n, p0, dtype=np.float32),
        np.full(n, p1, dtype=np.float32),
        tgt.astype(np.float32),
    ]

    return {
        "protected": {"ver": "v1", "alg": "HS256", "iat": int(time.time())},
        "signature": "0" * 64,
        "payload": {
            "device_name": "AIDA-X_SYNTH",
            "device_type": "AIDA-X_TRAINER",
            "interval_ms": 1000.0 / sr,
            "sensors": FIXED_EI_SENSORS,
            "values": np.column_stack(cols).tolist(),
        },
    }


def generate_ei_dataset(
    out_dir: str,
    num_params: int = 1,
    param_steps: Optional[List[float]] = None,
    train_duration_sec: float = 3.0,
    test_duration_sec: float = 1.0,
    segment_ms: float = 500.0,
    sr: int = 48000,
    fmt: str = "cbor",
) -> List[Tuple[Path, str]]:
    """Generate a synthetic Edge Impulse dataset as pre-windowed CBOR or JSON files.

    Args:
        out_dir:            Directory to write files into.
        num_params:         Number of active parameter axes (1 or 2; max MAX_PARAMS).
        param_steps:        Grid values for every param. Defaults to DEFAULT_PARAM_STEPS.
        train_duration_sec: Total duration of training audio per combination.
        test_duration_sec:  Total duration of test audio per combination.
        segment_ms:         Length of each pre-windowed chunk in ms (default: 500 ms).
        sr:                 Sample rate in Hz.
        fmt:                Output format ("cbor" or "json").

    Returns:
        List of (path, category) tuples for the files written.
    """
    if num_params < 1 or num_params > MAX_PARAMS:
        raise ValueError(
            f"num_params must be between 1 and {MAX_PARAMS}, got {num_params}"
        )

    if fmt == "cbor" and cbor2 is None:
        fmt = "json"

    if param_steps is None:
        param_steps = DEFAULT_PARAM_STEPS

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    combos = list(itertools.product(param_steps, repeat=num_params))
    chunk_sec = segment_ms / 1000.0

    written = []
    for i, combo in enumerate(combos):
        name_parts = "_".join(f"p{idx}_{v:.2f}" for idx, v in enumerate(combo))

        for category, total_sec in (
            ("training", train_duration_sec),
            ("testing", test_duration_sec),
        ):
            n_chunks = max(1, int(round(total_sec / chunk_sec)))
            for ch_idx in range(n_chunks):
                payload = _build_payload(list(combo), chunk_sec, sr)
                ext = "cbor" if fmt == "cbor" else "json"
                fname = f"synth_{name_parts}_{category}_{ch_idx:03d}.{ext}"
                fpath = out_path / fname
                if fmt == "cbor":
                    with open(fpath, "wb") as f:
                        f.write(cbor2.dumps(payload))
                else:
                    with open(fpath, "w") as f:
                        json.dump(payload, f)
                written.append((fpath, category))

    print(
        f"Synthetic dataset: {num_params} active param(s), "
        f"{len(combos)} combinations → {len(written)} pre-windowed {fmt.upper()} files in {out_dir}"
    )
    return written
