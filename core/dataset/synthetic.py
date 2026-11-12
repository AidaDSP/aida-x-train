#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Synthetic EI dataset generation.

Produces Edge Impulse Data Acquisition JSON files with N parameter axes
(N <= 2, matching the practical limit of real captures — more parameters
mean a Cartesian explosion of recording sessions that most builders
cannot fulfil).

The excitation signal features logarithmic sweeps modulated by an exponential/power
growth curve, engineered to systematically probe amplifier edge-of-breakup
non-linearities across dynamic ranges and frequencies. This approach is inspired
by Oleg Kapitonov's tubeAmp-Designer project (https://github.com/olegkapitonov/tubeAmp-Designer.git).

Sensor axis layout for N params:
    [input_audio, param_1, ..., param_N, target_audio]

Copyright (c) 2025 Aida DSP (Massimo Pennazio)
SPDX-License-Identifier: MIT
"""

import itertools
import json
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

# Practical upper limit: 2 params → 5×5 = 25 combinations.
# 3 params → 125 combinations, recording sessions become impractical.
MAX_PARAMS = 2

# Default parameter grid: 5 evenly-spaced values skipping 0.0 (mute/noise).
DEFAULT_PARAM_STEPS = [0.1, 0.3, 0.5, 0.8, 1.0]


def _build_payload(
    param_values: List[float],
    param_names: List[str],
    duration_sec: float,
    sr: int,
) -> dict:
    """Build one EI Data Acquisition JSON payload.

    param_values: list of N normalised parameter values in [0, 1].
    param_names:  list of N axis names, e.g. ["param_vol", "param_gain"].
    """
    n = int(duration_sec * sr)
    t = np.arange(n) / sr

    # Dry input: logarithmic sine sweep modulated by an exponential/quadratic amplitude
    # envelope, engineered to stimulate the edge of breakup across frequencies and levels.
    # Inspired by Oleg Kapitonov's tubeAmp-Designer (https://github.com/olegkapitonov/tubeAmp-Designer.git).
    silence_samples = int(0.05 * sr)  # 50 ms leading silence
    sweep_samples = n - silence_samples
    if sweep_samples > 0:
        t_sweep = np.linspace(0, sweep_samples / sr, sweep_samples, endpoint=False)
        f0, f1 = 40.0, min(12000.0, sr / 2.0 - 500.0)
        beta = (sweep_samples / sr) / np.log(f1 / f0)
        phi = 2 * np.pi * beta * f0 * (np.power(f1 / f0, t_sweep / (sweep_samples / sr)) - 1.0)
        raw_sweep = np.sin(phi)
        # Quadratic/exponential amplitude envelope (i / (N - 1))^2 to probe edge of breakup
        amp_env = (np.arange(sweep_samples) / max(1, sweep_samples - 1)) ** 2
        drive = np.zeros(n, dtype=np.float32)
        drive[silence_samples:] = (
            raw_sweep * amp_env * 0.7 + np.random.normal(0, 0.01, sweep_samples)
        ).astype(np.float32)
    else:
        drive = np.zeros(n, dtype=np.float32)

    # Target: tanh non-linearity scaled by each param in sequence.
    # First param drives gain, remaining params scale amplitude.
    gain_factor = 1.0 + param_values[0] * 5.0 if param_values else 1.0
    amp_scale = float(np.prod(param_values[1:])) if len(param_values) > 1 else 1.0

    delay = 137  # samples — simulates a small amp propagation delay
    processed = np.tanh(drive * gain_factor)
    tgt = np.zeros_like(drive)
    tgt[delay:] = (processed[:-delay] * amp_scale).astype(np.float32)

    # Build columns: [input_audio, param_1, ..., param_N, target_audio]
    cols = [drive]
    for v in param_values:
        cols.append(np.full(n, v, dtype=np.float32))
    cols.append(tgt)

    sensors = [{"name": "input_audio", "units": "wav"}]
    for name in param_names:
        sensors.append({"name": name, "units": "scalar"})
    sensors.append({"name": "target_audio", "units": "wav"})

    return {
        "protected": {"ver": "v1", "alg": "HS256", "iat": int(time.time())},
        "signature": "0" * 64,
        "payload": {
            "device_name": "AIDA-X_SYNTH",
            "device_type": "AIDA-X_TRAINER",
            "interval_ms": 1000.0 / sr,
            "sensors": sensors,
            "values": np.column_stack(cols).tolist(),
        },
    }


def generate_ei_dataset(
    out_dir: str,
    num_params: int = 2,
    param_names: Optional[List[str]] = None,
    param_steps: Optional[List[float]] = None,
    train_duration_sec: float = 5.0,
    test_duration_sec: float = 1.0,
    sr: int = 48000,
) -> List[Tuple[Path, str]]:
    """Generate a synthetic Edge Impulse dataset as JSON files.

    Args:
        out_dir:            Directory to write JSON files into.
        num_params:         Number of parameter axes (1 or 2; max MAX_PARAMS).
        param_names:        Axis names, e.g. ["param_vol", "param_gain"].
                            Defaults to ["param_1", ..., "param_N"].
        param_steps:        Grid values for every param. Defaults to
                            DEFAULT_PARAM_STEPS.
        train_duration_sec: Duration of each training sample.
        test_duration_sec:  Duration of each test sample.
        sr:                 Sample rate in Hz.

    Returns:
        List of (path, category) tuples for the files written.
    """
    if num_params < 1 or num_params > MAX_PARAMS:
        raise ValueError(
            f"num_params must be between 1 and {MAX_PARAMS}, got {num_params}"
        )

    if param_names is None:
        param_names = [f"param_{i+1}" for i in range(num_params)]
    if len(param_names) != num_params:
        raise ValueError("len(param_names) must equal num_params")

    if param_steps is None:
        param_steps = DEFAULT_PARAM_STEPS

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Cartesian product of parameter grid.
    combos = list(itertools.product(param_steps, repeat=num_params))

    written = []
    for i, combo in enumerate(combos):
        # EI pre-flight needs ≥2 distinct numeric labels; use combo index.
        label = str(i)
        name_parts = "_".join(
            f"{n}_{v}" for n, v in zip(param_names, combo)
        )

        for category, duration in (
            ("training", train_duration_sec),
            ("testing", test_duration_sec),
        ):
            payload = _build_payload(list(combo), param_names, duration, sr)
            fname = f"synth_{name_parts}_{category}.json"
            fpath = out_path / fname
            with open(fpath, "w") as f:
                json.dump(payload, f)
            written.append((fpath, category))
            print(f"  wrote {fname}")

    print(
        f"Synthetic dataset: {num_params} param(s), "
        f"{len(combos)} combinations → {len(written)} files in {out_dir}"
    )
    return written
