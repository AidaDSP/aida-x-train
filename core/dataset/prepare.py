#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Phase: prepare - turn recordings into a dataset ready for training.

Steps, in order:

  1. load each (input, target) pair and resample to the model's rate
  2. align them in time, using the blip at the start of the recording
  3. optionally normalise
  4. split into train / validation / test
  5. build the conditioning channels for parametric models
  6. save tensors plus a manifest describing what was done

The split comes from region markers in a csv file when one is given, so that
it is explicit and reproducible, rather than a ratio applied to whatever order
the recordings happen to be in.

Copyright (c) 2025 Aida DSP (Massimo Pennazio)
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

LOGGER = logging.getLogger("core")

SPLITS = ("train", "val", "test")

# Fractions used when the config does not provide region markers.
DEFAULT_SPLIT = {"train": 0.8, "val": 0.1, "test": 0.1}


class PrepareError(RuntimeError):
    pass


def _load_audio(path: Path, samplerate: int) -> Tuple[np.ndarray, int]:
    """Loads a recording at the requested rate, also reporting its native rate.

    The native rate is needed to interpret region bounds, which are sample
    indices measured before any resampling.
    """
    import librosa

    data, rate = librosa.load(str(path), sr=None, mono=True)
    if rate != samplerate:
        LOGGER.info("  resampling %s from %d to %d Hz", path.name, rate, samplerate)
        data = librosa.resample(data, orig_sr=rate, target_sr=samplerate)
    return data.astype(np.float32), int(rate)


def find_blip(signal: np.ndarray, samplerate: int = 48000) -> int:
    """Finds the alignment transient at the start of a recording.

    The convention is a short silence, then a blip. The threshold is taken
    from the noise floor of that silence so it adapts to the recording level.
    """
    noise_window = slice(int(0.08 * samplerate), int(0.2 * samplerate))
    scan_window = slice(int(0.2 * samplerate), int(1.0 * samplerate))

    if len(signal) <= scan_window.stop:
        raise PrepareError(
            "recording is too short to contain an alignment blip "
            f"({len(signal)} samples, need more than {scan_window.stop})"
        )

    background = np.max(np.abs(signal[noise_window]))
    threshold = max(background + 0.01, 1.01 * background)

    found = np.where(np.abs(signal[scan_window]) > threshold)[0]
    if found.size == 0:
        raise PrepareError(
            "no alignment blip found; pass align=false in the config if the "
            "recordings are already aligned"
        )
    return int(found[0]) + scan_window.start


def _refine_delay(
    input_signal: np.ndarray,
    target_signal: np.ndarray,
    coarse: int,
    samplerate: int,
    radius_seconds: float = 0.02,
) -> int:
    """Refines a delay estimate by cross-correlating real musical content.

    Threshold crossing alone is not accurate enough: the blip reaches the
    threshold after a different part of its rise in each signal, because the
    device under test changes the attack. The resulting bias is tens of
    samples and its sign matters enormously. If it overshoots, the target ends
    up *leading* the input, and no causal model can fit a target that
    anticipates its input - training then converges to roughly the
    predict-nothing solution.

    Correlating a long stretch of programme material rather than the blip
    alone measures the delay that actually matters: the one that best lines up
    the signal the model has to reproduce.
    """
    from scipy.signal import correlate

    window = min(int(10.0 * samplerate), len(input_signal) // 4)
    start = max(find_blip(input_signal, samplerate) + samplerate, len(input_signal) // 8)
    radius = max(64, int(radius_seconds * samplerate))

    low, high = start + coarse - radius, start + coarse + window + radius
    if window <= 0 or low < 0 or high > len(target_signal):
        LOGGER.warning("  not enough signal to refine the delay; using %d", coarse)
        return coarse

    reference = input_signal[start : start + window]
    correlation = correlate(
        target_signal[low:high], reference, mode="valid", method="fft"
    )
    return coarse + int(correlation.argmax()) - radius


def align(
    input_signal: np.ndarray,
    target_signal: np.ndarray,
    samplerate: int = 48000,
    offset: int = 0,
) -> np.ndarray:
    """Shifts the target so that it lines up with the input.

    Latency through the device under test means the target lags the input by
    an unknown amount; left uncorrected the model would have to learn a pure
    delay, which it cannot do beyond its receptive field.
    """
    coarse = find_blip(target_signal, samplerate) - find_blip(input_signal, samplerate)
    delay = _refine_delay(input_signal, target_signal, coarse, samplerate)

    if delay != coarse:
        LOGGER.info(
            "  delay %d samples (%.2f ms), refined from %d by cross-correlation",
            delay,
            1000.0 * delay / samplerate,
            coarse,
        )
    else:
        LOGGER.info("  delay %d samples (%.2f ms)", delay, 1000.0 * delay / samplerate)

    delay -= offset

    if delay < 0:
        # The target cannot genuinely precede the input: a real device is
        # causal. A negative estimate means the alignment is wrong, and
        # shifting by it would ask the model to predict the future.
        raise PrepareError(
            f"estimated delay is negative ({delay} samples), which would make "
            "the target precede the input; check that the recordings are a "
            "matching pair and that both contain the alignment blip"
        )

    if delay == 0:
        return target_signal

    shifted = target_signal[delay : delay + len(input_signal)]
    return np.concatenate(
        [shifted, np.zeros(len(input_signal) - len(shifted), np.float32)]
    )


# Region colours used by the published datasets, for files whose region names
# are descriptive ('solo', 'volramp', ...) rather than split names.
_SPLIT_COLOURS = {"FF0000": "train", "0000FF": "val", "00FF00": "test"}


def _split_from_name(name: str) -> Optional[str]:
    """Maps a region name onto a split, or None if it is not a split marker.

    The conventions in the published region files are:

    - a trailing underscore disables a region ('train_', 'nam_test+val_').
      These are spares, kept in the file but excluded from training.
    - a name mentioning both validation and test ('nam_val+test' or
      'nam_test+val', in either order) marks one region to be divided
      between the two.
    - otherwise the name is matched on 'train', 'val' or 'test'.
    - everything else ('samplerate', 'noise', 'blips', 'end', bare numbers)
      is annotation and belongs to no split.
    """
    name = name.strip().lower()
    if not name or name.endswith("_"):
        return None
    if "val" in name and "test" in name:
        return "val+test"
    for split in ("train", "val", "test"):
        if split in name:
            return split
    return None


def _regions_from_csv(
    path: Path, samplerate: int, original_samplerate: int
) -> Dict[str, List[Tuple[int, int]]]:
    """Reads region markers in Reaper's exported csv format.

    Bounds are sample indices, so they only mean something together with the
    rate they were measured at. A region named 'samplerate' carries that rate
    as its end offset; without one we assume the recording's own rate. Bounds
    are then rescaled to the rate being trained at, which is what lets a 48 kHz
    capture be trained at 44.1 kHz.

    Two naming conventions are supported. Region names are tried first; files
    that instead carry descriptive names fall back to the region colour, where
    red is training, blue validation and green test.
    """
    import csv

    rows = []
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        next(reader, None)  # header
        for row in reader:
            if len(row) >= 4 and row[2].strip().isdigit():
                rows.append(row)

    reference = None
    for row in rows:
        if row[1].strip().lower() == "samplerate":
            reference = int(row[3])
            break
    if reference is None:
        reference = original_samplerate
        LOGGER.warning(
            "  %s declares no reference samplerate; assuming the recording's %d Hz",
            path.name,
            reference,
        )

    scale = float(samplerate) / float(reference)
    if abs(scale - 1.0) > 1e-9:
        LOGGER.info(
            "  rescaling region bounds from %d to %d Hz", reference, samplerate
        )

    regions: Dict[str, List[Tuple[int, int]]] = {name: [] for name in SPLITS}

    def add(split: str, start: int, end: int) -> None:
        start, end = int(start * scale), int(end * scale)
        if split == "val+test":
            middle = (start + end) // 2
            regions["val"].append((start, middle))
            regions["test"].append((middle, end))
        else:
            regions[split].append((start, end))

    for row in rows:
        split = _split_from_name(row[1])
        if split:
            add(split, int(row[2]), int(row[3]))

    source = "region names"
    if not any(regions.values()):
        for row in rows:
            colour = row[5].strip().upper() if len(row) > 5 else ""
            if colour in _SPLIT_COLOURS:
                add(_SPLIT_COLOURS[colour], int(row[2]), int(row[3]))
        source = "region colours"

    if not any(regions.values()):
        raise PrepareError(
            f"{path} has no regions named train/val/test and none coloured "
            "red/blue/green, so it does not define a split"
        )

    LOGGER.info(
        "  split taken from %s: %s",
        source,
        ", ".join(f"{k} {len(v)} region(s)" for k, v in regions.items() if v),
    )
    return regions


def _slice_regions(
    signal: np.ndarray, regions: List[Tuple[int, int]]
) -> np.ndarray:
    if not regions:
        return np.zeros(0, np.float32)
    return np.concatenate([signal[start:end] for start, end in regions])


def _split_by_fraction(length: int) -> Dict[str, List[Tuple[int, int]]]:
    train_end = int(length * DEFAULT_SPLIT["train"])
    val_end = train_end + int(length * DEFAULT_SPLIT["val"])
    return {
        "train": [(0, train_end)],
        "val": [(train_end, val_end)],
        "test": [(val_end, length)],
    }


def run(experiment, force: bool = False) -> Dict[str, Any]:
    config = experiment.config
    samplerate = config.samplerate
    normalize = bool(config.model.get("normalization", False))
    do_align = bool(config.model.get("align", True))
    # Nudges the estimated delay, for checking alignment sensitivity. Positive
    # values shift the target less, leaving it lagging the input further.
    align_offset = int(config.model.get("align_offset", 0))

    manifest_path = experiment.dataset_dir / "manifest.json"
    if manifest_path.is_file() and not force:
        LOGGER.info("Dataset already prepared; use --force to rebuild")
        with open(manifest_path) as handle:
            return json.load(handle)

    param_names = config.params.param_names
    columns: Dict[str, List[np.ndarray]] = {name: [] for name in SPLITS}
    targets: Dict[str, List[np.ndarray]] = {name: [] for name in SPLITS}
    # Length of each contiguous piece of audio, in the order they are
    # concatenated. Training uses this so that no segment straddles a join
    # between two regions: across such a join the target depends on input the
    # model never saw, which under high gain can be a whole decaying note.
    pieces: Dict[str, List[int]] = {name: [] for name in SPLITS}

    for index, entry in enumerate(config.params.datasets):
        input_path, target_path = Path(entry.input), Path(entry.target)
        for path in (input_path, target_path):
            if not path.is_file():
                raise PrepareError(f"params.datasets[{index}]: {path} not found")

        LOGGER.info("[%d/%d] %s", index + 1, len(config.params.datasets), target_path.name)
        input_signal, original_rate = _load_audio(input_path, samplerate)
        target_signal, _ = _load_audio(target_path, samplerate)

        if do_align:
            target_signal = align(
                input_signal, target_signal, samplerate, offset=align_offset
            )

        length = min(len(input_signal), len(target_signal))
        input_signal, target_signal = input_signal[:length], target_signal[:length]

        if normalize:
            peak = float(np.max(np.abs(input_signal))) or 1.0
            input_signal = input_signal / peak
            target_signal = target_signal / peak

        if config.params.csv:
            regions = _regions_from_csv(
                Path(config.params.csv), samplerate, original_rate
            )
        else:
            regions = _split_by_fraction(length)

        for split in SPLITS:
            for start, end in regions[split]:
                x = input_signal[start:end]
                y = target_signal[start:end]
                if x.size == 0:
                    continue

                # Conditioning channels: the parameter values the recording
                # was captured at, held constant for its whole duration.
                channels = [x]
                for name in param_names:
                    channels.append(np.full_like(x, float(entry.params[name])))

                columns[split].append(np.stack(channels, axis=-1))
                targets[split].append(y[:, None])
                pieces[split].append(int(x.size))

    summary: Dict[str, Any] = {
        "samplerate": samplerate,
        "input_channels": 1 + len(param_names),
        "param_names": param_names,
        "aligned": do_align,
        "normalized": normalize,
        "split_source": "csv" if config.params.csv else "fraction",
        "splits": {},
        "pieces": {},
    }

    for split in SPLITS:
        if not columns[split]:
            LOGGER.warning("split '%s' is empty", split)
            summary["splits"][split] = 0
            continue

        x = np.concatenate(columns[split], axis=0)
        y = np.concatenate(targets[split], axis=0)
        np.save(experiment.dataset_dir / f"x_{split}.npy", x)
        np.save(experiment.dataset_dir / f"y_{split}.npy", y)

        seconds = len(x) / samplerate
        summary["splits"][split] = len(x)
        summary["pieces"][split] = pieces[split]
        shortest = min(pieces[split]) / samplerate
        LOGGER.info(
            "  %-5s %9d samples (%6.1f s) in %d piece(s), shortest %.2f s",
            split,
            len(x),
            seconds,
            len(pieces[split]),
            shortest,
        )

    if summary["splits"].get("train", 0) == 0:
        raise PrepareError("the train split is empty; check the csv regions")

    with open(manifest_path, "w") as handle:
        json.dump(summary, handle, indent=2)

    return summary
