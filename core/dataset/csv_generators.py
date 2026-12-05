#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate Reaper-compatible region marker CSV files for standard amplifier datasets.

Supports:
  - aidax: AIDA-X reference capture (input.wav, ~5m 02s @ 48kHz)
  - nam_v1: NAM v1 / v1_1_1 (v1_1_1.wav, ~2m 59s @ 48kHz)
  - nam_v2: NAM v2_0_0 (v2_0_0.wav, ~3m 11s @ 48kHz)
  - nam_v3: NAM v3_0_0 (input.wav in modern NAM, ~3m 10s @ 48kHz)

SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Union

CSV_HEADER = ["#", "Name", "Start", "End", "Length", "Color"]

DATASET_DEFINITIONS: Dict[str, List[List[str]]] = {
    "aidax": [
        ["R1", "samplerate", "0", "48000", "48000", "FFFF00"],
        ["R2", "noise", "0", "6000", "6000", "FFFF00"],
        ["R3", "blips", "12000", "36000", "24000", "FFFF00"],
        ["R4", "nam_train", "50000", "8160000", "8110000", "FF0000"],
        ["R5", "nam_val+test", "8160000", "8592000", "432000", "00FFFF"],
        ["R6", "_train", "8592000", "14523000", "5931000", "FF0000"],
        ["R7", "end", "14523000", "14523032", "32", "FFFF00"],
    ],
    "nam_v1": [
        ["R1", "samplerate", "0", "48000", "48000", "FFFF00"],
        ["R2", "noise", "0", "6000", "6000", "FFFF00"],
        ["R3", "blips", "12000", "36000", "24000", "FFFF00"],
        ["R4", "nam_train", "50000", "8160000", "8110000", "FF0000"],
        ["R5", "nam_val+test", "8160000", "8592000", "432000", "00FFFF"],
        ["R6", "end", "8592000", "8592032", "32", "FFFF00"],
    ],
    "nam_v2": [
        ["R1", "samplerate", "0", "48000", "48000", "FFFF00"],
        ["R2", "noise", "12000", "18000", "6000", "FFFF00"],
        ["R3", "blips", "24000", "72000", "48000", "FFFF00"],
        ["R4", "nam_train", "90000", "8208000", "8118000", "FF0000"],
        ["R5", "nam_val+test", "8208000", "8640000", "432000", "00FFFF"],
        ["R6", "nam_val_", "8640000", "9072000", "432000", "FFFF00"],
        ["R7", "blips_", "9096000", "9144000", "48000", "FFFF00"],
        ["R8", "end", "9168000", "9168032", "32", "FFFF00"],
    ],
    "nam_v3": [
        ["R1", "samplerate", "0", "48000", "48000", "FFFF00"],
        ["R2", "nam_val+test", "0", "432000", "432000", "00FFFF"],
        ["R3", "blips", "480000", "576000", "96000", "FFFF00"],
        ["R4", "noise", "492000", "498000", "6000", "FFFF00"],
        ["R5", "nam_train", "768000", "8664000", "7896000", "FF0000"],
        ["R6", "nam_val_", "8688000", "9120000", "432000", "FFFF00"],
        ["R7", "end", "9120000", "9120032", "32", "FFFF00"],
    ],
}


def write_csv(path: Union[str, Path], format_name: str) -> Path:
    """Writes a standard region CSV for the requested format name."""
    fmt = format_name.lower().replace("-", "_")
    if fmt not in DATASET_DEFINITIONS:
        raise ValueError(
            f"unknown dataset format: {format_name!r}; valid choices: "
            + ", ".join(sorted(DATASET_DEFINITIONS))
        )
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)
        writer.writerows(DATASET_DEFINITIONS[fmt])
    return out_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate standard dataset region CSVs")
    parser.add_argument(
        "--format",
        choices=list(DATASET_DEFINITIONS),
        default="aidax",
        help="Dataset format (default: aidax)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output CSV file path",
    )
    args = parser.parse_args()
    saved = write_csv(args.out, args.format)
    print(f"Generated {args.format} CSV: {saved}")
