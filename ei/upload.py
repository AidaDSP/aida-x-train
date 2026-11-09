#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Upload a synthetic or real dataset to an Edge Impulse project.

Usage:
    EI_STUDIO_API_KEY=<key> python3 ei/upload.py \
        --dataset-dir /path/to/json/files \
        [--project-id 836188]

The script reads every *.json file in the dataset directory and infers
the category (training/testing) from the filename suffix:
    *_train.json  → training
    *_test.json   → testing

The EI ingestion endpoint is reached via the normal network path.
If you are working inside the workspace container (which blocks
studio.edgeimpulse.com), run through the ssh firmino proxy:

    ssh firmino 'EI_STUDIO_API_KEY=<key> python3 \
        /path/to/aida-x-train/ei/upload.py \
        --dataset-dir /path/to/files'

Copyright (c) 2025 Aida DSP (Massimo Pennazio)
SPDX-License-Identifier: MIT
"""

import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

INGESTION_URL = "https://ingestion.edgeimpulse.com/api/{category}/data"


def upload_sample(api_key: str, path: Path, label: str, category: str) -> bool:
    """Upload a single EI Data Acquisition JSON file. Returns True on success."""
    with open(path, "rb") as f:
        data = f.read()

    headers = {
        "x-api-key": api_key,
        "x-file-name": path.name,
        "x-label": label,
        "Content-Type": "application/json",
    }
    url = INGESTION_URL.format(category=category)
    req = urllib.request.Request(url, data=data, headers=headers)
    try:
        with urllib.request.urlopen(req) as resp:
            print(f"  OK  {path.name}: {resp.read().decode().strip()}")
            return True
    except urllib.error.HTTPError as e:
        print(f"  ERR {path.name}: HTTP {e.code} {e.read().decode().strip()}")
        return False
    except Exception as e:
        print(f"  ERR {path.name}: {e}")
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Upload dataset files to Edge Impulse")
    parser.add_argument("--dataset-dir", required=True, help="directory of *.json sample files")
    parser.add_argument("--project-id", default=None, help="EI project ID (informational only)")
    args = parser.parse_args()

    api_key = os.environ.get("EI_STUDIO_API_KEY")
    if not api_key:
        print("ERROR: EI_STUDIO_API_KEY environment variable not set", file=sys.stderr)
        return 1

    dataset_dir = Path(args.dataset_dir)
    files = sorted(dataset_dir.glob("*.json"))
    if not files:
        print(f"No *.json files found in {dataset_dir}", file=sys.stderr)
        return 1

    print(f"Uploading {len(files)} file(s) from {dataset_dir}")
    if args.project_id:
        print(f"Project: {args.project_id}")

    ok = err = 0
    for i, path in enumerate(files):
        # Infer category from filename suffix
        if path.stem.endswith("_train"):
            category = "training"
        elif path.stem.endswith("_test"):
            category = "testing"
        else:
            # Default to training if ambiguous
            category = "training"

        # Use file index as label so EI pre-flight sees ≥2 distinct numeric labels.
        label = str(i)

        if upload_sample(api_key, path, label, category):
            ok += 1
        else:
            err += 1

    print(f"\n{ok} uploaded, {err} failed")
    return 0 if err == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
