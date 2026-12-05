# SPDX-License-Identifier: MIT

import csv
from pathlib import Path
from core.dataset.csv_generators import DATASET_DEFINITIONS, write_csv


def test_csv_generators(tmp_path: Path):
    for fmt in DATASET_DEFINITIONS:
        out = tmp_path / f"{fmt}.csv"
        saved = write_csv(out, fmt)
        assert saved.is_file()
        with open(saved, newline="", encoding="utf-8") as f:
            reader = list(csv.reader(f))
            assert reader[0] == ["#", "Name", "Start", "End", "Length", "Color"]
            assert len(reader) > 2
