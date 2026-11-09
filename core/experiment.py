#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
"The Experiment": the directory layout and state shared by all phases.

Every phase reads and writes the same experiment directory, so a run can be
inspected, resumed after an interruption, or picked up by a later phase without
re-running the earlier ones.

    <experiment>/
        config.json          resolved config, written by the first phase to run
        dataset/             prepared tensors + split metadata
        checkpoints/         last.pt (resumable) and best.pt
        logs/                tensorboard event files
        artifacts/           exported models and reports
        state.json           which phases have completed

Copyright (c) 2025 Aida DSP (Massimo Pennazio)
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from .config import ExperimentConfig, load as load_config

LOGGER = logging.getLogger("core")

PHASES = ("prepare", "train", "evaluate", "export")


class ExperimentError(RuntimeError):
    pass


class Experiment:
    """Owns the experiment directory and the phase bookkeeping."""

    def __init__(self, directory: Path, config: ExperimentConfig):
        self.dir = Path(directory)
        self.config = config

    # -- construction ----------------------------------------------------

    @classmethod
    def create(
        cls,
        directory: Path,
        config_path: Path,
        overrides: Optional[Dict[str, Any]] = None,
    ) -> "Experiment":
        """Starts a new experiment, or re-opens one with an updated config."""
        config = load_config(config_path, overrides)
        experiment = cls(directory, config)
        experiment._make_dirs()
        config.save(experiment.config_path)
        return experiment

    @classmethod
    def open(
        cls, directory: Path, overrides: Optional[Dict[str, Any]] = None
    ) -> "Experiment":
        """Re-opens an existing experiment from its resolved config."""
        directory = Path(directory)
        config_path = directory / "config.json"
        if not config_path.is_file():
            raise ExperimentError(
                f"{directory} is not an experiment directory (no config.json). "
                "Run the 'prepare' phase first, or pass --config."
            )
        return cls(directory, load_config(config_path, overrides))

    def _make_dirs(self) -> None:
        for path in (
            self.dir,
            self.dataset_dir,
            self.checkpoint_dir,
            self.log_dir,
            self.artifact_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    # -- paths -----------------------------------------------------------

    @property
    def config_path(self) -> Path:
        return self.dir / "config.json"

    @property
    def dataset_dir(self) -> Path:
        return self.dir / "dataset"

    @property
    def checkpoint_dir(self) -> Path:
        return self.dir / "checkpoints"

    @property
    def log_dir(self) -> Path:
        return self.dir / "logs"

    @property
    def artifact_dir(self) -> Path:
        return self.dir / "artifacts"

    @property
    def last_checkpoint(self) -> Path:
        return self.checkpoint_dir / "last.pt"

    @property
    def best_checkpoint(self) -> Path:
        return self.checkpoint_dir / "best.pt"

    @property
    def state_path(self) -> Path:
        return self.dir / "state.json"

    # -- phase bookkeeping -----------------------------------------------

    def state(self) -> Dict[str, Any]:
        if not self.state_path.is_file():
            return {"phases": {}}
        with open(self.state_path) as f:
            return json.load(f)

    def mark_complete(self, phase: str, **details: Any) -> None:
        if phase not in PHASES:
            raise ExperimentError(f"unknown phase: {phase}")

        state = self.state()
        state["phases"][phase] = {
            "completed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            **details,
        }
        with open(self.state_path, "w") as f:
            json.dump(state, f, indent=2)

    def is_complete(self, phase: str) -> bool:
        return phase in self.state().get("phases", {})

    def require(self, phase: str) -> None:
        """Fails with an actionable message if a prerequisite phase has not run."""
        if not self.is_complete(phase):
            raise ExperimentError(
                f"phase '{phase}' has not completed for this experiment. "
                f"Run: aida-x-train {phase} --experiment {self.dir}"
            )
