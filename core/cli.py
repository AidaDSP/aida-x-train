#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Command line interface.

The whole workflow is one experiment, run in phases that share a directory:

    aida-x-train prepare  --config c.json --experiment runs/foo
    aida-x-train validate --experiment runs/foo
    aida-x-train train    --experiment runs/foo
    aida-x-train evaluate --experiment runs/foo
    aida-x-train export   --experiment runs/foo

Each phase is resumable and records its completion, so an interrupted run can
be continued rather than restarted.

Copyright (c) 2026 Aida DSP (Massimo Pennazio)
SPDX-License-Identifier: MIT
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import ConfigError
from .experiment import Experiment, ExperimentError

LOGGER = logging.getLogger("core")

# CLI flags that override config fields, as (flag, config key, type, help).
OVERRIDES = (
    ("--epochs", "training.epochs", int, "number of training epochs"),
    ("--learning-rate", "training.learning_rate", float, "optimiser learning rate"),
    ("--batch-size", "training.batch_size", int, "segments per batch"),
    ("--segment-length", "training.segment_length", int, "samples per training segment"),
    ("--seed", "training.seed", int, "random seed"),
    ("--scheduler", "training.scheduler", str, "lr schedule: plateau or exponential"),
    ("--scheduler-gamma", "training.scheduler_gamma", float, "per-epoch decay of the exponential schedule"),
    ("--weight-decay", "training.weight_decay", float, "Adam L2 weight decay"),
    ("--precision", "training.precision", str, "mixed precision: off, fp16 or bf16"),
)


def _add_override_args(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("config overrides")
    for flag, key, kind, help_text in OVERRIDES:
        group.add_argument(flag, dest=key.replace(".", "__"), type=kind, help=help_text)


def _collect_overrides(args: argparse.Namespace) -> Dict[str, Any]:
    overrides = {}
    for _, key, _, _ in OVERRIDES:
        value = getattr(args, key.replace(".", "__"), None)
        if value is not None:
            overrides[key] = value
    return overrides


def _open_experiment(args: argparse.Namespace) -> Experiment:
    overrides = _collect_overrides(args)
    experiment_dir = Path(args.experiment)

    if getattr(args, "config", None):
        return Experiment.create(experiment_dir, Path(args.config), overrides)
    return Experiment.open(experiment_dir, overrides)


# ---------------------------------------------------------------------------
# Phases


def phase_prepare(args: argparse.Namespace) -> int:
    experiment = _open_experiment(args)
    from .dataset import prepare

    summary = prepare.run(experiment, force=args.force)
    experiment.mark_complete("prepare", **summary)
    LOGGER.info("Prepared dataset in %s", experiment.dataset_dir)
    return 0


def phase_validate(args: argparse.Namespace) -> int:
    """Checks that the experiment will both train and deploy, before using a GPU."""
    experiment = _open_experiment(args)
    from . import models

    config = experiment.config
    LOGGER.info("Config version %s, model '%s'", config.version,
                config.model.get("model") or config.model.get("architecture"))

    model = models.build(config.model, input_size=1 + config.params.n)
    parameters = sum(p.numel() for p in model.parameters())
    LOGGER.info("Model builds: %s parameters", f"{parameters:,}")

    deployable, reasons = models.deployability(model)
    if deployable:
        LOGGER.info("Deployable: yes")
    else:
        LOGGER.warning("Deployable: NO")
        for reason in reasons:
            LOGGER.warning("  - %s", reason)

    from . import losses

    losses.build(config.model, samplerate=config.samplerate)
    LOGGER.info("Loss builds: %s", ", ".join(config.model.get("loss_functions", {"esr": 1.0})))

    if args.require_deployable and not deployable:
        LOGGER.error("Refusing: --require-deployable was given")
        return 1
    return 0


def phase_train(args: argparse.Namespace) -> int:
    experiment = _open_experiment(args)
    experiment.require("prepare")
    from .train import run

    summary = run(experiment, resume=not args.restart)
    experiment.mark_complete("train", **summary)
    return 0


def phase_evaluate(args: argparse.Namespace) -> int:
    experiment = _open_experiment(args)
    experiment.require("train")
    from .evaluate import run

    summary = run(
        experiment,
        checkpoint=args.checkpoint,
        audio=args.audio,
        split=args.split,
        csv_path=args.csv,
        custom_input=args.input,
        custom_target=args.target,
    )
    experiment.mark_complete("evaluate", **summary)
    return 0


def phase_export(args: argparse.Namespace) -> int:
    experiment = _open_experiment(args)
    experiment.require("train")
    from .export import run

    settle = args.settle_samples
    if settle < 0:
        settle = experiment.config.samplerate  # 1 second at the model rate

    if getattr(args, "input_level_dbu", None) is not None:
        experiment.config.metadata["input_level_dbu"] = float(args.input_level_dbu)
    if getattr(args, "output_level_dbu", None) is not None:
        experiment.config.metadata["output_level_dbu"] = float(args.output_level_dbu)

    summary = run(
        experiment,
        allow_undeployable=args.allow_undeployable,
        settle_samples=settle,
    )
    experiment.mark_complete("export", **summary)
    return 0


def phase_ei(args: argparse.Namespace) -> int:
    """Edge Impulse specific packaging, kept available but never implicit."""
    experiment = _open_experiment(args)
    experiment.require("prepare")
    from ei import dataset as edge_impulse

    summary = edge_impulse.run(experiment, out_dir=Path(args.ei_out_directory))
    LOGGER.info("Edge Impulse dataset written to %s", args.ei_out_directory)
    return 0

def cmd_generate_dataset(args: argparse.Namespace) -> int:
    from .dataset.synthetic import generate_ei_dataset
    generate_ei_dataset(
        args.out_directory,
        num_params=args.num_params,
        segment_ms=args.segment_ms,
        fmt=args.format,
    )
    return 0


def cmd_generate_input(args: argparse.Namespace) -> int:
    from .dataset.signals import generate_input_dataset

    wav_path, csv_path = generate_input_dataset(
        out_wav=args.out_wav,
        out_csv=args.out_csv,
        samplerate=args.samplerate,
        include_breakup=args.include_breakup,
    )
    LOGGER.info("Generated excitation audio: %s", wav_path)
    LOGGER.info("Generated region markers:   %s", csv_path)
    return 0


# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aida-x-train",
        description="Train neural audio models and export them for real-time use.",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="enable debug logging"
    )

    subparsers = parser.add_subparsers(dest="phase", required=True)

    def add_phase(name: str, help_text: str, needs_config: bool = False):
        sub = subparsers.add_parser(name, help=help_text)
        sub.add_argument(
            "--experiment",
            required=True,
            help="experiment directory, shared by all phases",
        )
        sub.add_argument(
            "--config",
            required=needs_config,
            help="experiment config file"
            + ("" if needs_config else " (only needed to create or update the experiment)"),
        )
        _add_override_args(sub)
        return sub

    prepare = add_phase("prepare", "turn recordings into a training dataset", needs_config=True)
    prepare.add_argument(
        "--force", action="store_true", help="rebuild even if already prepared"
    )
    prepare.set_defaults(func=phase_prepare)

    validate = add_phase("validate", "check the experiment trains and deploys, without a GPU")
    validate.add_argument(
        "--require-deployable",
        action="store_true",
        help="exit non-zero if the topology cannot be exported to the runtime engine",
    )
    validate.set_defaults(func=phase_validate)

    train = add_phase("train", "train the model")
    train.add_argument(
        "--restart", action="store_true", help="ignore any existing checkpoint"
    )
    train.set_defaults(func=phase_train)

    evaluate = add_phase("evaluate", "measure ESR/SNR of a trained model")
    evaluate.add_argument("--audio", help="audio file to evaluate on (default: test split)")
    evaluate.add_argument(
        "--checkpoint", choices=("best", "last"), default="best",
        help="which checkpoint to measure",
    )
    evaluate.add_argument(
        "--split", default="test", choices=("train", "val", "test"),
        help="which split to measure",
    )
    evaluate.add_argument(
        "--csv", default=None,
        help="path to region markers CSV to compute per-chunk sorted ESR breakdown",
    )
    evaluate.add_argument(
        "--input", default=None,
        help="path to custom input audio file for evaluation",
    )
    evaluate.add_argument(
        "--target", default=None,
        help="path to custom target audio file for evaluation",
    )
    evaluate.add_argument(
        "--esr-over-time",
        action="store_true",
        help="also write an ESR-vs-time track, to find where a model performs badly",
    )
    evaluate.set_defaults(func=phase_evaluate)

    export = add_phase("export", "write a model file for the runtime engine")
    export.add_argument(
        "--allow-undeployable",
        action="store_true",
        help="export anyway if the topology is research-only (the file will not load)",
    )
    export.add_argument(
        "--settle-samples",
        type=int,
        default=-1,
        help="samples of silence used to settle the recurrent state "
             "(default: 1 second at the model samplerate)",
    )
    export.add_argument(
        "--input-level-dbu",
        type=float,
        default=None,
        help="analog input loudness in dBu corresponding to 0 dBFS input (calibration)",
    )
    export.add_argument(
        "--output-level-dbu",
        type=float,
        default=None,
        help="analog output loudness in dBu corresponding to 0 dBFS output (calibration)",
    )
    export.set_defaults(func=phase_export)

    ei = add_phase("edge-impulse", "package the dataset for Edge Impulse")
    ei.add_argument(
        "--ei-out-directory", required=True, help="where to write the Edge Impulse dataset"
    )
    ei.set_defaults(func=phase_ei)

    gen = subparsers.add_parser("generate-dataset", help="generate a synthetic EI dataset")
    gen.add_argument(
        "--out-directory", required=True, help="directory to write dataset files into"
    )
    gen.add_argument(
        "--num-params", type=int, default=1, choices=[1, 2],
        help="number of active parameter axes (1 or 2, default: 1)"
    )
    gen.add_argument(
        "--format", choices=["cbor", "json"], default="cbor",
        help="output format (default: cbor)"
    )
    gen.add_argument(
        "--segment-ms", type=float, default=500.0,
        help="length of each pre-windowed chunk in ms (default: 500 ms)"
    )
    gen.set_defaults(func=cmd_generate_dataset)

    gen_input = subparsers.add_parser(
        "generate-input",
        help="generate excitation input audio WAV and Reaper CSV region markers",
    )
    gen_input.add_argument(
        "--out-wav", default="input.wav", help="path to output WAV file (default: %(default)s)"
    )
    gen_input.add_argument(
        "--out-csv", default="input.csv", help="path to output Reaper CSV regions file (default: %(default)s)"
    )
    gen_input.add_argument(
        "--samplerate", type=int, default=48000, help="audio sample rate in Hz (default: %(default)s)"
    )
    gen_input.add_argument(
        "--no-breakup",
        dest="include_breakup",
        action="store_false",
        help="exclude Kapitonov edge-of-breakup sweeps",
    )
    gen_input.set_defaults(func=cmd_generate_input)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(message)s",
        stream=sys.stdout,
    )

    try:
        return args.func(args)
    except (ConfigError, ExperimentError) as error:
        LOGGER.error("%s", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
