#!/usr/bin/env python3
"""Edge Impulse custom learning block entry point for AIDA-X.

EI calls this as:
    python3 train.py --data-directory /home --epochs N --learning-rate LR
                     --out-directory /home/out [--samplerate 48000] ...

EI mounts the pre-split dataset in --data-directory:
    X_split_train.npy  (n_windows, window_samples * n_sensors)  float32
    Y_split_train.npy  (n_windows,)  EI regression labels (ignored)
    X_split_test.npy
    Y_split_test.npy

All hyperparameters come from the CLI arguments declared in parameters.json and
set via customParameters in the EI training API. No external config file is
needed. The block builds a v2 ExperimentConfig at runtime from those arguments
and calls core.cli train/export directly, keeping EI and aida-x-train on one
code path.
"""

import argparse
import base64
import glob
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

# Minimal valid TFLite flatbuffer. Written to out-directory so EI's profiler
# has a file to open. The profiling result is meaningless for RTNeural models.
_DUMMY_TFLITE_B64 = (
    "HAAAAFRGTDMUACAAHAAYABQAEAAMAAAACAAEABQAAAAcAAAAkAAAAOgAAACYAQAAqAEAAOwI"
    "AAADAAAAAQAAABAAAAAAAAoAEAAMAAgABAAKAAAADAAAABwAAAA8AAAADwAAAHNlcnZpbmdf"
    "ZGVmYXVsdAABAAAABAAAAJj///8BAAAABAAAAAgAAABvdXRwdXRfMAAAAAABAAAABAAAAAr/"
    "//8EAAAABQAAAGlucHV0AAAAAgAAADQAAAAEAAAA3P///wQAAAAEAAAAEwAAAENPTlZFUlNJ"
    "T05fTUVUQURBVEEACAAMAAgABAAIAAAAAwAAAAQAAAATAAAAbWluX3J1bnRpbWVfdmVyc2lv"
    "bgAFAAAArAAAAKQAAACcAAAAfAAAAAQAAACS////BAAAAGAAAAAQAAAAAAAAAAgADgAIAAQA"
    "CAAAABAAAAAkAAAAAAAGAAgABAAGAAAABAAAAAAAAAAMABgAFAAQAAwABAAMAAAAoYlyEBkkI"
    "N8CAAAAAgAAAAQAAAAGAAAAyLjIxLjAAAAAAAAYACAAEAAYAAAAEAAAAEAAAADEuMTMuMAAAAA"
    "AAAAAAAAAADM/v//0P7//9T+//8PAAAATUxJUiBDb252ZXJ0ZWQuAAEAAAAUAAAAAAAOABgA"
    "FAAQAAwACAAEAA4AAAAUAAAAHAAAAEgAAABMAAAAUAAAAAQAAABtYWluAAAAAAEAAAAQAAAA"
    "AAAKAAwAAAAIAAQACgAAAAgAAAAMAAAAAQAAAAEAAAABAAAAAAAAAAEAAAABAAAAAQAAAAAAAA"
    "ACAAAAcAAAAAQAAACu////AAAAARQAAAAcAAAAHAAAAAIAAAAsAAAAAgAAAP////8BAAAAmP//"
    "/xMAAABQYXJ0aXRpb25lZENhbGxfMTowAAIAAAABAAAAAQAAAAAAFgAcABgAAAAUABAADAAA"
    "AAAACAAHABYAAAAAAAABFAAAACAAAAAgAAAAAQAAADQAAAACAAAA/////wEAAAAEAAQABAAAA"
    "BcAAABzZXJ2aW5nX2RlZmF1bHRfaW5wdXQ6MAACAAAAAQAAAAEAAAABAAAAAAAAAAAAAAAAAAAAA"
    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=="
)

# Fixed sensor layout shared with utils/dataset.py and ei/cli.py.
# All EI projects use this fixed axis list; unused param channels are zero-filled.
# n_params (from --n-params) tells train.py how many leading param columns are real.
MAX_PARAMS  = 2
N_SENSORS   = 1 + MAX_PARAMS + 1   # input_audio, param0, param1, target_audio

EXP_DIR = "/tmp/ei_experiment"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-directory",  required=True)
    p.add_argument("--out-directory",   required=True)
    # Model architecture
    p.add_argument("--model-type",      default="LSTM")
    p.add_argument("--hidden-size",     type=int,   default=16)
    p.add_argument("--n-layers",        type=int,   default=1)
    # Removed feature. Still parsed so a block that still sends it does not fail,
    # but 1 is refused in main().
    p.add_argument("--skip-connection", type=int,   default=0)
    p.add_argument("--esr-weight",      type=float, default=0.75)
    p.add_argument("--dc-weight",       type=float, default=0.25)
    p.add_argument("--pre-filt",        default="awlp")
    # Training
    p.add_argument("--epochs",                  type=int,   default=400)
    p.add_argument("--learning-rate",           type=float, default=5e-3)
    p.add_argument("--min-learning-rate",       type=float, default=1e-6)
    p.add_argument("--early-stopping-patience", type=int,   default=20)
    p.add_argument("--samplerate",              type=int,   default=48000)
    p.add_argument("--segment-length",  type=int,   default=24000)
    p.add_argument("--batch-size",      type=int,   default=16)
    p.add_argument("--warmup-length",   type=int,   default=1000)
    p.add_argument("--tbptt-interval",  type=int,   default=2048)
    p.add_argument("--normalization",   type=int,   default=0)
    p.add_argument("--n-params",        type=int,   default=0)
    return p.parse_known_args()[0]


def load_ei_features(data_dir: str):
    """Loads EI pre-split .npy arrays. Reshapes to (-1, window_samples, N_SENSORS)."""
    X_train_flat = np.load(os.path.join(data_dir, "X_split_train.npy"), mmap_mode="r")
    X_test_flat  = np.load(os.path.join(data_dir, "X_split_test.npy"),  mmap_mode="r")
    print(f"Raw train: {X_train_flat.shape}  test: {X_test_flat.shape}")

    n_features = X_train_flat.shape[1]
    if n_features % N_SENSORS != 0:
        raise ValueError(
            f"Feature vector size {n_features} is not divisible by {N_SENSORS} sensors. "
            f"EI project must use fixed axes: input_audio, param_0, param_1, target_audio."
        )

    window_samples = n_features // N_SENSORS
    print(f"Features: {n_features} floats per window = {window_samples} samples x {N_SENSORS} sensors")

    X_train = X_train_flat.reshape(-1, window_samples, N_SENSORS).astype(np.float32)
    X_test  = X_test_flat.reshape( -1, window_samples, N_SENSORS).astype(np.float32)
    return X_train, X_test


def write_dataset(X_train, X_test, n_params: int, exp_dir: str):
    dataset_dir = Path(exp_dir) / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    # Layout: [input_audio, param0, param1, target_audio] (N_SENSORS=4, fixed).
    # n_params tells us how many leading param columns carry real data;
    # trailing param columns are zeros and are dropped before training.
    # target_audio is always the last column.
    n_in = 1 + n_params          # input_audio + real param columns
    X_tr = X_train[:, :, :n_in].reshape(-1, n_in)
    y_tr = X_train[:, :, -1:].reshape(-1, 1)    # last column = target_audio
    X_te = X_test[:, :, :n_in].reshape(-1, n_in)
    y_te = X_test[:, :, -1:].reshape(-1, 1)

    np.save(dataset_dir / "x_train.npy", X_tr)
    np.save(dataset_dir / "y_train.npy", y_tr)
    np.save(dataset_dir / "x_val.npy",   X_te)
    np.save(dataset_dir / "y_val.npy",   y_te)
    np.save(dataset_dir / "x_test.npy",  X_te)
    np.save(dataset_dir / "y_test.npy",  y_te)

    # Same target levelling as the local pipeline: training multiplies the
    # targets by linear_gain, export divides it out of the output stage.
    from core.dataset.prepare import compute_linear_gain, target_level_dbfs

    level = target_level_dbfs({})
    linear_gain = compute_linear_gain([y_tr], level) if level is not None else 1.0
    print(f"Training targets levelled to {level} dBFS RMS: linear_gain {linear_gain:.4f}")

    manifest = {
        "input_channels": n_in,
        "samplerate": 48000,
        "pieces": {"train": [X_tr.shape[0]]},
        "linear_gain": linear_gain,
    }
    with open(dataset_dir / "manifest.json", "w") as f:
        json.dump(manifest, f)

    print(f"X_train: {X_tr.shape}  y_train: {y_tr.shape}")
    print(f"X_test:  {X_te.shape}  y_test:  {y_te.shape}")


def build_config(args, n_params: int, exp_dir: str) -> str:
    cfg = {
        "version": 2,
        "model_config": {
            "model": "SimpleRNN",
            "unit_type": args.model_type,
            "hidden_size": args.hidden_size,
            "num_layers": args.n_layers,
            "samplerate": args.samplerate,
            "normalization": args.normalization == 1,
            "loss_functions": {"esr": args.esr_weight, "dc": args.dc_weight},
            "pre_filt": args.pre_filt,
        },
        "training": {
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "min_learning_rate": args.min_learning_rate,
            "early_stopping_patience": args.early_stopping_patience,
            "batch_size": args.batch_size,
            "segment_length": args.segment_length,
            "warmup_length": args.warmup_length,
            "tbptt_interval": args.tbptt_interval,
            "seed": 42,
        },
        "params": {"n": n_params, "datasets": [], "ei_mode": True},
        "metadata": {"name": "ei_aida_x"},
    }
    cfg_path = Path(exp_dir) / "config.json"
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)
    return str(cfg_path)


def main():
    args = parse_args()
    n_params = args.n_params
    if args.skip_connection:
        print("ERROR: skip connections are no longer supported; set 'Skip connections' to 0")
        return 2

    print(f"AIDA-X EI block: model={args.model_type}-{args.hidden_size}-{args.n_layers} "
          f"epochs={args.epochs} lr={args.learning_rate} sr={args.samplerate} "
          f"seg={args.segment_length} n_params={n_params}/{MAX_PARAMS}")

    sys.path.insert(0, "/app")
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    X_train, X_test = load_ei_features(args.data_directory)

    for subdir in ("dataset", "checkpoints", "logs", "artifacts"):
        os.makedirs(os.path.join(EXP_DIR, subdir), exist_ok=True)

    write_dataset(X_train, X_test, n_params, EXP_DIR)
    build_config(args, n_params, EXP_DIR)

    # Mark prepare complete so cli.py train skips the prepare phase
    with open(os.path.join(EXP_DIR, "state.json"), "w") as f:
        json.dump({"phases": {"prepare": {"completed_at": "ei"}}}, f)

    import core.cli as cli

    print("=== train ===")
    rc = cli.main(["train", "--experiment", EXP_DIR])
    if rc != 0:
        return rc

    print("=== export ===")
    rc = cli.main(["export", "--experiment", EXP_DIR])
    if rc != 0:
        return rc

    os.makedirs(args.out_directory, exist_ok=True)
    for f in glob.glob(os.path.join(EXP_DIR, "artifacts", "*")):
        shutil.copy(f, args.out_directory)
        print(f"  {os.path.basename(f)} -> {args.out_directory}")
    best = os.path.join(EXP_DIR, "checkpoints", "best.pt")
    if os.path.exists(best):
        shutil.copy(best, args.out_directory)

    # Copy model.aidax as model.tflite so EI's download endpoint serves model.aidax
    aidax_src = os.path.join(EXP_DIR, "artifacts", "model.aidax")
    if os.path.exists(aidax_src):
        tflite_path = os.path.join(args.out_directory, "model.tflite")
        shutil.copy(aidax_src, tflite_path)
        print(f"  model.aidax copied -> {tflite_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
