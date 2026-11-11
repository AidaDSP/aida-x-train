#!/usr/bin/env python3
"""Edge Impulse custom learning block entry point for AIDA-X.

EI calls this as:
    python3 train.py --data-directory /home --epochs N --learning-rate LR
                     --out-directory /home/out [--config path/to/config.json]
                     [--model-type LSTM] [--hidden-size 12] ...

EI mounts the pre-split dataset in --data-directory:
    X_split_train.npy  (n_windows, window_samples * n_sensors)  float32
    Y_split_train.npy  (n_windows,)  EI regression labels (ignored)
    X_split_test.npy
    Y_split_test.npy

The window size and sensor count are read from the experiment config, so they
must match exactly what was used to generate the EI dataset. n_sensors equals
(1 + n_params + 1): one input audio channel, n_params conditioning channels,
and one target audio channel.

Hyperparameters that drive the training (batch_size, segment_length,
warmup_length, tbptt_interval, samplerate, normalization) come from the config.
Only the parameters exposed in parameters.json (epochs, learning-rate, etc.)
are accepted as CLI overrides on top of the config.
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
    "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"
)

EXP_DIR = "/tmp/ei_experiment"
DEFAULT_CONFIG = os.path.join(os.path.dirname(__file__), "default_config.json")


def load_ei_features(data_dir: str, window_samples: int, n_sensors: int):
    X_train_flat = np.load(os.path.join(data_dir, "X_split_train.npy"), mmap_mode="r")
    X_test_flat  = np.load(os.path.join(data_dir, "X_split_test.npy"),  mmap_mode="r")
    print(f"Raw train shape: {X_train_flat.shape}, test shape: {X_test_flat.shape}")

    n_features = X_train_flat.shape[1]
    if n_features != window_samples * n_sensors:
        raise ValueError(
            f"Expected {window_samples * n_sensors} features "
            f"({window_samples} samples × {n_sensors} sensors), got {n_features}"
        )

    X_train = X_train_flat.reshape(-1, window_samples, n_sensors).astype(np.float32)
    X_test  = X_test_flat.reshape( -1, window_samples, n_sensors).astype(np.float32)
    return X_train, X_test


def write_dataset(X_train, X_test, n_params: int, exp_dir: str):
    """Splits input/param/target axes and writes .npy splits the trainer expects."""
    dataset_dir = Path(exp_dir) / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)

    # Axes: [input_audio, param_0 ... param_n, target_audio]
    n_in = 1 + n_params
    X_tr = X_train[:, :, :n_in].reshape(-1, n_in)
    y_tr = X_train[:, :, n_in:].reshape(-1, 1)
    X_te = X_test[:, :, :n_in].reshape(-1, n_in)
    y_te = X_test[:, :, n_in:].reshape(-1, 1)

    np.save(dataset_dir / "x_train.npy", X_tr)
    np.save(dataset_dir / "y_train.npy", y_tr)
    np.save(dataset_dir / "x_val.npy",   X_te)
    np.save(dataset_dir / "y_val.npy",   y_te)
    np.save(dataset_dir / "x_test.npy",  X_te)
    np.save(dataset_dir / "y_test.npy",  y_te)

    manifest = {
        "input_channels": n_in,
        "samplerate": 48000,   # overridden from config at runtime; written for reference
        "pieces": {"train": [X_tr.shape[0]]},
    }
    with open(dataset_dir / "manifest.json", "w") as f:
        json.dump(manifest, f)

    print(f"X_train: {X_tr.shape}, y_train: {y_tr.shape}")
    print(f"X_test:  {X_te.shape}, y_test:  {y_te.shape}")


def build_config(base_cfg_path: str, args: argparse.Namespace, n_params: int, exp_dir: str):
    """Loads the base config and applies EI CLI overrides, then writes it to exp_dir."""
    with open(base_cfg_path) as f:
        cfg = json.load(f)

    if "model_config" not in cfg:
        raise ValueError(f"{base_cfg_path} is not a v2 config (missing 'model_config')")

    # EI CLI overrides — only parameters exposed in parameters.json
    mc = cfg["model_config"]
    mc["unit_type"] = args.model_type
    mc["hidden_size"] = args.hidden_size
    mc["num_layers"] = args.n_layers
    mc["skip"] = args.skip_connection == 1
    mc["loss_functions"] = {"esr": args.esr_weight, "dc": args.dc_weight}
    mc["pre_filt"] = args.pre_filt

    tr = cfg.setdefault("training", {})
    tr["epochs"] = args.epochs
    tr["learning_rate"] = args.learning_rate

    # Mark as EI mode so ParamsConfig.validate() skips the dataset entries check
    cfg["params"] = {"n": n_params, "datasets": [], "ei_mode": True}

    cfg_path = Path(exp_dir) / "config.json"
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)
    return str(cfg_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-directory",  required=True)
    parser.add_argument("--out-directory",   required=True)
    parser.add_argument("--config",          default=DEFAULT_CONFIG,
                        help="v2 experiment config; sets samplerate, batch_size, etc.")
    # EI-exposed parameters (subset of TrainingConfig / model_config)
    parser.add_argument("--epochs",          type=int,   default=100)
    parser.add_argument("--learning-rate",   type=float, default=5e-3)
    parser.add_argument("--model-type",      type=str,   default="LSTM")
    parser.add_argument("--hidden-size",     type=int,   default=12)
    parser.add_argument("--n-layers",        type=int,   default=1)
    parser.add_argument("--skip-connection", type=int,   default=0)
    parser.add_argument("--esr-weight",      type=float, default=0.75)
    parser.add_argument("--dc-weight",       type=float, default=0.25)
    parser.add_argument("--pre-filt",        type=str,   default="awlp")
    args, _ = parser.parse_known_args()

    print(f"AIDA-X EI block: config={args.config} epochs={args.epochs} lr={args.learning_rate}")

    # Read window dimensions from the base config so they match the dataset
    with open(args.config) as f:
        base_cfg = json.load(f)
    tr_cfg = base_cfg.get("training", {})
    window_samples = tr_cfg.get("segment_length", 24000)
    samplerate     = base_cfg.get("model_config", {}).get("samplerate", 48000)
    n_params       = base_cfg.get("params", {}).get("n", 0)
    n_sensors      = 1 + n_params + 1   # input + params + target

    print(f"window={window_samples} samples ({1000*window_samples/samplerate:.0f} ms @ {samplerate} Hz), "
          f"n_params={n_params}, n_sensors={n_sensors}")

    X_train, X_test = load_ei_features(args.data_directory, window_samples, n_sensors)

    for subdir in ("dataset", "checkpoints", "logs", "artifacts"):
        os.makedirs(os.path.join(EXP_DIR, subdir), exist_ok=True)

    write_dataset(X_train, X_test, n_params, EXP_DIR)

    cfg_path = build_config(args.config, args, n_params, EXP_DIR)

    # Mark prepare as done so cli.py train runs directly on pre-split arrays
    with open(os.path.join(EXP_DIR, "state.json"), "w") as f:
        json.dump({"phases": {"prepare": {"completed_at": "ei"}}}, f)

    sys.path.insert(0, "/app")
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

    with open(os.path.join(args.out_directory, "model.tflite"), "wb") as f:
        f.write(base64.b64decode(_DUMMY_TFLITE_B64))

    return 0


if __name__ == "__main__":
    sys.exit(main())
