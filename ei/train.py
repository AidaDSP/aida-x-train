#!/usr/bin/env python3
"""Edge Impulse custom learning block entry point for AIDA-X.

EI calls this as:
    python3 ei_train.py --data-directory /home --epochs N --learning-rate LR
                        --out-directory /home/out --model-type LSTM ...

EI mounts these files in --data-directory:
    X_split_train.npy  shape (n_windows, window_samples * n_sensors)  float32
    Y_split_train.npy  shape (n_windows,)  EI regression labels (ignored)
    X_split_test.npy
    Y_split_test.npy

We reshape to (n_windows, window_samples, n_sensors) then split:
    X  = axes 0 .. n_sensors-2   (input_audio, param_vol, ..., param_gainN)
    y  = axis n_sensors-1         (target_audio)

n_sensors is inferred from the data shape + impulse window_samples setting.
The window size is 500 ms @ 48 kHz = 24000 samples per sensor axis,
so n_features = 24000 * n_sensors. We derive n_sensors = n_features // 24000.
"""

import argparse
import base64
import json
import os
import shutil
import glob
import sys
from pathlib import Path
import numpy as np

# Minimal valid TFLite flatbuffer (ABS op, shape [1], float32, 832 bytes).
# Written to /home/model.tflite so EI's profiler has a file to open.
# The profiling result is meaningless for our RTNeural model but keeps
# the EI job from printing "Could not open file /home/model.tflite".
_DUMMY_TFLITE_B64 = (
    "HAAAAFRGTDMUACAAHAAYABQAEAAMAAAACAAEABQAAAAcAAAAkAAAAOgAAACYAQAAqAEAAOwI"
    "AAADAAAAAQAAABAAAAAAAAoAEAAMAAgABAAKAAAADAAAABwAAAA8AAAADwAAAHNlcnZpbmdf"
    "ZGVmYXVsdAABAAAABAAAAJj///8BAAAABAAAAAgAAABvdXRwdXRfMAAAAAABAAAABAAAAAr/"
    "//8EAAAABQAAAGlucHV0AAAAAgAAADQAAAAEAAAA3P///wQAAAAEAAAAEwAAAENPTlZFUlNJ"
    "T05fTUVUQURBVEEACAAMAAgABAAIAAAAAwAAAAQAAAATAAAAbWluX3J1bnRpbWVfdmVyc2lv"
    "bgAFAAAArAAAAKQAAACcAAAAfAAAAAQAAACS////BAAAAGAAAAAQAAAAAAAAAAgADgAIAAQA"
    "CAAAABAAAAAkAAAAAAAGAAgABAAGAAAABAAAAAAAAAAMABgAFAAQAAwABAAMAAAAoYlyEBkkI"
    "N8CAAAAAgAAAAQAAAAGAAAAMi4yMS4wAAAAAAYACAAEAAYAAAAEAAAAEAAAADEuMTMuMAAAAA"
    "AAAAAAAAAADM/v//0P7//9T+//8PAAAATUxJUiBDb252ZXJ0ZWQuAAEAAAAUAAAAAAAOABgA"
    "FAAQAAwACAAEAA4AAAAUAAAAHAAAAEgAAABMAAAAUAAAAAQAAABtYWluAAAAAAEAAAAQAAAA"
    "AAAKAAwAAAAIAAQACgAAAAgAAAAMAAAAAQAAAAEAAAABAAAAAAAAAAEAAAABAAAAAQAAAAAAAA"
    "ACAAAAcAAAAAQAAACu////AAAAARQAAAAcAAAAHAAAAAIAAAAsAAAAAgAAAP////8BAAAAmP//"
    "/xMAAABQYXJ0aXRpb25lZENhbGxfMTowAAIAAAABAAAAAQAAAAAAFgAcABgAAAAUABAADAAA"
    "AAAACAAHABYAAAAAAAABFAAAACAAAAAgAAAAAQAAADQAAAACAAAA/////wEAAAAEAAQABAAAA"
    "BcAAABzZXJ2aW5nX2RlZmF1bHRfaW5wdXQ6MAACAAAAAQAAAAEAAAABAAAAEAAAAAwADAAL"
    "AAAAAAAEAAwAAABlAAAAAAAAZQ=="
)

# EI window size in samples: 500 ms @ 48 kHz
EI_WINDOW_SAMPLES = 24000
N_SENSORS = 4  # input_audio, param_vol, param_gain, target_audio

def load_ei_features(data_dir):
    X_train_flat = np.load(os.path.join(data_dir, 'X_split_train.npy'), mmap_mode='r')
    X_test_flat  = np.load(os.path.join(data_dir, 'X_split_test.npy'),  mmap_mode='r')
    print(f"Raw X_split_train shape: {X_train_flat.shape}")
    print(f"Raw X_split_test  shape: {X_test_flat.shape}")

    n_features = X_train_flat.shape[1]
    n_sensors = n_features // EI_WINDOW_SAMPLES
    print(f"Inferred: {n_sensors} sensors, {EI_WINDOW_SAMPLES} samples/window")
    assert n_features % EI_WINDOW_SAMPLES == 0, \
        f"n_features={n_features} not divisible by EI_WINDOW_SAMPLES={EI_WINDOW_SAMPLES}"
    assert n_sensors == N_SENSORS, \
        f"Expected {N_SENSORS} sensors, got {n_sensors}"

    # (n_windows, n_features) -> (n_windows, window_samples, n_sensors)
    X_train = X_train_flat.reshape(-1, EI_WINDOW_SAMPLES, n_sensors).astype(np.float32)
    X_test  = X_test_flat.reshape( -1, EI_WINDOW_SAMPLES, n_sensors).astype(np.float32)
    print(f"Reshaped X_train: {X_train.shape}")
    print(f"Reshaped X_test:  {X_test.shape}")
    return X_train, X_test, n_sensors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-directory',  type=str,   required=True)
    parser.add_argument('--epochs',          type=int,   required=True)
    parser.add_argument('--learning-rate',   type=float, required=True)
    parser.add_argument('--out-directory',   type=str,   required=True)
    parser.add_argument('--model-type',      type=str,   default='LSTM')
    parser.add_argument('--hidden-size',     type=int,   default=12)
    parser.add_argument('--n-layers',        type=int,   default=1)
    parser.add_argument('--skip-connection', type=int,   default=0)
    parser.add_argument('--esr-weight',      type=float, default=0.75)
    parser.add_argument('--dc-weight',       type=float, default=0.25)
    parser.add_argument('--pre-filt',        type=str,   default='awlp')
    args, _ = parser.parse_known_args()

    print(f"AIDA-X custom block: {args.epochs} epochs, lr={args.learning_rate}")
    print(f"Data directory: {args.data_directory}")
    print(f"Out  directory: {args.out_directory}")

    # 1. Load & reshape EI feature matrices
    try:
        X_train, X_test, n_sensors = load_ei_features(args.data_directory)
    except Exception as e:
        print(f"Failed to load Edge Impulse features: {e}")
        return 1

    # 2. Split axes: X = input + params, y = target (last axis)
    N = n_sensors - 2   # number of param channels
    X_tr = X_train[:, :, :N + 1]   # (n_win, win_samples, 1+N)
    y_tr = X_train[:, :, N + 1:]   # (n_win, win_samples, 1)
    X_te = X_test[:, :, :N + 1]
    y_te = X_test[:, :, N + 1:]
    print(f"X_train: {X_tr.shape}, y_train: {y_tr.shape}")
    print(f"X_test:  {X_te.shape}, y_test:  {y_te.shape}")

    # Flatten pre-windowed EI arrays from (n_win, win_samples, ch) to
    # (n_win * win_samples, ch) so train.py's _segment call works correctly.
    X_tr_flat = X_tr.reshape(-1, X_tr.shape[2])
    y_tr_flat = y_tr.reshape(-1, y_tr.shape[2])
    X_te_flat = X_te.reshape(-1, X_te.shape[2])
    y_te_flat = y_te.reshape(-1, y_te.shape[2])

    # 3. Build experiment directory structure expected by core
    exp_dir = "/tmp/ei_experiment"
    os.makedirs(exp_dir, exist_ok=True)

    # Write numpy splits into the experiment dataset dir
    dataset_dir = Path(exp_dir) / "dataset"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    np.save(dataset_dir / "x_train.npy", X_tr_flat)
    np.save(dataset_dir / "y_train.npy", y_tr_flat)
    np.save(dataset_dir / "x_val.npy",   X_te_flat)
    np.save(dataset_dir / "y_val.npy",   y_te_flat)
    np.save(dataset_dir / "x_test.npy",  X_te_flat)
    np.save(dataset_dir / "y_test.npy",  y_te_flat)

    total_train_samples = X_tr_flat.shape[0]
    manifest = {
        "input_channels": N + 1,
        "samplerate": 48000,
        "pieces": {"train": [total_train_samples]},
    }
    with open(dataset_dir / "manifest.json", "w") as f:
        json.dump(manifest, f)

    # 4. Build v2 config
    cfg = {
        "version": 2,
        "model_config": {
            "model": "SimpleRNN",
            "unit_type": args.model_type,
            "hidden_size": args.hidden_size,
            "num_layers": args.n_layers,
            "loss_functions": {"esr": args.esr_weight, "dc": args.dc_weight},
            "pre_filt": args.pre_filt,
            "samplerate": 48000,
            "normalization": True,
            "skip": args.skip_connection == 1,
        },
        "params": {"n": N, "datasets": [], "ei_mode": True},
        "training": {
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "batch_size": 8,
            # Each EI window is EI_WINDOW_SAMPLES long; use that as the segment
            # length so _segment cuts exactly one segment per window.
            "segment_length": EI_WINDOW_SAMPLES,
            "warmup_length": 100,
            "tbptt_interval": min(2048, EI_WINDOW_SAMPLES),
        },
        "metadata": {"name": "ei_aida_x"},
    }
    cfg_path = os.path.join(exp_dir, "config.json")
    with open(cfg_path, "w") as f:
        json.dump(cfg, f)

    # Mark prepare phase as done so cli.py train runs directly.
    # state["phases"] must be a dict (not a list) for mark_complete to work.
    with open(os.path.join(exp_dir, "state.json"), "w") as f:
        json.dump({"phases": {"prepare": {"completed_at": "ei"}}}, f)

    # Create all subdirs the experiment expects (normally done by Experiment.create)
    for subdir in ("dataset", "checkpoints", "logs", "artifacts"):
        os.makedirs(os.path.join(exp_dir, subdir), exist_ok=True)

    # 5. Call core CLI
    sys.path.insert(0, "/app")
    import core.cli as cli

    print("=== Starting training ===")
    rc = cli.main(["train", "--experiment", exp_dir])
    if rc != 0:
        print("Training failed")
        return rc

    print("=== Starting export ===")
    rc = cli.main(["export", "--experiment", exp_dir])
    if rc != 0:
        print("Export failed")
        return rc

    # 6. Copy artifacts to out-directory so EI can pick them up
    os.makedirs(args.out_directory, exist_ok=True)
    artifacts_dir = os.path.join(exp_dir, "artifacts")
    for f in glob.glob(os.path.join(artifacts_dir, "*")):
        shutil.copy(f, args.out_directory)
        print(f"Copied {os.path.basename(f)} -> {args.out_directory}")
    # Also copy best checkpoint
    best = os.path.join(exp_dir, "checkpoints", "best.pt")
    if os.path.exists(best):
        shutil.copy(best, args.out_directory)
        print(f"Copied best.pt -> {args.out_directory}")

    # Write dummy TFLite so EI's profiler doesn't error on missing file.
    # The model is a trivial ABS op and carries no meaningful latency data;
    # real inference runs on RTNeural, not TFLite.
    tflite_path = os.path.join(args.out_directory, "model.tflite")
    with open(tflite_path, "wb") as f:
        f.write(base64.b64decode(_DUMMY_TFLITE_B64))
    print(f"Wrote dummy model.tflite -> {args.out_directory}")

    print("Done!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
