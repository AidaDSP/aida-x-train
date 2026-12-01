"""Shared helpers: tiny synthetic experiments for end-to-end tests."""

import json

import numpy as np

TINY_WAVENET = {
    "architecture": "wavenet",
    "head_scale": 0.1,
    "samplerate": 8000,
    "loss_functions": {"esr": 1.0},
    "pre_filt": "none",
    "layers": [
        {
            "input_size": 1,
            "channels": 4,
            "head_size": 1,
            "kernel_size": 3,
            "dilations": [1, 2, 4],
            "head_kernel_size": 1,
            "head_bias": True,
            "activation": "tanh",
        }
    ],
}

TINY_LSTM = {
    "model": "SimpleRNN",
    "unit_type": "LSTM",
    "hidden_size": 4,
    "num_layers": 1,
    "samplerate": 8000,
    "loss_functions": {"esr": 1.0},
    "pre_filt": "none",
}


def make_experiment(
    directory, model_config, training=None, scale=1.0, seed=0, linear_gain=None, input_channels=1
):
    """Writes a config and a prepared synthetic dataset; returns the Experiment."""
    from core.experiment import Experiment

    rng = np.random.default_rng(seed)
    pieces = {"train": [3000, 2500], "val": [1500]}
    manifest = {"input_channels": input_channels, "samplerate": 8000, "pieces": pieces}
    if linear_gain is not None:
        manifest["linear_gain"] = linear_gain
    cfg = {
        "version": 2,
        "model_config": model_config,
        "params": {"n": 0, "datasets": [{"input": "x.wav", "target": "y.wav"}]},
        "training": {
            "epochs": 2,
            "batch_size": 4,
            "segment_length": 400,
            "warmup_length": 50,
            "tbptt_interval": 200,
            "learning_rate": 5e-3,
            **(training or {}),
        },
        "metadata": {"name": "tiny"},
    }
    directory.mkdir(parents=True, exist_ok=True)
    cfg_path = directory / "in.json"
    cfg_path.write_text(json.dumps(cfg))
    exp = Experiment.create(directory / "exp", cfg_path)

    for split, sizes in pieces.items():
        n = sum(sizes)
        x = (rng.standard_normal(n) * 0.3).astype(np.float32)
        y = (np.tanh(3 * x) * 0.4 * scale).astype(np.float32)
        x = x[:, None]
        if input_channels > 1:
            # audio followed by constant knob values, as prepare writes them for parametric datasets
            x = np.concatenate([x, np.full((n, input_channels - 1), 0.5, np.float32)], axis=1)
        np.save(exp.dataset_dir / f"x_{split}.npy", x)
        np.save(exp.dataset_dir / f"y_{split}.npy", y[:, None])
    (exp.dataset_dir / "manifest.json").write_text(json.dumps(manifest))
    exp.mark_complete("prepare")
    return exp
