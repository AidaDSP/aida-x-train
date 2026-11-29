"""Target RMS levelling: training sees a levelled target, export restores the gain."""

import json
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent))

from core.dataset.prepare import (  # noqa: E402
    DEFAULT_TARGET_RMS_DBFS,
    PrepareError,
    compute_linear_gain,
    target_level_dbfs,
)


def test_linear_gain_hits_requested_rms():
    rng = np.random.default_rng(1)
    parts = [rng.standard_normal(5000).astype(np.float32) * 0.07, rng.standard_normal(3000).astype(np.float32) * 0.2]
    scale = compute_linear_gain(parts, -18.0)
    levelled = np.concatenate(parts) * scale
    rms_db = 20 * np.log10(np.sqrt(np.mean(levelled.astype(np.float64) ** 2)))
    assert rms_db == pytest.approx(-18.0, abs=1e-3)


def test_levelling_is_on_by_default_and_can_be_disabled():
    assert target_level_dbfs({}) == DEFAULT_TARGET_RMS_DBFS == -18.0
    assert target_level_dbfs({"target_rms_dbfs": -12}) == -12.0
    assert target_level_dbfs({"target_rms_dbfs": None}) is None


def test_silent_target_is_rejected():
    with pytest.raises(PrepareError):
        compute_linear_gain([np.zeros(100, np.float32)], -18.0)


torch = pytest.importorskip("torch")

from helpers import TINY_LSTM, TINY_WAVENET, make_experiment  # noqa: E402


@pytest.mark.parametrize("cfg", [TINY_LSTM, TINY_WAVENET], ids=["lstm", "wavenet"])
def test_undo_linear_gain_divides_output_exactly(cfg):
    from core import models
    from core.export import _undo_linear_gain

    model = models.build(cfg, input_size=1)
    x = torch.randn(64, 1, 1)
    recurrent = hasattr(model, "detach_hidden")
    with torch.no_grad():
        before = model(x) if recurrent else model(x.permute(1, 2, 0)).permute(2, 0, 1)
        arch = str(cfg.get("model") or cfg.get("architecture")).lower()
        fixed = _undo_linear_gain(model.state_dict(), arch, 4.0)
        model.load_state_dict(fixed)
        if recurrent:
            model.reset_hidden()
        after = model(x) if recurrent else model(x.permute(1, 2, 0)).permute(2, 0, 1)
    assert torch.allclose(after, before / 4.0, atol=1e-6)


def test_rnn_skip_connection_is_rejected():
    from core import models

    for key in ("skip", "skip_con"):
        with pytest.raises(Exception, match="no longer supported"):
            models.build(dict(TINY_LSTM, **{key: 1}), input_size=1)
    models.build(dict(TINY_LSTM, skip=0), input_size=1)  # legacy zero is tolerated


def test_trained_wavenet_exports_true_level(tmp_path):
    from core import train
    from core.export import run as export_run

    exp = make_experiment(tmp_path, TINY_WAVENET, {"segment_length": 300}, linear_gain=3.0)
    train.run(exp, resume=False)
    trained = torch.load(exp.best_checkpoint, map_location="cpu", weights_only=False)["model"]["head_scale"].item()

    export_run(exp, settle_samples=0)
    exported = json.loads((exp.artifact_dir / "model.aidax").read_text())
    assert exported["weights"][-1] == pytest.approx(trained / 3.0, rel=1e-5)
    assert exported["head_scale"] == pytest.approx(trained / 3.0, rel=1e-5)


def test_trained_lstm_exports_true_level(tmp_path):
    from core import train
    from core.export import run as export_run

    exp = make_experiment(tmp_path, TINY_LSTM, linear_gain=2.0)
    train.run(exp, resume=False)
    lin = torch.load(exp.best_checkpoint, map_location="cpu", weights_only=False)["model"]["lin.weight"].numpy()

    export_run(exp, settle_samples=0)
    exported = json.loads((exp.artifact_dir / "model.aidax").read_text())
    dense = [l for l in exported["layers"] if l["type"] == "dense"][0]
    np.testing.assert_allclose(np.array(dense["weights"][0]).reshape(-1), lin.reshape(-1) / 2.0, rtol=1e-5)


def test_evaluate_divides_model_output_bycompute_linear_gain(tmp_path):
    """Evaluation compares the model at the recording's level, as the exported file would."""
    from core import evaluate, models, train

    exp = make_experiment(tmp_path, TINY_LSTM, {"epochs": 2}, linear_gain=5.0)
    train.run(exp, resume=False)

    model = models.build(TINY_LSTM, input_size=1)
    state = torch.load(exp.best_checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    model.eval()
    x = torch.from_numpy(np.load(exp.dataset_dir / "x_val.npy")).unsqueeze(1)
    y = torch.from_numpy(np.load(exp.dataset_dir / "y_val.npy")).unsqueeze(1)
    with torch.no_grad():
        raw = model(x)

    result = evaluate.run(exp, split="val")
    assert result["esr"] == pytest.approx(evaluate.esr(raw / 5.0, y), rel=1e-3)
    assert result["esr"] != pytest.approx(evaluate.esr(raw, y), rel=1e-3)


def test_playback_trims_exported_at_top_level(tmp_path):
    from core import train
    from core.export import run as export_run

    exp = make_experiment(tmp_path, TINY_LSTM)
    exp.config.metadata.update({"out_gain": -3.5, "in_gain": 1.0})
    train.run(exp, resume=False)
    export_run(exp, settle_samples=0)
    exported = json.loads((exp.artifact_dir / "model.aidax").read_text())
    assert exported["out_gain"] == -3.5
    assert exported["in_gain"] == 1.0
    assert "out_gain" not in make_experiment(tmp_path / "b", TINY_LSTM).config.metadata


def test_edge_impulse_manifest_carries_linear_gain(tmp_path):
    from ei import train as ei_train

    rng = np.random.default_rng(3)
    windows = (rng.standard_normal((6, 500, 4)) * 0.05).astype(np.float32)
    ei_train.write_dataset(windows, windows[:2], 0, str(tmp_path))
    manifest = json.loads((tmp_path / "dataset" / "manifest.json").read_text())
    target = windows[:, :, -1]
    expected = 10 ** (-18 / 20) / np.sqrt(np.mean(target.astype(np.float64) ** 2))
    assert manifest["linear_gain"] == pytest.approx(expected, rel=1e-5)
