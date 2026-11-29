"""End-to-end smoke tests on tiny synthetic data (CPU, a few seconds)."""

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent))

torch = pytest.importorskip("torch")

from helpers import TINY_LSTM, TINY_WAVENET, make_experiment  # noqa: E402


@pytest.mark.parametrize("context", [False, True])
def test_wavenet_trains_with_and_without_context_windows(tmp_path, context):
    from core import train

    exp = make_experiment(
        tmp_path, TINY_WAVENET, {"context_windows": context, "segment_length": 300}
    )
    summary = train.run(exp, resume=False)
    assert summary["best_loss"] == summary["best_loss"]  # not NaN
    assert exp.best_checkpoint.is_file()


@pytest.mark.parametrize("context", [False, True])
def test_lstm_trains_with_and_without_context_windows(tmp_path, context):
    from core import train

    exp = make_experiment(
        tmp_path, TINY_LSTM, {"context_windows": context, "segment_length": 300}
    )
    train.run(exp, resume=False)
    assert exp.best_checkpoint.is_file()


@pytest.mark.parametrize("sched", ["plateau", "exponential"])
def test_both_schedulers_run_and_resume(tmp_path, sched):
    from core import train

    exp = make_experiment(
        tmp_path, TINY_LSTM, {"scheduler": sched, "weight_decay": 1e-6}
    )
    train.run(exp, resume=False)
    exp.config.training.epochs = 3
    assert train.run(exp, resume=True)["epochs"] == 3


def test_nam_recipe_options_train_together(tmp_path):
    """MSE + MRSTFT, levelled target, context windows, exponential schedule, ESR selection."""
    pytest.importorskip("auraloss")
    from core import train

    cfg = dict(TINY_WAVENET, loss_functions={"mse": 1.0, "mrstft": 0.0005})
    exp = make_experiment(
        tmp_path,
        cfg,
        {
            "segment_length": 1400,
            "context_windows": True,
            "scheduler": "exponential",
            "scheduler_gamma": 0.993,
            "validation_metric": "esr",
        },
        linear_gain=1.5,
    )
    summary = train.run(exp, resume=False)
    assert summary["best_loss"] == summary["best_loss"]


NAM_LOSS = {"mse": 1.0, "mrstft": 0.0005}
RNN_LOSS = {"esr": 0.75, "dc": 0.25}


@pytest.mark.parametrize("arch", ["lstm", "wavenet"])
@pytest.mark.parametrize("recipe", ["rnn_loss", "nam_loss"])
@pytest.mark.parametrize("context", [False, True])
def test_loss_recipe_matrix_runs_for_every_architecture(tmp_path, arch, recipe, context):
    """Either loss recipe, on either family, with either windowing, raw test ESR at the end."""
    pytest.importorskip("auraloss")
    from core import evaluate, train

    base = TINY_LSTM if arch == "lstm" else TINY_WAVENET
    loss = RNN_LOSS if recipe == "rnn_loss" else NAM_LOSS
    cfg = dict(base, loss_functions=loss, pre_filt="awlp" if recipe == "rnn_loss" else "none")
    training = {
        "segment_length": 1400,
        "tbptt_interval": 1400,  # NAM does not truncate; also keeps mrstft meaningful
        "context_windows": context,
        "validation_metric": "esr",
    }
    exp = make_experiment(tmp_path, cfg, training, linear_gain=1.7)
    train.run(exp, resume=False)

    # Test is always scored the same way, whatever the training loss was.
    exp.config.model["loss_functions"] = {"esr": 1.0}
    result = evaluate.run(exp, split="val")
    assert result["esr"] == result["esr"] and result["esr"] > 0
