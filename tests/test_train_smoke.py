"""End-to-end smoke tests on tiny synthetic data (CPU, a few seconds)."""

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent))

torch = pytest.importorskip("torch")

from helpers import TINY_LSTM, TINY_WAVENET, make_experiment  # noqa: E402


@pytest.mark.parametrize("context", [False, True])
def test_wavenet_trains_with_and_without_receptive_field_context(tmp_path, context):
    from core import train

    exp = make_experiment(
        tmp_path, TINY_WAVENET, {"receptive_field_context": context, "segment_length": 300}
    )
    summary = train.run(exp, resume=False)
    assert summary["best_loss"] == summary["best_loss"]  # not NaN
    assert exp.best_checkpoint.is_file()


def test_lstm_ignores_receptive_field_context(tmp_path):
    from core import train

    exp = make_experiment(tmp_path, TINY_LSTM, {"receptive_field_context": True})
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
            "receptive_field_context": True,
            "scheduler": "exponential",
            "scheduler_gamma": 0.993,
            "validation_metric": "esr",
        },
        target_scale=1.5,
    )
    summary = train.run(exp, resume=False)
    assert summary["best_loss"] == summary["best_loss"]
