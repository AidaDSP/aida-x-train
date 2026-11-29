"""Tests for the training options that mirror the Neural Amp Modeler recipe."""

import pytest

from core.config import ConfigError, TrainingConfig


def test_scheduler_defaults_keep_previous_behaviour():
    t = TrainingConfig()
    assert t.scheduler == "plateau"
    assert t.weight_decay == 0.0
    t.validate()


@pytest.mark.parametrize(
    "field,value",
    [("scheduler", "cosine"), ("scheduler_gamma", 0.0), ("scheduler_gamma", 1.5), ("weight_decay", -1e-3)],
)
def test_invalid_options_rejected(field, value):
    t = TrainingConfig(**{field: value})
    with pytest.raises(ConfigError):
        t.validate()


def test_exponential_scheduler_decays_every_epoch():
    torch = pytest.importorskip("torch")
    from core.train import _build_scheduler

    t = TrainingConfig(scheduler="exponential", scheduler_gamma=0.9, learning_rate=1e-2)
    param = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.Adam([param], lr=t.learning_rate, weight_decay=3.17e-7)
    sched = _build_scheduler(opt, t)
    assert opt.param_groups[0]["weight_decay"] == pytest.approx(3.17e-7)
    for _ in range(3):
        opt.step()
        sched.step()
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-2 * 0.9**3)


def test_plateau_scheduler_holds_rate_while_improving():
    torch = pytest.importorskip("torch")
    from core.train import _build_scheduler

    t = TrainingConfig(scheduler="plateau", scheduler_patience=2)
    param = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.Adam([param], lr=t.learning_rate)
    sched = _build_scheduler(opt, t)
    for loss in (1.0, 0.9, 0.8, 0.7):
        sched.step(loss)
    assert opt.param_groups[0]["lr"] == pytest.approx(t.learning_rate)
