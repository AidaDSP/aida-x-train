"""Tests for extended training options (context windows, exponential scheduler, weight decay)."""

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


def _ramp(n):
    torch = pytest.importorskip("torch")
    return torch.arange(n, dtype=torch.float32).reshape(n, 1)


def test_segment_without_context_matches_previous_behaviour():
    from core.train import _segment

    x = _ramp(100)
    xs, ys = _segment(x, x.clone(), 10, [60, 40])
    assert xs.shape == (10, 10, 1)
    assert xs[:, 0, 0].tolist() == list(range(10))
    assert xs[:, 6, 0].tolist() == list(range(60, 70))


def test_segment_context_is_real_audio_from_same_piece():
    from core.train import _segment

    x = _ramp(100)
    # pieces [0,60) and [60,100); window = 10 + 4 of context, stride 10.
    xs, ys = _segment(x, x.clone(), 10, [60, 40], context=4)
    # piece 0: (60-4)//10 = 5 windows, piece 1: (40-4)//10 = 3 windows
    assert xs.shape == (14, 8, 1)
    assert xs[:, 0, 0].tolist() == list(range(0, 14))
    assert xs[:, 1, 0].tolist() == list(range(10, 24))
    # First window of the second piece must start inside that piece.
    assert xs[0, 5, 0].item() == 60
    # No window crosses the join at sample 60.
    for i in range(xs.shape[1]):
        col = xs[:, i, 0]
        assert not (col.min() < 60 <= col.max())


def test_segment_drops_pieces_shorter_than_window():
    from core.train import _segment

    x = _ramp(50)
    xs, _ = _segment(x, x.clone(), 10, [10, 40], context=4)
    assert xs.shape[1] == 3  # the 10-sample piece cannot supply 10 + 4


def test_context_prefix_is_masked_from_loss():
    torch = pytest.importorskip("torch")
    from core.train import _validate
    from core.config import TrainingConfig

    class Echo(torch.nn.Module):
        """Feed-forward stand-in whose first `context` outputs are garbage."""

        receptive_field = 3

        def forward(self, x):  # (batch, channels, seq)
            out = x.clone()
            out[..., :3] = 1.0e3
            return out

    class Mse:
        def compute(self, out, tgt):
            return (torch.mean((out - tgt) ** 2), {})

    x = torch.randn(13, 2, 1)
    cfg = TrainingConfig(batch_size=2)
    with_mask = _validate(Echo(), Mse(), x, x.clone(), cfg, False, "cpu", 0.0, 3)
    without = _validate(Echo(), Mse(), x, x.clone(), cfg, False, "cpu", 0.0, 0)
    assert with_mask == pytest.approx(0.0, abs=1e-12)
    assert without > 1.0


def test_validation_metric_esr_is_plain_error_to_signal_ratio():
    torch = pytest.importorskip("torch")
    from core.train import _validate

    class Gain(torch.nn.Module):
        receptive_field = 0

        def forward(self, x):
            return 0.5 * x

    class Boom:
        def compute(self, out, tgt):
            return (torch.tensor(123.0), {})

    x = torch.randn(32, 3, 1)
    cfg = TrainingConfig(batch_size=3, validation_metric="esr")
    # prediction = 0.5 * x against target x: ESR = 0.25 whatever the criterion says.
    assert _validate(Gain(), Boom(), x, x.clone(), cfg, False, "cpu", 0.0, 0) == pytest.approx(0.25, rel=1e-5)
    cfg.validation_metric = "loss"
    assert _validate(Gain(), Boom(), x, x.clone(), cfg, False, "cpu", 0.0, 0) == pytest.approx(123.0)


def test_invalid_validation_metric_rejected():
    with pytest.raises(ConfigError):
        TrainingConfig(validation_metric="mse").validate()
