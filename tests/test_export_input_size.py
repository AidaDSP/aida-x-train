"""A model trained on audio plus knobs must declare that many inputs in the exported file."""

import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent))
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from helpers import TINY_LSTM, TINY_WAVENET, make_experiment  # noqa: E402

pytest.importorskip("torch")


def _export(tmp_path, model_config, input_channels):
    from core import train
    from core.export import run as export_run

    exp = make_experiment(tmp_path, model_config, input_channels=input_channels)
    train.run(exp, resume=False)
    export_run(exp, settle_samples=0)
    return json.loads((exp.artifact_dir / "model.aidax").read_text())


@pytest.mark.parametrize("unit_type", ["LSTM", "GRU"])
@pytest.mark.parametrize("input_channels", [1, 2, 3])
def test_recurrent_export_declares_the_input_channels(tmp_path, unit_type, input_channels):
    exported = _export(tmp_path, dict(TINY_LSTM, unit_type=unit_type), input_channels)

    assert exported["in_shape"][-1] == input_channels
    # the recurrent kernel has one row per input: that is what the plugin's loader reads
    assert len(exported["layers"][0]["weights"][0]) == input_channels


def test_wavenet_export_declares_the_input_channels(tmp_path):
    # a conditioned WaveNet takes the audio and the knob in its first layer array
    layer = dict(TINY_WAVENET["layers"][0], input_size=2)
    exported = _export(tmp_path, dict(TINY_WAVENET, layers=[layer]), 2)

    assert exported["in_shape"][-1] == 2
    assert exported["layers"][0]["condition_size"] == 2


def test_export_defaults_to_nc_model_license(tmp_path):
    exported = _export(tmp_path, TINY_LSTM, 1)
    assert exported.get("metadata", {}).get("license") == "CC BY-NC 4.0"

