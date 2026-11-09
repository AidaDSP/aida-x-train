# aida-x-train

Training and export of neural audio models for real-time use.

**Copyright (c) 2025 Aida DSP (Massimo Pennazio)**
**SPDX-License-Identifier: MIT**

> **Status: refactor in progress.** The `aida_x_train` package is replacing the
> flat `train.py` script. Model, loss and config layers are implemented and
> tested; the `prepare`, `train`, `evaluate` and `export` phases are not yet.
> See [Status](#status). The original Edge Impulse entry point (`train.py`)
> still works unchanged.

## Overview

This project trains neural networks that model non-linear audio devices -
guitar amplifiers, pedals, preamps - from a recording of their input and
output, and exports them to run in real time in
[AIDA-X](https://github.com/AidaDSP/AIDA-X) and
[aidadsp-lv2](https://github.com/AidaDSP/aidadsp-lv2), both of which use
[RTNeural](https://github.com/jatinchowdhury18/RTNeural) as their engine.

Two model families are supported:

- **SimpleRNN** - one or more LSTM or GRU layers followed by a linear mixer.
  Small, cheap, and the usual choice for amplifier modelling.
- **WaveNet** - a feed-forward conditional WaveNet with summed skip
  connections. Fully configurable, so new topologies are a config change rather
  than a code change.

Design goals, in order: correctness that is **verified against the runtime
engine**, a minimal and readable plain-PyTorch implementation, and a CLI that
runs unchanged on a laptop, a local CUDA box or a managed training service.

### Why plain PyTorch

No PyTorch Lightning. Its value is multi-GPU/multi-node training and a callback
ecosystem; neither applies to single-accelerator audio regression, and both
cost readability. What Lightning would have provided is implemented
deliberately instead: mixed precision, TF32, truncated BPTT, and
checkpoint/resume (which matters most, since cheap cloud capacity is
preemptible).

## The Experiment

The whole workflow is one *experiment*: a directory plus a config file. Phases
share that directory, each records its completion, and each can be resumed
rather than restarted.

```bash
aida-x-train prepare  --config Configs/my_amp.json --experiment runs/my_amp
aida-x-train validate --experiment runs/my_amp
aida-x-train train    --experiment runs/my_amp
aida-x-train evaluate --experiment runs/my_amp --esr-over-time
aida-x-train export   --experiment runs/my_amp
```

```
runs/my_amp/
    config.json      resolved config, written by the first phase to run
    dataset/         prepared tensors and split metadata
    checkpoints/     last.pt (resumable) and best.pt
    logs/            tensorboard event files
    artifacts/       exported models and reports
    state.json       which phases have completed
```

| phase | does |
|---|---|
| `prepare` | recordings to an aligned, split dataset |
| `validate` | builds the model and loss, reports deployability - **no GPU needed** |
| `train` | trains, checkpointing as it goes |
| `evaluate` | ESR/SNR, and optionally an ESR-vs-time track |
| `export` | writes a model file for the runtime engine |
| `edge-impulse` | packages the dataset for Edge Impulse (never implicit) |

Run `validate` before committing GPU hours: it catches an unbuildable model, an
unknown loss, or a topology that trains fine but cannot be deployed.

## Configuration

One versioned json file fully describes an experiment, so a run can be
reproduced or resumed from it alone. Command line flags override individual
fields; the resolved config is written into the experiment directory.

```json
{
  "version": 2,
  "model_config": {
    "model": "SimpleRNN",
    "unit_type": "LSTM",
    "hidden_size": 16,
    "num_layers": 1,
    "skip_con": 1,
    "loss_functions": { "esr": 0.75, "dc": 0.25 },
    "pre_filt": "awlp",
    "samplerate": 48000
  },
  "params": {
    "n": 1,
    "datasets": [
      { "input": "in.wav", "target": "gain_01.wav", "params": { "gain": 0.1 } },
      { "input": "in.wav", "target": "gain_05.wav", "params": { "gain": 0.5 } }
    ],
    "csv": "regions.csv"
  },
  "training": { "epochs": 100, "learning_rate": 0.005, "seed": 42 },
  "metadata": { "name": "My Amp", "gear_make": "...", "license": "CC BY-ND 4.0" }
}
```

Notes:

- **Parameters are named**, not positional, so the file is self-documenting and
  insensitive to ordering. Every dataset entry must use the same names, or the
  conditioning vector would not be well defined; this is checked on load.
- **`training` lives in the config**, not only on the command line, so that an
  experiment is resumable and the artefact records how it was produced.
- `csv` points at a region-marker file (Reaper's export format) defining the
  train/validation/test split, so a split is explicit and reproducible rather
  than a ratio.

### Training options

`epochs`, `learning_rate`, `batch_size`, `segment_length`, `warmup_length`,
`tbptt_interval`, `seed`, `checkpoint_every`, `early_stopping_patience`,
`precision` (`off`/`fp16`/`bf16`), `allow_tf32`, `deterministic`.

`warmup_length` is the number of samples processed before the loss starts
accumulating, letting the recurrent state settle; `deterministic` makes runs
bit-reproducible at a cost in speed.

## Models

### SimpleRNN

```json
{ "model": "SimpleRNN", "unit_type": "LSTM", "hidden_size": 16,
  "num_layers": 1, "skip_con": 1, "out_bias": false, "dropout": 0.0 }
```

`nn.LSTM` / `nn.GRU` are used directly rather than hand-written cells, so
cuDNN's fused kernels apply.

`skip_con` passes input channels around the network and adds them to its
output. This is a **host-side** operation: the runtime engine runs the network
only, so a host applying it must do so itself.

### WaveNet

A stack of *layer arrays*. Each layer applies a causal dilated convolution,
adds a 1x1 projection of the conditioning signal, applies an activation,
accumulates into a summed skip bus, and passes a 1x1 projection on as a
residual. Each array ends with a convolution that re-channels the skip bus.

```json
{ "architecture": "wavenet", "head_scale": 0.02,
  "layers": [
    { "input_size": 1,  "channels": 16, "head_size": 8,
      "kernel_size": 3, "dilations": [1,2,4,8,16,32,64,128,256,512],
      "head_kernel_size": 1, "head_bias": false, "activation": "tanh" },
    { "input_size": 16, "channels": 8,  "head_size": 1,
      "kernel_size": 3, "dilations": [1,2,4,8,16,32,64,128,256,512],
      "head_kernel_size": 1, "head_bias": true,  "activation": "tanh" }
  ] }
```

Everything is configurable: per-layer `kernel_sizes` (or a scalar `kernel_size`
applied to all), arbitrary `dilations` (not only powers of two), the output
head's kernel size, dilation and bias, and the activation.

**Consecutive arrays are linked twice over**, and both links are validated on
construction:

- `layers[i].input_size` must equal `layers[i-1].channels` - the residual
  stream of one array is the input of the next;
- `layers[i].channels` must equal `layers[i-1].head_size` - the skip bus of one
  array is accumulated into the next.

### Deployable vs research-only

The trainer can express topologies the runtime engine cannot represent, such as
gated activations. These are allowed for research but are **refused at export**,
naming the offending option. `validate --require-deployable` fails early, and
`export --allow-undeployable` overrides deliberately.

## Losses

Losses are selected and weighted from the config, so a run can combine any
number of them:

```json
"loss_functions": { "esr": 0.75, "dc": 0.25 },
"pre_filt": "awlp"
```

Available: `esr` (error-to-signal ratio), `dc` (constant offset), `mse`,
`mse_fft`, `mrstft` (multi-resolution STFT, via auraloss). Terms are reported
individually as well as combined, because a good total can hide a bad term.

`pre_filt` applies a pre-emphasis filter to both signals before the loss:
`awlp` (A-weighting in cascade with a low pass) follows Wright & Välimäki 2019
and is the usual choice for amplifier modelling; `aw`, `hp`, `fd` and `none`
are also available.

## Initial state and prewarming

A trained network's response to silence is **not zero**. A model whose state
has merely been zeroed therefore produces an incorrect transient until it has
run long enough to settle - audible as a click when switching presets.

- For **recurrent** models the state settles only asymptotically. `export`
  computes it by running the trained model on 1 s of silence and stores it with
  the weights, so a host can start from it directly. It must be computed on
  silence: the state at the end of training corresponds to the last batch and
  would be arbitrary.
- For **WaveNet** there is no hidden state; the delay lines are a function of
  past input, and feeding `receptive_field` samples of silence reaches the
  settled state exactly. Nothing needs to be stored.

## Gradio UI

A browser UI for driving the workflow lives in `gradio-ui.py`. It is being
reworked to build a config and call this library rather than containing
training logic of its own, so that the CLI and the UI cannot drift apart.

Audio capture has been removed: supporting sound devices across operating
systems proved not to be worth the maintenance, and recording is better done in
a DAW. The UI takes recordings as files.

## Edge Impulse

Edge Impulse support is integrated cleanly. A lightweight wrapper `ei_train.py` serves as the entry point for the Edge Impulse **Custom Learning Block**.

```bash
python ei_train.py --data-directory DIR --epochs 100 \
                   --learning-rate 0.001 --out-directory OUT --model-type GRU
```

This wrapper receives `.safetensors` files from Edge Impulse, extracts the multi-parameter axes without JSON parsing overhead, maps the parameters to a v2 config, and calls the native `cli.py` workflow. It completely replaces the standard `keras-regression` block without polluting the strict training code.

Additionally, a synthetic dataset generator is available to test parameter mappings and create custom datasets in the Edge Impulse JSON Data Acquisition format:

```bash
aida-x-train generate-dataset --out-directory ./synth_dataset
```

## Status

| component | state |
|---|---|
| `config.py`, `experiment.py` | implemented, tested |
| `cli.py` | implemented |
| `models/wavenet.py` | implemented, **verified to 1.11e-16 against RTNeural's reference implementation** |
| `models/recurrent.py` | implemented, tested (LSTM + GRU, settled state) |
| `losses/` | implemented, tested |
| `prepare`, `train`, `evaluate` | implemented |
| `export` | **not implemented yet** |

### Verification

Correctness is checked against the runtime engine, not only against itself:

```bash
PYTHONPATH=/path/to/RTNeural/python python3 Tests/test_wavenet_reference.py
```

This builds a model with RTNeural's NumPy reference implementation - itself
validated against the C++ engine - copies its weights into the PyTorch model,
and asserts the outputs agree. They currently agree to **1.11e-16**. A real
shipped model's geometry also reproduces its exact parameter count (13,802) and
receptive field (4,092).

```bash
python3 -m pytest Tests/
```

The WaveNet equivalence check needs `RTNeural/python` on `PYTHONPATH`;
`Tests/` also contains older standalone scripts that are not pytest tests.

## Installation

```bash
pip install torch numpy scipy auraloss soundfile
```

Python 3.9+. A CUDA build of PyTorch is recommended for training.

## Academic references

The architectures and loss functions here come from published work.

**Recurrent models**

1. **Wright, Damskägg & Välimäki**, *Real-Time Guitar Amplifier Emulation with
   Deep Learning*, Applied Sciences 10(3):766, 2020.
   https://www.mdpi.com/2076-3417/10/3/766
   Establishes recurrent networks for real-time amplifier modelling and
   compares them against convolutional alternatives.

2. **Wright & Välimäki**, *Perceptual Loss Function for Neural Modelling of
   Audio Systems*, arXiv:1911.08922, 2019. https://arxiv.org/abs/1911.08922
   Introduces ESR loss with pre-emphasis filtering, including the A-weighting
   filter used by `pre_filt: awlp`. Improves perceived quality at no runtime
   cost.

**WaveNet**

3. **van den Oord et al.**, *WaveNet: A Generative Model for Raw Audio*,
   arXiv:1609.03499, 2016. Dilated causal convolutions, summed skip
   connections, and local conditioning on an auxiliary signal.

4. **Rethage, Pons & Serra**, *A WaveNet for Speech Denoising*, ICASSP 2018.
   Makes the network feed-forward - a discriminative regressor rather than a
   generative model - which is what makes it usable here.

5. **Damskägg, Juvela, Thuillier & Välimäki**, *Deep Learning for Tube
   Amplifier Emulation*, ICASSP 2019. Applies the feed-forward WaveNet to
   virtual-analog circuit modelling.

The WaveNet implementation is written to be general rather than to reproduce
any one published configuration; particular choices of activation, dilation
schedule, kernel sizes and head shape recover the variants used in practice.

## License

MIT. See the license identifiers in the source headers.
