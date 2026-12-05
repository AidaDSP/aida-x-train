# aida-x-train

Training and export of neural audio models for real-time virtual analog emulation.

**Copyright (c) 2025 Aida DSP (Massimo Pennazio)**  
**SPDX-License-Identifier: MIT**

---

## Overview

`aida-x-train` trains neural networks that model non-linear audio devices—guitar
amplifiers, preamps, overdrive and distortion pedals—from recordings of their input
and output signals, exporting them for real-time execution in
[AIDA-X](https://github.com/AidaDSP/AIDA-X) and
[aidadsp-lv2](https://github.com/AidaDSP/aidadsp-lv2), both powered by the
[RTNeural](https://github.com/jatinchowdhury18/RTNeural) runtime engine.

### Supported Model Families

- **SimpleRNN** — Stacked recurrent layers (LSTM or GRU) followed by a linear mixer,
  optionally conditioned on external parameter channels (e.g. Gain, Tone, Volume knobs).
  Trained models export with **settled initial hidden states** computed on silence,
  eliminating startup clicks during preset switching.
- **WaveNet** — A feed-forward conditional WaveNet with summed skip connections,
  per-layer causal dilated convolutions, and input conditioning projections.
  Fully configurable at runtime, covering reference topologies such as:
  - **A1**: Two layer arrays with tanh activation, uniform kernel size 3,
    power-of-two dilations ($1, 2, 4, \dots, 512$), and a $1 \times 1$ dense head.
  - **A2**: A single layer array with LeakyReLU ($\alpha = 0.01$) activation, mixed
    per-layer kernel sizes (6 and 15), an irregular dilation schedule
    ($1, 3, 7, 17, 41, 101, 239$), and a dilated convolutional head (kernel size 16).

### Design Principles

- **Verified runtime correctness**: Model definitions and exports are validated
  against RTNeural down to floating-point precision ($1.11 \times 10^{-16}$).
- **Lean, idiomatic PyTorch**: Single-accelerator training focused on performance
  and simplicity: GPU-resident audio tensors, TF32 / AMP mixed precision, truncated BPTT,
  and robust checkpoint/resume on preemptible cloud instances.
- **Modular package architecture**: The core engine (`core/`) is completely decoupled
  from Edge Impulse cloud blocks (`ei/`) and the web interface (`grui/`).

---

## Repository Layout

```
aida-x-train/
├── core/                    # Core training library and CLI engine
│   ├── cli.py               # Standalone CLI entry point
│   ├── config.py            # JSON experiment schema parser and validation (v2)
│   ├── experiment.py        # Experiment directory management & phase tracking
│   ├── train.py             # GPU-resident training loop with TBPTT, AMP, and TF32
│   ├── evaluate.py          # ESR, SNR, and composite loss evaluation
│   ├── dataset/             # Dataset shaping, time-alignment, and synthetic generators
│   │   ├── prepare.py       # Alignment, normalization, and Reaper CSV split parsing
│   │   ├── signals.py       # Calibration signals and Kapitonov edge-of-breakup sweeps
│   │   ├── synthetic.py     # Multi-sensor EI Data Acquisition JSON generator
│   │   └── nam_utils.py     # Atkinson blip delay calibration
│   ├── models/              # PyTorch model definitions
│   │   ├── recurrent.py     # SimpleRNN (LSTM, GRU) with settled initial state
│   │   └── wavenet.py       # Configurable conditional WaveNet (A1 & A2 topologies)
│   ├── losses/              # Loss functions (ESR, DC, MSE, MSE_FFT, MRSTFT, PreEmph)
│   └── export/              # RTNeural .aidax JSON model exporter
├── ei/                      # Edge Impulse Custom Learning Block & Studio integration
│   ├── cli.py               # REST API CLI (create-project, prepare, upload, features, train, cancel, evaluate)
│   ├── train.py             # Custom block training entry point for Edge Impulse Studio
│   ├── parameters.json      # Custom block parameter UI schema
│   └── README.md            # Edge Impulse integration documentation
├── utils/                   # Data conversion and preparation utilities
│   └── dataset.py           # Pre-windowed CBOR/JSON dataset chunk generator for EI
├── grui/                    # Decoupled Gradio Web UI
│   ├── app.py               # Web interface calling core experiment workflows
│   └── compose.grui.yaml    # Docker Compose definition for local UI deployment
├── dataset/                 # Dataset tools and pre-crafted region marker CSVs
│   ├── csv/                 # Standard CSV region files (AIDA-X reference, NAM v1, v2, v3)
│   └── fetch_dataset.sh     # Academic dataset retrieval script
├── configs/                 # Model and experiment configuration templates
├── tests/                   # Unit, functional, and equivalence test suite
├── Dockerfile               # Production CUDA training container
└── Dockerfile.ei            # Edge Impulse custom block CUDA container
```

---

## "The Experiment" Workflow

The entire lifecycle is structured around a single self-contained experiment directory.
Phases share this directory, record their state, and are fully resumable:

```bash
# 1. Prepare raw audio into aligned, split tensors
python3 -m core prepare --config Configs/my_amp.json --experiment runs/my_amp

# 2. Validate model architecture and deployability (fast, no GPU required)
python3 -m core validate --experiment runs/my_amp

# 3. Train model with checkpointing and tensorboard logging
python3 -m core train --experiment runs/my_amp

# 4. Evaluate performance (raw ESR, SNR in dB, composite loss, and sorted per-region breakdown)
python3 -m core evaluate --experiment runs/my_amp

# Or evaluate against an external audio pair and CSV region file:
python3 -m core evaluate --experiment runs/my_amp \
  --input custom_in.wav --target custom_out.wav --csv regions.csv

# 5. Export RTNeural .aidax model with settled initial hidden states
python3 -m core export --experiment runs/my_amp
```

### Experiment Directory Structure

```
runs/my_amp/
├── config.json              # Resolved, reproducible experiment configuration
├── dataset/                 # Prepared .npy tensors, segments, and manifest
│   ├── x_train.npy, y_train.npy
│   ├── x_val.npy, y_val.npy
│   ├── x_test.npy, y_test.npy
│   └── manifest.json
├── checkpoints/             # Saved weights
│   ├── last.pt              # Resumable training state (optimizer, RNG, epoch)
│   └── best.pt              # Best checkpoint selected by validation loss
├── logs/                    # TensorBoard event files
├── artifacts/               # Exported .aidax models and evaluation reports
└── state.json               # Phase completion timestamps and metrics
```

### Phases Reference

| Phase | Purpose |
|---|---|
| `prepare` | Resamples, aligns (polarity-aware blip transient + proximity-anchored cross-correlation), optionally normalizes (disabled by default, configurable via `"normalization": true` in `model_config`), and splits recordings based on Reaper CSV region markers. |
| `validate` | Instantiates model and losses, checks parameter counts, and validates RTNeural runtime deployability. |
| `train` | Executes the training loop with TBPTT, AMP/TF32, AdamW, dynamic LR scheduling (with early stopping patience and min learning rate), and gradient clipping. |
| `evaluate` | Evaluates trained checkpoints on any audio split or custom external audio/CSV, reporting raw ESR, SNR (dB), composite losses, and a sorted per-region performance breakdown table. |
| `export` | Burns in recurrent states on 1 s silence and exports RTNeural `.aidax` models. |
| `edge-impulse` | Formats prepared audio into multi-channel Edge Impulse datasets. |
| `generate-input` | Generates excitation input audio WAV and Reaper CSV region markers for hardware reamping. |
| `generate-dataset`| Generates synthetic multi-axis JSON datasets across parameter grids with edge-of-breakup sweeps. |

---

## Datasets & Region Markers

`aida-x-train` supports standard amplifier reamping datasets via Reaper CSV region markers. Pre-crafted CSV marker files are located in `dataset/csv/`.

### Supported Standard Datasets

| Dataset | Sample Rate | Duration | Notes | Region CSV |
|---|---|---|---|---|
| **AIDA-X Reference** | 48 kHz | ~5m 02s | Official capture signal: blips, noise, NAM synthetic DI, and dynamic human guitar riffs. [Download input.wav (Google Drive)](https://drive.google.com/file/d/1TNpaPPc9tdCu6OA1VETWvufc7wG2nQTJ/view?usp=sharing) | `dataset/csv/aidax_reference.csv` |
| **NAM v1 / v1.1.1** | 48 kHz | ~2m 59s | Legacy NAM dataset (`v1_1_1.wav`) with 9s validation split at end. | `dataset/csv/nam_v1_1_1.csv` |
| **NAM v2.0.0** | 48 kHz | ~3m 11s | NAM v2 dataset (`v2_0_0.wav`) with 2x 9s validation splits and trailing blips. | `dataset/csv/nam_v2_0_0.csv` |
| **NAM v3.0.0** | 48 kHz | ~3m 10s | Modern standard NAM capture signal (`input.wav` / `v3_0_0.wav`) with 9s validation at start and end. | `dataset/csv/nam_v3_0_0.csv` |

### Generating Region CSV Files

To generate or re-create any standard region CSV file:
```bash
python3 -m core.dataset.csv_generators --format aidax --out dataset/csv/aidax_reference.csv
# Formats: aidax, nam_v1, nam_v2, nam_v3
```

---

## Configuration Schema (v1)

Experiments are specified via a single versioned JSON configuration:

```json
{
  "version": 1,
  "model_config": {
    "model": "SimpleRNN",
    "unit_type": "LSTM",
    "hidden_size": 16,
    "num_layers": 1,
    "loss_functions": { "esr": 0.75, "dc": 0.25 },
    "pre_filt": "awlp",
    "samplerate": 48000,
    "normalization": false
  },
  "params": {
    "n": 1,
    "datasets": [
      { "input": "in.wav", "target": "gain_02.wav", "params": { "gain": 0.2 } },
      { "input": "in.wav", "target": "gain_08.wav", "params": { "gain": 0.8 } }
    ],
    "csv": "regions.csv"
  },
  "training": {
    "epochs": 100,
    "learning_rate": 0.005,
    "batch_size": 64,
    "segment_length": 24000,
    "warmup_length": 100,
    "seed": 42,
    "precision": "fp16"
  },
  "metadata": {
    "name": "Vintage Lead Amp",
    "author": "Aida DSP",
    "gear_make": "Custom Tube Amp",
    "license": "CC BY-NC 4.0"
  }
}
```

### Key Configuration Notes
- **Named conditioning parameters**: External knobs are identified by name (e.g. `{"gain": 0.5}`) rather than raw positional indices, preventing misalignment across datasets.
- **Reaper CSV region integration**: Train/validation/test splits are parsed directly from DAW region markers. Disabled regions (`name_`) are ignored; composite markers (`val+test` or `test+val`) are allocated to both splits.
- **CLI overrides**: Any training parameter can be overridden from the CLI (e.g. `--epochs 200 --learning-rate 0.001 --precision bf16`).

---

## Models & Topologies

### SimpleRNN (LSTM / GRU)

Recurrent models are implemented via standard PyTorch `nn.LSTM` / `nn.GRU` primitives to leverage cuDNN fused kernels on NVIDIA hardware:

```json
{
  "model": "SimpleRNN",
  "unit_type": "LSTM",
  "hidden_size": 16,
  "num_layers": 1,
  "out_bias": false
}
```

- Input-to-output skip connections are not supported (removed): summing the dry input into the output comb-filters unless carefully calibrated.
- **Settled hidden state**: Recurrent models do not start from a zero vector in steady-state silence. During `export`, the network is run over 48,000 samples (1 s at 48 kHz) of silence. The resulting vectors ($h, c$) are embedded directly as trailing entries in the `.aidax` weight lists (`weights[3]` and `weights[4]`). When loaded by RTNeural, `reset()` restores this steady state immediately, preventing initialization clicks.

### WaveNet

A causal feed-forward conditional WaveNet stack using dilated convolutions and summed skip connections:

```json
{
  "architecture": "wavenet",
  "head_scale": 0.02,
  "layers": [
    {
      "input_size": 1,
      "channels": 16,
      "head_size": 8,
      "kernel_sizes": [3, 3, 3, 3, 3],
      "dilations": [1, 2, 4, 8, 16],
      "head_kernel_size": 1,
      "head_bias": false,
      "activation": "tanh"
    },
    {
      "input_size": 16,
      "channels": 8,
      "head_size": 1,
      "kernel_sizes": [3, 3, 3, 3, 3],
      "dilations": [1, 2, 4, 8, 16],
      "head_kernel_size": 1,
      "head_bias": true,
      "activation": "tanh"
    }
  ]
}
```

- **Array chaining validation**: Chaining between layer arrays is strictly verified: `layers[i].input_size == layers[i-1].channels` (residual bus) and `layers[i].channels == layers[i-1].head_size` (skip bus).
- **Deployability validation**: Activations (`tanh`, `leaky_relu`, `relu`, `sigmoid`), dilation profiles, and head structures are cross-checked against RTNeural's C++ engine capabilities before training.

---

## Loss Functions & Pre-Emphasis

Losses can be combined and weighted in configuration:

```json
"training": {
  "epochs": 400,
  "learning_rate": 0.005,
  "min_learning_rate": 1e-06,
  "early_stopping_patience": 20,
  "scheduler_patience": 20,
  "scheduler_factor": 0.5,
  "batch_size": 16,
  "segment_ms": 500.0,
  "segment_length": 24000,
  "warmup_length": 1000,
  "tbptt_interval": 2048,
  "seed": 42
}
```

- **`epochs`**: Maximum training cycles (default: 400).
- **`early_stopping_patience`**: Automatically stops training if validation loss does not improve for $N$ epochs (default: 20).
- **`min_learning_rate`**: Floor for learning rate reductions (default: `1e-6`).
- **`segment_ms` / `segment_length`**: Segment chunk length (derived dynamically from sample rate if `segment_ms` is supplied, e.g. 500 ms = 22,050 samples @ 44.1 kHz, 24,000 samples @ 48 kHz).
- **`warmup_length`**: Initial recurrent state burn-in samples before loss accumulation begins.
- **`tbptt_interval`**: Truncated backpropagation interval.

- **`esr`**: Error-to-Signal Ratio, normalized energy error.
- **`dc`**: DC offset penalty, penalizing low-frequency bias drift.
- **`mse` / `mse_fft`**: Mean squared error in time and spectral domains.
- **`mrstft`**: Multi-Resolution Short-Time Fourier Transform loss (via `auraloss`).
- **`pre_filt`**: Pre-emphasis filter bank applied to target and prediction prior to loss calculation:
  - `awlp`: A-weighting cascaded with a low-pass filter (Wright & Välimäki 2019), focusing training on human perceptual sensitivity.
  - `aw`: Standalone A-weighting.
  - `hp`: High-pass filtering.
  - `none`: Flat frequency weighting.

### Training WaveNets with the Neural Amp Modeler recipe

`configs/benchmarks/jvm_metal_snapshot_wavenet_nam.json` reproduces, mathematically, how Neural Amp Modeler trains its WaveNets. Each option can also be used on its own.

| Option | Where | NAM equivalent |
|---|---|---|
| `"loss_functions": {"mse": 1.0, "mrstft": 0.0005}`, `"pre_filt": "none"` | `model_config` | `mse_weight` 1.0 + `mrstft_weight` 0.0005. NAM trains on **MSE**, not ESR; ESR is only its validation figure |
| `"target_rms_dbfs": -18.0` (**default, all trainings**) | `model_config` | Training targets levelled to -18 dBFS RMS. MSE and MRSTFT are not scale invariant, so this keeps gradients comparable across captures. `prepare` stores the gain as `linear_gain` in `manifest.json` and leaves the data on disk untouched; training multiplies the targets by it in memory, `evaluate` divides the prediction by it and `export` divides it out of the output stage (`head_scale` for WaveNet, the dense layer for recurrent models), so the exported model keeps the amplifier's real gain. Set `null` to disable. Also applied by the Edge Impulse block |
| `"context_windows": true` | `training` | `nx`: every window is preceded by `receptive_field` samples of real audio from the same take, masked out of the loss. `segment_length` then counts only scored samples (NAM's `ny`, 8192) |
| `"scheduler": "exponential"`, `"scheduler_gamma": 0.993` | `training` | `ExponentialLR` per epoch (0.993 standard WaveNet, 0.994 packed) |
| `"weight_decay": 3.17e-7` | `training` | Adam weight decay used by the packed recipe |
| `"validation_metric": "esr"` | `training` | NAM selects checkpoints by plain ESR of the raw signals |

Playback trims: `"in_gain"` / `"out_gain"` (dB) in the config `metadata` block are written to the top level of the `.aidax`, where AIDA-X and aidadsp-lv2 read them. They balance loudness inside a model library and are independent of the target levelling above.

Not covered: NAM's "packed/slimmable" training of several widths in one container. Edge Impulse blocks do not yet expose these options.

---

## Edge Impulse Custom Learning Block

`aida-x-train` integrates natively with Edge Impulse Studio as a Custom Learning Block:

```
[EI Studio Dashboard]
       │
       ▼ (invokes container via Docker)
[ei/train.py]
       │
       ├── Reads binary .safetensors / .npy arrays (zero JSON overhead)
       ├── Extracts multi-axis parameters: [input_audio, param_1..N, target_audio]
       ├── Generates v2 config and executes core train & export phases
       │
       ▼
Produces model.aidax (RTNeural weights) + model.tflite (profiler stub) in /home/
```

### Excitation Audio Generation (`generate-input`)

To capture real hardware or analog gear, generate a standardized 24-bit PCM `.wav` excitation file and corresponding Reaper `.csv` region markers:

```bash
python3 -m core generate-input --out-wav input.wav --out-csv input.csv --samplerate 48000
```

The excitation audio includes:
- Timing calibration blips for automated delay compensation.
- Multitone logarithmic sine sweeps and white noise bursts for broad-spectrum excitation.
- Oleg Kapitonov's 15 edge-of-breakup calibration tones modulated with quadratic amplitude curves (`(i / (N - 1))^2`), systematically exercising the non-linear distortion onset.
- Standard 24-bit PCM WAV encoding: universally compatible with all audio DAWs and reamping interfaces.

### Synthetic Dataset Generation & Edge-of-Breakup Sweeps

A programmatic dataset generator creates multi-axis Edge Impulse Data Acquisition CBOR (or JSON) files across parameter grids with pre-windowed chunking:

```bash
# Generate pre-windowed CBOR chunks matching 500 ms window (default)
python3 -m core generate-dataset --out-directory ./synth_dataset --num-params 1 --format cbor

# Or generate JSON files
python3 -m core generate-dataset --out-directory ./synth_dataset --num-params 2 --format json
```

The generator produces logarithmic chirps modulated by an exponential/quadratic amplitude curve (`(t / T)^2`), engineered to systematically probe the non-linear **edge-of-breakup** transition in tube amplifier stages across dynamic ranges and frequencies. This methodology is inspired by Oleg Kapitonov's *tubeAmp-Designer*. Files adhere strictly to the fixed 4-sensor schema (`[input_audio, param_0, param_1, target_audio]`) and are pre-windowed to avoid cloud DSP generation bottlenecks.

### Audio Fidelity and Edge Impulse Storage Format

Edge Impulse processes and stores audio without any lossy perceptual codecs:

- **Zero Lossy Audio Compression**: Edge Impulse does **not** compress audio using lossy codecs (such as MP3, AAC, or Opus) at any point in the pipeline. Audio fidelity is strictly maintained throughout ingestion, feature caching, and training.
- **Data Acquisition Ingestion**: Datasets can be ingested either as uncompressed PCM WAV files or via the multi-axis Data Acquisition JSON format containing raw time-series floating-point arrays. Network transport compression (such as gzip `.json.gz` or CBOR) operates at the container level and is bit-for-bit **lossless**.
- **Raw Data DSP Feature Storage**: When the Edge Impulse Raw Data DSP block generates the feature cache for the custom learning block, it emits uncompressed IEEE 754 32-bit floating-point arrays (`X_split_train.npy` and `X_split_test.npy` or HuggingFace `.safetensors`).
- **Dynamic Range & Micro-transients**: The training container ingests these FP32 arrays directly into GPU memory, ensuring $>140\text{ dB}$ SNR dynamic range and preserving subtle micro-transients, dynamic sag, and non-linear harmonic saturation without quantization distortion.

---

## Gradio Web UI

A standalone web application is provided in `grui/`:

```bash
# Launch directly
python3 grui/app.py

# Or run via Docker Compose
docker compose -f grui/compose.grui.yaml up
```

The UI is decoupled from the training engine: it constructs valid v2 configurations and invokes the core CLI workflows, preventing interface drift.

---

## Verification & Status

| Subsystem | Components | Verification Status |
|---|---|---|
| **Core CLI & Orchestrator** | `cli.py`, `config.py`, `experiment.py` | Verified (schema validation, phase checkpoints, idempotent resume) |
| **Recurrent Models** | `SimpleRNN` (LSTM, GRU) | Verified (cuDNN fused kernels, steady-state silence burn-in) |
| **WaveNet Engine** | `WaveNet` (A1, A2 topologies) | Verified against RTNeural NumPy reference to **1.11e-16** |
| **Dataset & Alignment** | `prepare.py`, `signals.py`, `synthetic.py` | Verified (blip transient detection, cross-correlation, Reaper CSV parsing) |
| **Loss Framework** | `esr`, `dc`, `mse`, `mrstft`, `pre_filt` | Verified on CUDA and CPU |
| **Export Subsystem** | `export/` | Verified (`.aidax` output, recurrent steady-state weights, WaveNet flat weights) |
| **Edge Impulse** | `ei/train.py`, `ei/upload.py`, `Dockerfile.ei` | Verified end-to-end on Edge Impulse cloud (Tesla T4) |
| **Web UI** | `grui/app.py`, `compose.grui.yaml` | Verified decoupled execution |

---

## Credits & Acknowledgments

This project builds directly upon pioneering work across the audio DSP and neural modeling open-source community:

- **Alec Wright**: For foundational research in real-time neural guitar amplifier emulation, the perceptual `awlp` loss formulation, and the original [Automated-GuitarAmpModelling](https://github.com/Alec-Wright/Automated-GuitarAmpModelling) repository that catalyzed open-source virtual analog modeling.
- **Jatin Chowdhury**: For creating [RTNeural](https://github.com/jatinchowdhury18/RTNeural), the lightweight, highly optimized, multi-backend (Eigen, XSIMD, STL) real-time neural network inference engine that powers AIDA-X across embedded platforms and desktop DAWs.
- **Filipe Coelho (falkTX)**: For outstanding architectural guidance, plugin integration expertise, and tireless support across [aidadsp-lv2](https://github.com/AidaDSP/aidadsp-lv2) and the [AIDA-X](https://github.com/AidaDSP/AIDA-X) cross-platform plugin ecosystem (powered by DPF).
- **Steven Atkinson**: For [neural-amp-modeler (NAM)](https://github.com/sdatkinson/neural-amp-modeler), calibration transient detection heuristics, and advancing deep learning for guitar tone.
- **Oleg Kapitonov**: For [tubeAmp-Designer](https://github.com/olegkapitonov/tubeAmp-Designer.git) and the edge-of-breakup non-linear test excitation methodologies.

---

## Academic References

The architectures, losses, and signal generation methods are based on published literature:

### Recurrent Audio Modeling & Perceptual Loss
1. **Wright, Damskägg & Välimäki**, *Real-Time Guitar Amplifier Emulation with Deep Learning*, Applied Sciences 10(3):766, 2020. [DOI: 10.3390/app10030766](https://www.mdpi.com/2076-3417/10/3/766). Reference code: [Automated-GuitarAmpModelling](https://github.com/Alec-Wright/Automated-GuitarAmpModelling).
2. **Wright & Välimäki**, *Perceptual Loss Function for Neural Modelling of Audio Systems*, arXiv:1911.08922, 2019. [arXiv:1911.08922](https://arxiv.org/abs/1911.08922). (Source of the `awlp` A-weighting + low-pass filter cascade).

### Feed-Forward WaveNet Architectures
3. **van den Oord et al.**, *WaveNet: A Generative Model for Raw Audio*, arXiv:1609.03499, 2016. [arXiv:1609.03499](https://arxiv.org/abs/1609.03499).
4. **Rethage, Pons & Serra**, *A WaveNet for Speech Denoising*, ICASSP 2018. [IEEE: 10.1109/ICASSP.2018.8462068](https://ieeexplore.ieee.org/document/8462068).
5. **Damskägg, Juvela, Thuillier & Välimäki**, *Deep Learning for Tube Amplifier Emulation*, ICASSP 2019. [IEEE: 10.1109/ICASSP.2019.8683344](https://ieeexplore.ieee.org/document/8683344).

### Test Signal Calibration & Edge-of-Breakup Sweeps
6. **Kapitonov, Oleg**, *tubeAmp-Designer*, 2020. [GitHub Repository](https://github.com/olegkapitonov/tubeAmp-Designer.git) (GPL-3.0). Source of inspiration for calibration signal generation and sweeps modulated with an exponential amplitude curve engineered to stimulate amplifier edge-of-breakup non-linearities.

### Delay Calibration
7. **Atkinson, Steven**, *neural-amp-modeler*, 2022. MIT License. Reference blip calibration transient detection algorithm (`_calibrate_delay_v1`).

---

## License

### Source Code License
The `aida-x-train` codebase is released under the **MIT License**. See file headers for individual module attributions.

### Model License
The model weights and exported `.aidax` artifacts represent captures of physical hardware. By default, exported models are released under the Non-Commercial license **CC BY-NC 4.0** (Creative Commons Attribution-NonCommercial 4.0 International) unless explicitly configured by the user via the `metadata.license` field in the experiment configuration.
