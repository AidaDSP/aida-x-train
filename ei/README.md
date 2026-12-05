# Edge Impulse Integration

This directory contains the Edge Impulse integration and custom learning block for `aida-x-train`.

## Project Setup

To get started with Edge Impulse Studio:

1. **Visit the Reference Project**:
   Open the official AIDA-X reference project on Edge Impulse Studio:
   [https://studio.edgeimpulse.com/studio/836188](https://studio.edgeimpulse.com/studio/836188)

2. **Clone the Project**:
   Click the **"Clone this project"** button in the top-right corner.
   *(This will also guide you through creating a free Edge Impulse account if you do not already have one).*

3. **Get Your Project ID**:
   Once cloned, Edge Impulse will create a copy under your account and assign it a unique project ID (`<user-prj-id>`), visible in your browser address bar: `https://studio.edgeimpulse.com/studio/<user-prj-id>`.

4. **Generate an Admin API Key**:
   Navigate to your project keys page at:
   `https://studio.edgeimpulse.com/studio/<user-prj-id>/keys`
   - Click **"Add new API key"**.
   - Select the **"Admin"** role.
   - Check **"Set as development key"**.
   - Copy the generated API key.

5. **Set Environment Variables**:
   ```bash
   export EI_STUDIO_API_KEY=<user-api-key>
   export EI_PROJECT_ID=<user-prj-id>
   ```

---

## Running Training via CLI

Once your cloned project is set up, `ei.cli` automates the entire cloud pipeline:
- Auto-detects the Raw Data DSP block and the custom AIDA-X learning block in your impulse.
- Configures input sensor axes to match your experiment config parameters (`input_audio`, `param_0..N`, `target_audio`).
- Prepares and uploads dataset segments to Edge Impulse cloud storage.
- Triggers cloud DSP feature extraction.
- Launches the PyTorch training container on Edge Impulse GPU nodes (Tesla T4).
- Monitors training progress and downloads the trained `model.aidax` artifact.

> **Human Intervention**: None is required during normal execution. Because you cloned the reference project, the impulse already has the Raw Data DSP block and custom AIDA-X learn block wired. We recommend not to alter the Impulse manually in the Studio. For suggestions or questions, please open an issue in this repository.

### Full Pipeline (One Command)

```bash
python3 -m ei.cli run \
    --config configs/snapshot_lstm16_1.json \
    --experiment runs/my_experiment
```

### Step by Step

```bash
# 1. Set DSP axes to match config param count
python3 -m ei.cli configure-dsp --config configs/snapshot_lstm16_1.json

# 2. Generate EI JSON dataset from recordings
python3 -m ei.cli prepare \
    --config     configs/snapshot_lstm16_1.json \
    --experiment runs/my_experiment

# 3. Upload JSON files to EI
python3 -m ei.cli upload --experiment runs/my_experiment

# 4. Trigger DSP feature generation and wait
python3 -m ei.cli generate-features

# 5. Start training job (all hyperparams from config)
python3 -m ei.cli train --config configs/snapshot_lstm16_1.json

# 6. Poll until done
python3 -m ei.cli status --job-id <id> --poll

# 7. Download model.aidax
python3 -m ei.cli download --experiment runs/my_experiment
```

---

## Hyperparameters

All 17 parameters in `parameters.json` are passed via `customParameters` in the
training API call and read from `sys.argv` by `train.py`. They are derived
automatically from the experiment config by `ei/cli.py:_config_to_custom_params`:

| parameter | source in config |
|---|---|
| `epochs` | `training.epochs` |
| `learning-rate` | `training.learning_rate` |
| `min-learning-rate` | `training.min_learning_rate` |
| `early-stopping-patience` | `training.early_stopping_patience` |
| `model-type` | `model_config.unit_type` |
| `hidden-size` | `model_config.hidden_size` |
| `n-layers` | `model_config.num_layers` |
| `esr-weight` | `model_config.loss_functions.esr` |
| `dc-weight` | `model_config.loss_functions.dc` |
| `pre-filt` | `model_config.pre_filt` |
| `samplerate` | `model_config.samplerate` |
| `normalization` | `model_config.normalization` |
| `batch-size` | `training.batch_size` |
| `segment-length` | `training.segment_length` |
| `warmup-length` | `training.warmup_length` |
| `tbptt-interval` | `training.tbptt_interval` |
| `n-params` | `params.n` |

Target levelling: the block automatically levels training targets to -18 dBFS RMS
(`linear_gain` in the dataset manifest) and compensates that gain in the
exported model's output stage, identical to the local pipeline.

---

## Data Flow & Ingestion Format

```
real recordings (WAV + CSV)
      ↓  ei/cli.py prepare   (utils/dataset.py:generate_edge_impulse_dataset)
EI Data Acquisition JSON files   ← one per segment per dataset entry
      ↓  ei/cli.py upload    (EI ingestion API)
EI Studio raw data store
      ↓  ei/cli.py generate-features  (EI DSP block, POST /jobs/generate-features)
X_split_{train,test}.npy   ← (n_windows, window_samples * n_sensors) float32
      ↓  EI passes these to ei/train.py at job start
model.aidax
      ↓  ei/cli.py download
local artifacts/
```

The JSON format follows the Edge Impulse Data Acquisition specification:

```json
{
  "protected": {"ver": "v1", "alg": "HS256", "iat": 1234567890},
  "signature": "0000...0000",
  "payload": {
    "device_name": "AIDA-X_CAPTURE",
    "device_type": "AIDA-X_TRAINER",
    "interval_ms": 0.02267573696145124,
    "sensors": [
      {"name": "input_audio", "units": "wav"},
      {"name": "param_0",     "units": "scalar"},
      {"name": "target_audio","units": "wav"}
    ],
    "values": [[x0, p0, y0], [x1, p0, y1], ...]
  }
}
```

Sensor layout: `[input_audio, param_0 ... param_n, target_audio]`.
For a snapshot model (`n=0`), only `input_audio` and `target_audio` are present.

---

## Files

| file | purpose |
|------|---------|
| `train.py` | Container entrypoint — EI calls this when a training job starts |
| `cli.py` | Local CLI — drives the full EI pipeline from an experiment config via API |
| `upload.py` | Low-level upload helper (used by `cli.py upload`) |
| `parameters.json` | EI block parameter schema (all 17 params exposed in Studio UI) |

---

## Appendix: Block IDs and Custom Overrides

By default, `ei.cli` automatically detects the DSP block and learn block IDs directly from the Edge Impulse project impulse.

If you have multiple DSP or custom learning blocks in a single project, you can inspect their IDs:

```bash
python3 - <<'EOF'
import os, json, urllib.request
API_KEY = os.environ["EI_STUDIO_API_KEY"]
PID     = os.environ["EI_PROJECT_ID"]
req = urllib.request.Request(
    f"https://studio.edgeimpulse.com/v1/api/{PID}/impulse",
    headers={"x-api-key": API_KEY}
)
with urllib.request.urlopen(req) as r:
    imp = json.loads(r.read())["impulse"]
print("DSP blocks:")
for b in imp.get("dspBlocks", []):
    print(f"  id={b['id']}  type={b.get('type')}  name={b.get('name','')}")
print("Learn blocks:")
for b in imp.get("learnBlocks", []):
    print(f"  id={b['id']}  type={b.get('type')}  name={b.get('name','')}")
EOF
```

And explicitly set environment variable overrides if desired:

```bash
export EI_DSP_BLOCK_ID=35
export EI_LEARN_BLOCK_ID=42
```

### Docker Image Reference

- Image: `aidadsp/aida-x-train-ei:latest`
- Built from: `Dockerfile.ei`
- Entrypoint: `ei/train.py`
- Reference project: [https://studio.edgeimpulse.com/studio/836188](https://studio.edgeimpulse.com/studio/836188)
