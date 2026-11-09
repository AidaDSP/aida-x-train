# Edge Impulse Integration

This directory contains the Edge Impulse compatibility layer for aida-x-train.

## Files

| file | purpose |
|------|---------|
| `train.py` | Container entrypoint — EI calls this when a training job starts |
| `upload.py` | Upload a dataset directory to an EI project |
| `dataset.py` | EI dataset preparation phase (used by the CLI `ei` subcommand) |
| `parameters.json` | EI block parameter schema (exposed in Studio UI) |

---

## Prerequisites

```
export EI_STUDIO_API_KEY=<your project-level API key>
export EI_PROJECT_ID=836188
```

The API key lives in Studio → Project → Dashboard → Keys → Add new API key.
All API calls that update the project (DSP axes, uploads) must go through
`ssh firmino` because the workspace container blocks `studio.edgeimpulse.com`.

---

## Workflow overview

```
1. Configure DSP block axes
2. Generate (or record) a dataset
3. Upload dataset to EI
4. Start training from Studio UI   ← manual step, API not available on free plan
5. Download model.aidax from job artifacts
```

---

## 1. Configure DSP block axes

The Raw Data DSP block must know the sensor axes so it preserves all channels.
Run once per project (or after adding/removing parameters):

```bash
ssh firmino python3 - << 'EOF'
import urllib.request, json, os

API_KEY    = os.environ["EI_STUDIO_API_KEY"]
PROJECT_ID = os.environ.get("EI_PROJECT_ID", "836188")
DSP_BLOCK  = 35   # Raw Data block ID — check Studio → Impulse Design → DSP block

axes = ["input_audio", "param_vol", "param_gain", "target_audio"]

url  = f"https://studio.edgeimpulse.com/v1/api/{PROJECT_ID}/dsp/{DSP_BLOCK}"
body = json.dumps({"axes": axes}).encode()
req  = urllib.request.Request(url, data=body, method="PATCH",
           headers={"x-api-key": API_KEY, "Content-Type": "application/json"})
with urllib.request.urlopen(req) as r:
    print(r.read().decode())
EOF
```

For a 1-param model use `["input_audio", "param_vol", "target_audio"]`.

---

## 2. Generate a synthetic dataset

```bash
python3 -m core generate-dataset \
    --out-directory /tmp/ei_dataset \
    --num-params 2 \
    --param-names param_vol param_gain
```

This creates `synth_param_vol_*_param_gain_*_{train,test}.json` files — 25 train
+ 25 test for the default 5-step grid (5×5 Cartesian product).

For a real capture dataset see `core/dataset/signals.py` (`createTestFile_v1`)
and the CSV region workflow in `core/dataset/prepare.py`.

---

## 3. Upload dataset

```bash
# Must run on firmino (workspace container blocks ingestion endpoint)
ssh firmino "cd /path/to/aida-x-train && \
    EI_STUDIO_API_KEY=\$EI_STUDIO_API_KEY \
    python3 ei/upload.py --dataset-dir /tmp/ei_dataset --project-id 836188"
```

After uploading, go to Studio → Data acquisition and verify the samples appear
with 4 axes (or 3 for 1-param). Then go to **Impulse Design → DSP block →
Save parameters → Generate features** to regenerate the feature cache.

---

## 4. Start training

**Free Developer plan**: the `/retrain` API endpoint exists but is not available
on the free tier. Training must be started manually:

1. Studio → **Impulse Design → AIDA-X: Real-Time Guitar Effects Emulation**
2. Select the desired epoch count, learning rate, model type
3. Click **Start training**

To ask for API training access on the free plan: contact Eoin Jordan at
Edge Impulse (eoin@edgeimpulse.com).

The retrain endpoint for future reference (paid plan or after approval):

```bash
ssh firmino "curl -s -X POST \
    -H 'x-api-key: \$EI_STUDIO_API_KEY' \
    -H 'Content-Type: application/json' \
    -d '{}' \
    https://studio.edgeimpulse.com/v1/api/836188/jobs/retrain"
```

---

## 5. Monitor and retrieve results

**Job stdout** (replace JOB_ID):

```bash
ssh firmino "curl -s \
    -H 'x-api-key: \$EI_STUDIO_API_KEY' \
    'https://studio.edgeimpulse.com/v1/api/836188/jobs/JOB_ID/stdout/download'"
```

**Download model.aidax** from Studio → Deployment → Download block output, or
retrieve directly via the artifacts API once a job ID is known.

---

## Docker image

```
aidadsp/aida-x-train-ei:latest
```

Built from `Dockerfile.ei` (repo root). Entrypoint is `ei/train.py`.

EI passes:
- `--data-directory /home` — flat `.npy` arrays `X_split_{train,test}.npy`
- `--out-directory /home` — write `model.aidax`, `best.pt`, `model.tflite` here
- `--epochs`, `--learning-rate`, model hyperparams — from the Studio UI fields

Shape convention: `X_split_train.npy` is `(n_windows, window_samples * n_sensors)`
flat float32. `ei/train.py` infers `n_sensors = n_features // 24000` (500 ms
window @ 48 kHz) and splits the last axis into X (all but last sensor) and y
(last sensor = `target_audio`).

---

## EI project reference

| item | value |
|------|-------|
| Project ID | 836188 |
| DSP Block ID | 35 (Raw Data) |
| DSP axes | `input_audio`, `param_vol`, `param_gain`, `target_audio` |
| Window size | 500 ms @ 48 kHz = 24000 samples |
| Custom block name | AIDA-X: Real-Time Guitar Effects Emulation |
| DockerHub image | `aidadsp/aida-x-train-ei:latest` |
