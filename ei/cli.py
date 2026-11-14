#!/usr/bin/env python3
"""AIDA-X Edge Impulse CLI.

Drives a full model-training pipeline against the EI Studio API from a v2
experiment config, without touching the Studio UI.

Usage:
    export EI_STUDIO_API_KEY=<project api key>
    export EI_PROJECT_ID=836188

    # Full pipeline from a config
    python3 -m ei.cli run --config configs/real/plexi_lstm16.json

    # Or step by step
    python3 -m ei.cli configure-dsp  --config configs/real/plexi_lstm16.json
    python3 -m ei.cli prepare        --config configs/real/plexi_lstm16.json --experiment runs/plexi
    python3 -m ei.cli upload         --experiment runs/plexi
    python3 -m ei.cli train          --config configs/real/plexi_lstm16.json
    python3 -m ei.cli status         --job-id <id>
    python3 -m ei.cli download       --experiment runs/plexi

Environment variables:
    EI_STUDIO_API_KEY   project-level API key (required)
    EI_PROJECT_ID       numeric project ID (required)
    EI_DSP_BLOCK_ID     Raw Data DSP block ID (default: auto-detected)
    EI_LEARN_BLOCK_ID   custom learn block ID (default: auto-detected)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

# ---------------------------------------------------------------------------
# OpenAPI schema resolver
#
# Paths and base URL are read from ei/openapi/studio.json (converted from the
# official YAML at fetch time). Call _url(operationId, key=value, ...) to
# build a fully-expanded URL without hard-coding path strings in the rest of
# the code. If the schema is updated the paths automatically follow.

# Fixed EI sensor layout. Must match ei/train.py and utils/dataset.py.
# All EI projects use these four axes; unused param channels are zero-filled.
MAX_EI_PARAMS = 2
EI_AXES = ["input_audio"] + [f"param_{i}" for i in range(MAX_EI_PARAMS)] + ["target_audio"]

_SCHEMA_PATH = Path(__file__).parent / "openapi" / "studio.json"


def _load_schema() -> tuple[str, dict[str, tuple[str, str]]]:
    """Returns (base_url, {operationId: (METHOD, path_template)})."""
    with open(_SCHEMA_PATH) as f:
        schema = json.load(f)
    base = schema.get("servers", [{}])[0].get("url", "https://studio.edgeimpulse.com/v1")
    ops: dict[str, tuple[str, str]] = {}
    for path, methods in schema.get("paths", {}).items():
        for method, spec in methods.items():
            if isinstance(spec, dict) and "operationId" in spec:
                ops[spec["operationId"]] = (method.upper(), path)
    return base, ops


try:
    _BASE_URL, _OPS = _load_schema()
except FileNotFoundError:
    raise SystemExit(f"OpenAPI schema not found at {_SCHEMA_PATH}. "
                     "Ensure ei/openapi/studio.json is present.")


def _url(operation_id: str, **params) -> str:
    """Returns the full URL for the given operationId with path params substituted.

    EI path parameters use {camelCase} (e.g. {projectId}); keyword arguments
    use snake_case (e.g. project_id=...). Both forms are accepted.
    """
    if operation_id not in _OPS:
        raise SystemExit(
            f"operationId {operation_id!r} not found in schema "
            f"({_SCHEMA_PATH}). Schema may need updating."
        )
    _, path = _OPS[operation_id]
    # substitute {camelCaseKey} from snake_case kwargs
    import re
    def _sub(m):
        key = m.group(1)                        # e.g. "projectId"
        snake = re.sub(r'([A-Z])', r'_\1', key).lower().lstrip('_')  # "project_id"
        val = params.get(snake) or params.get(key)
        if val is None:
            raise SystemExit(f"Missing parameter {key!r} for {operation_id!r}")
        return str(val)
    return _BASE_URL + re.sub(r'\{(\w+)\}', _sub, path)


# ---------------------------------------------------------------------------
# HTTP helpers

def _api_key() -> str:
    key = os.environ.get("EI_STUDIO_API_KEY", "")
    if not key:
        raise SystemExit("EI_STUDIO_API_KEY not set")
    return key


def _hmac_key() -> Optional[str]:
    """Returns the HMAC key for signing ingestion payloads, or None if not set.
    Set EI_HMAC_KEY to the value created via POST /api/{pid}/hmackeys.
    Without it uploads will be rejected by the ingestion API.
    """
    return os.environ.get("EI_HMAC_KEY") or None


def _sign_payload(payload: Dict, hmac_key: str) -> Dict:
    """Signs an EI Data Acquisition JSON payload with HMAC-SHA256."""
    import hmac as _hmac
    import hashlib
    import time
    payload["protected"]["iat"] = int(time.time())
    payload["signature"] = "0" * 64
    sig = _hmac.new(hmac_key.encode(), json.dumps(payload).encode(),
                    hashlib.sha256).hexdigest()
    payload["signature"] = sig
    return payload


def _project_id() -> str:
    pid = os.environ.get("EI_PROJECT_ID", "")
    if not pid:
        raise SystemExit("EI_PROJECT_ID not set")
    return pid


def _get(path_or_url: str, params: Optional[Dict] = None) -> Any:
    url = path_or_url if path_or_url.startswith("http") else _BASE_URL + path_or_url
    if params:
        url += "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"x-api-key": _api_key()})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def _post(path_or_url: str, body: Any) -> Any:
    url = path_or_url if path_or_url.startswith("http") else _BASE_URL + path_or_url
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        url, data=data, method="POST",
        headers={"x-api-key": _api_key(), "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def _patch(path_or_url: str, body: Any) -> Any:
    url = path_or_url if path_or_url.startswith("http") else _BASE_URL + path_or_url
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        url, data=data, method="PATCH",
        headers={"x-api-key": _api_key(), "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())




# ---------------------------------------------------------------------------
# Block discovery

def _get_impulse(pid: str) -> Dict:
    return _get(_url("getImpulse", project_id=pid))


def _find_dsp_block(pid: str) -> int:
    """Returns the first Raw Data DSP block ID."""
    override = os.environ.get("EI_DSP_BLOCK_ID")
    if override:
        return int(override)
    impulse = _get_impulse(pid)
    for block in impulse.get("impulse", {}).get("dspBlocks", []):
        if "raw" in block.get("type", "").lower() or block.get("type") == "raw-data":
            return int(block["id"])
    # Fallback: take the first DSP block
    blocks = impulse.get("impulse", {}).get("dspBlocks", [])
    if not blocks:
        raise SystemExit("No DSP blocks found in impulse. Configure the impulse in Studio first.")
    return int(blocks[0]["id"])


def _find_learn_block(pid: str) -> int:
    """Returns the custom learn block ID (the AIDA-X block)."""
    override = os.environ.get("EI_LEARN_BLOCK_ID")
    if override:
        return int(override)
    impulse = _get_impulse(pid)
    for block in impulse.get("impulse", {}).get("learnBlocks", []):
        # Custom blocks have a docker image or a custom flag
        if block.get("type") in ("custom", "keras-custom") or block.get("customBlockId"):
            return int(block["id"])
    blocks = impulse.get("impulse", {}).get("learnBlocks", [])
    if not blocks:
        raise SystemExit("No learn blocks found in impulse. Configure the impulse in Studio first.")
    return int(blocks[0]["id"])


# ---------------------------------------------------------------------------
# Config helpers

def _load_config(path: str) -> Dict:
    with open(path) as f:
        cfg = json.load(f)
    if "model_config" not in cfg:
        raise SystemExit(f"{path} is not a v2 config (missing model_config)")
    return cfg


def _config_to_custom_params(cfg: Dict) -> Dict[str, str]:
    """Converts a v2 ExperimentConfig to EI customParameters (all strings)."""
    mc = cfg["model_config"]
    tr = cfg.get("training", {})
    pa = cfg.get("params", {})
    return {
        "model-type":      str(mc.get("unit_type", "LSTM")),
        "hidden-size":     str(mc.get("hidden_size", 16)),
        "n-layers":        str(mc.get("num_layers", 1)),
        "skip-connection": "1" if mc.get("skip") else "0",
        "esr-weight":      str(mc.get("loss_functions", {}).get("esr", 0.75)),
        "dc-weight":       str(mc.get("loss_functions", {}).get("dc", 0.25)),
        "pre-filt":        str(mc.get("pre_filt", "awlp")),
        "samplerate":      str(mc.get("samplerate", 48000)),
        "normalization":           "1" if mc.get("normalization") else "0",
        "epochs":                  str(tr.get("epochs", 400)),
        "learning-rate":           str(tr.get("learning_rate", 5e-3)),
        "min-learning-rate":       str(tr.get("min_learning_rate", 1e-6)),
        "early-stopping-patience": str(tr.get("early_stopping_patience", 20)),
        "batch-size":              str(tr.get("batch_size", 16)),
        "segment-length":  str(tr.get("segment_length", 24000)),
        "warmup-length":   str(tr.get("warmup_length", 1000)),
        "tbptt-interval":  str(tr.get("tbptt_interval", 2048)),
        "n-params":        str(pa.get("n", 0)),
    }


def _axes_from_config(cfg: Dict):
    """Always returns the fixed EI axis list regardless of n_params.
    Unused param channels are zero-filled at upload time.
    """
    return EI_AXES


# ---------------------------------------------------------------------------
# Commands

def cmd_configure_dsp(args):
    """Checks DSP block and reports expected axes for this config.

    For the Raw Data block type the axes are determined by the data you upload,
    not by a server-side config call. This command fetches the current block
    state and prints what axes the uploaded data should have.
    """
    cfg = _load_config(args.config)
    pid = _project_id()
    dsp_id = _find_dsp_block(pid)
    axes = _axes_from_config(cfg)
    result = _get(_url("getDspConfig", project_id=pid, dsp_id=dsp_id))
    current_axes = result.get("dsp", {}).get("inputAxes", [])
    print(f"DSP block {dsp_id} current axes : {current_axes}")
    print(f"Config expects axes             : {axes}")
    if current_axes and current_axes != axes:
        print("Axes differ — uploading new data will update them after feature regeneration.")
    else:
        print("Axes match.")


def cmd_prepare(args):
    """Generates EI Data Acquisition JSON/CBOR files from real recordings."""
    exp_dir = Path(args.experiment)
    ei_dir  = exp_dir / "ei_dataset"
    exp_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(Path(__file__).parent.parent))
    from utils.dataset import generate_edge_impulse_dataset

    max_dur = getattr(args, "max_duration", None)
    dev_name = getattr(args, "device_name", None)
    out = generate_edge_impulse_dataset(
        args.config,
        out_dir=str(ei_dir),
        max_duration_sec=max_dur,
        device_name=dev_name,
    )
    print(f"EI dataset written to {out}")


def cmd_upload(args):
    """Uploads EI CBOR/JSON files to EI ingestion API with HMAC signing."""
    exp_dir  = Path(args.experiment)
    ei_dir   = exp_dir / "ei_dataset"
    if not ei_dir.exists():
        raise SystemExit(f"No EI dataset at {ei_dir}. Run prepare first.")

    pid      = _project_id()
    hmac_key = _hmac_key()
    if not hmac_key:
        raise SystemExit("EI_HMAC_KEY not set. "
                         "Create one with: POST /api/{pid}/hmackeys (6-32 chars) "
                         "then export EI_HMAC_KEY=<key>")
    print(f"Uploading to project {pid}")

    import hmac as _hmac
    import hashlib
    import time
    try:
        import cbor2 as _cbor2
    except ImportError:
        _cbor2 = None

    from concurrent.futures import ThreadPoolExecutor, as_completed

    tasks = []
    label_counter = 0
    for category, subdir in [("training", "training"), ("testing", "testing")]:
        files = sorted(list((ei_dir / subdir).glob("*.cbor")) + list((ei_dir / subdir).glob("*.json")))
        for fpath in files:
            tasks.append((category, fpath, str(label_counter)))
            label_counter += 1

    def _upload_one(task):
        category, fpath, label = task
        is_cbor = fpath.suffix == ".cbor"
        url = f"https://ingestion.edgeimpulse.com/api/{category}/data"

        if is_cbor:
            if _cbor2 is None:
                raise SystemExit("cbor2 package required for uploading .cbor files")
            with open(fpath, "rb") as f:
                payload = _cbor2.load(f)
            payload["protected"]["iat"] = int(time.time())
            payload["signature"] = "0" * 64
            raw_cbor = _cbor2.dumps(payload)
            sig = _hmac.new(hmac_key.encode(), raw_cbor, hashlib.sha256).hexdigest()
            payload["signature"] = sig
            data = _cbor2.dumps(payload)
            content_type = "application/cbor"
        else:
            with open(fpath) as f:
                payload = json.load(f)
            payload = _sign_payload(payload, hmac_key)
            data = json.dumps(payload).encode()
            content_type = "application/json"

        req = urllib.request.Request(
            url, data=data, method="POST",
            headers={
                "x-api-key": _api_key(),
                "x-file-name": fpath.name,
                "x-label": label,
                "Content-Type": content_type,
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return (True, fpath.name, "")
        except Exception as e:
            return (False, fpath.name, str(e))

    print(f"Uploading {len(tasks)} files in parallel (10 workers)...")
    ok = err = 0
    with ThreadPoolExecutor(max_workers=10) as ex:
        futures = [ex.submit(_upload_one, t) for t in tasks]
        for f in as_completed(futures):
            success, fname, msg = f.result()
            if success:
                ok += 1
                if ok % 25 == 0 or ok == len(tasks):
                    print(f"  Uploaded {ok}/{len(tasks)}...")
            else:
                err += 1
                print(f"  ERR {fname}: {msg}")

    print(f"Upload done: {ok} OK, {err} failed")
    if err:
        raise SystemExit("Some uploads failed.")


def cmd_generate_features(args):
    """Triggers EI DSP feature generation job and waits for all DSP worker jobs to finish."""
    pid    = _project_id()
    dsp_id = _find_dsp_block(pid)
    print(f"Generating features for DSP block {dsp_id}")
    result = _post(
        _url("generateFeaturesJob", project_id=pid),
        {"dspId": dsp_id},
    )
    if not result.get("success"):
        raise SystemExit(f"Failed to start feature generation: {result}")
    job_id = result.get("id")
    print(f"Feature trigger job started: {job_id}")

    # Wait for trigger job and spawned dsp-features worker jobs to complete
    while True:
        jobs = _get(f"/api/{pid}/jobs").get("jobs", [])
        active = [
            j for j in jobs
            if not j.get("finished") and (
                "dsp" in j.get("categoryKey", "").lower() or
                "dsp" in j.get("key", "").lower() or
                j.get("id") == job_id
            )
        ]
        if not active:
            break
        active_ids = [j.get("id") for j in active]
        print(f"Feature generation running ({len(active)} active job(s): {active_ids})...")
        time.sleep(10)

    print("Features ready.")


def cmd_train(args):
    """Starts a training job via the EI API and prints the job ID."""
    cfg = _load_config(args.config)
    pid = _project_id()
    learn_id = _find_learn_block(pid)
    custom_params = _config_to_custom_params(cfg)

    print(f"Starting training job on learn block {learn_id}")
    print(f"Parameters: {json.dumps(custom_params, indent=2)}")

    result = _post(
        _url("trainKerasJob", project_id=pid, learn_id=learn_id),
        {"customParameters": custom_params},
    )
    if not result.get("success"):
        raise SystemExit(f"Failed to start training job: {result}")

    job_id = result.get("id")
    print(f"Job started: id={job_id}")
    print(f"Monitor: python3 -m ei.cli status --job-id {job_id}")
    return job_id


def cmd_status(args):
    """Polls a job until it finishes and prints its status."""
    pid = _project_id()
    job_id = args.job_id
    poll = getattr(args, "poll", False)

    while True:
        result = _get(_url("getJobStatus", project_id=pid, job_id=job_id))
        job     = result.get("job", {})
        finished = job.get("finished") or job.get("finishedAt")
        success  = job.get("finishedSuccessful") if finished else None
        state    = "finished" if finished else ("running" if job.get("started") else "queued")
        print(f"Job {job_id}: {state}" + (f" success={success}" if state == "finished" else ""))
        if state == "finished" or not poll:
            break
        time.sleep(10)

    return 0 if success else 1


def cmd_download(args):
    """Downloads model.aidax from the last finished EI training job."""
    pid = _project_id()
    learn_id = _find_learn_block(pid)
    exp_dir = Path(args.experiment)
    out_dir = exp_dir / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)

    dest = out_dir / "model.aidax"
    print(f"Downloading trained model -> {dest}")
    url = f"{_BASE_URL}/api/{pid}/learn-data/{learn_id}/model/tflite-float"
    req = urllib.request.Request(url, headers={"x-api-key": _api_key()})
    with urllib.request.urlopen(req) as r, open(dest, "wb") as f:
        data = r.read()
        f.write(data)
    print(f"Saved {dest} ({len(data)} bytes)")


def cmd_cancel(args):
    """Cancels active jobs in the Edge Impulse project."""
    pid = _project_id()
    job_id = getattr(args, "job_id", None)
    auto_yes = getattr(args, "yes", False)

    if job_id:
        target_ids = [int(job_id)]
    else:
        jobs = _get(f"/api/{pid}/jobs").get("jobs", [])
        active = [j for j in jobs if not j.get("finished")]
        if not active:
            print("No active jobs running in project.")
            return 0
        target_ids = [int(j["id"]) for j in active]

    print(f"Target jobs to cancel: {target_ids}")
    if not auto_yes:
        try:
            confirm = input(f"Are you sure you want to cancel job(s) {target_ids}? [y/N]: ").strip().lower()
            if confirm not in ("y", "yes"):
                print("Cancelled by user.")
                return 0
        except (EOFError, KeyboardInterrupt):
            print("\nCancelled.")
            return 0

    for jid in target_ids:
        url = f"{_BASE_URL}/api/{pid}/jobs/{jid}/cancel"
        req = urllib.request.Request(
            url, data=b"{}", method="POST",
            headers={"x-api-key": _api_key(), "Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(req) as r:
                res = json.loads(r.read())
                print(f"  Job {jid} cancel: {res.get('success', res)}")
        except Exception as e:
            print(f"  Job {jid} cancel error: {e}")
    return 0


def cmd_evaluate(args):
    """Evaluates an exported model.aidax on a dataset split and prints ESR, SNR, MAE."""
    import math
    import numpy as np

    exp_dir = Path(args.experiment)
    model_path = getattr(args, "model", None)
    if not model_path:
        model_path = exp_dir / "artifacts" / "model.aidax"
    else:
        model_path = Path(model_path)

    if not model_path.exists():
        raise SystemExit(f"Model file not found: {model_path}")

    data_dir = getattr(args, "data_dir", None)
    if not data_dir:
        data_dir = exp_dir / "dataset"
    else:
        data_dir = Path(data_dir)

    split = getattr(args, "split", "test")
    x_file = data_dir / f"x_{split}.npy"
    y_file = data_dir / f"y_{split}.npy"

    if not x_file.exists() or not y_file.exists():
        raise SystemExit(f"Dataset split not found under {data_dir} (need x_{split}.npy, y_{split}.npy)")

    x_test = np.load(x_file)
    y_test = np.load(y_file)
    if x_test.ndim == 1:
        x_test = x_test[:, None]
    if y_test.ndim == 1:
        y_test = y_test[:, None]

    with open(model_path) as f:
        d = json.load(f)

    lstm_layers = [l for l in d["layers"] if l["type"] == "lstm"]
    dense_layers = [l for l in d["layers"] if l["type"] == "dense"]
    if not lstm_layers or not dense_layers:
        raise SystemExit("Unsupported model architecture in .aidax (requires LSTM + Dense)")

    num_layers = len(lstm_layers)
    w0 = np.array(lstm_layers[0]["weights"][0])
    in_dim = w0.shape[0]
    hidden_size = w0.shape[1] // 4

    try:
        import torch
        from core.models.recurrent import SimpleRNN

        model = SimpleRNN(
            hidden_size=hidden_size,
            num_layers=num_layers,
            unit_type="LSTM",
            input_size=in_dim,
            skip=0
        )
        state_dict = {}
        for l_idx, l in enumerate(lstm_layers):
            w_ih = torch.from_numpy(np.array(l["weights"][0], dtype=np.float32).T)
            w_hh = torch.from_numpy(np.array(l["weights"][1], dtype=np.float32).T)
            b_ih = torch.from_numpy(np.array(l["weights"][2], dtype=np.float32))
            state_dict[f"rec.weight_ih_l{l_idx}"] = w_ih
            state_dict[f"rec.weight_hh_l{l_idx}"] = w_hh
            state_dict[f"rec.bias_ih_l{l_idx}"]   = b_ih
            state_dict[f"rec.bias_hh_l{l_idx}"]   = torch.zeros_like(b_ih)
        dl = dense_layers[0]
        state_dict["lin.weight"] = torch.from_numpy(np.array(dl["weights"][0], dtype=np.float32).T)

        model.load_state_dict(state_dict)
        model.eval()

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)

        x_in = x_test[:, :in_dim]
        x_tensor = torch.from_numpy(x_in.astype(np.float32)).unsqueeze(1).to(device)
        with torch.no_grad():
            pred = model(x_tensor).squeeze(1).cpu().numpy().flatten()
    except Exception:
        # Fallback to pure numpy sample-by-sample for lightweight CPU environments
        def sigmoid(v):
            return 1.0 / (1.0 + np.exp(-np.clip(v, -30.0, 30.0)))

        h_states = [np.array(l["weights"][3], copy=True) if len(l["weights"]) > 3 else np.zeros(hidden_size) for l in lstm_layers]
        c_states = [np.array(l["weights"][4], copy=True) if len(l["weights"]) > 4 else np.zeros(hidden_size) for l in lstm_layers]
        w_ihs = [np.array(l["weights"][0]) for l in lstm_layers]
        w_hhs = [np.array(l["weights"][1]) for l in lstm_layers]
        biases = [np.array(l["weights"][2]) for l in lstm_layers]
        d_w = np.array(dense_layers[0]["weights"][0])
        d_b = np.array(dense_layers[0]["weights"][1])

        out_samples = []
        for i in range(len(x_test)):
            cur_in = x_test[i, :in_dim]
            for l_idx in range(num_layers):
                gates = np.dot(cur_in, w_ihs[l_idx]) + np.dot(h_states[l_idx], w_hhs[l_idx]) + biases[l_idx]
                H = hidden_size
                i_gate = sigmoid(gates[0*H : 1*H])
                f_gate = sigmoid(gates[1*H : 2*H])
                g_gate = np.tanh(gates[2*H : 3*H])
                o_gate = sigmoid(gates[3*H : 4*H])
                c_states[l_idx] = f_gate * c_states[l_idx] + i_gate * g_gate
                h_states[l_idx] = o_gate * np.tanh(c_states[l_idx])
                cur_in = h_states[l_idx]
            y_sample = np.dot(h_states[-1], d_w) + d_b
            out_samples.append(y_sample[0])
        pred = np.array(out_samples).flatten()

    target = y_test[:, 0].flatten()
    err = target - pred
    esr = float(np.sum(err**2) / np.sum(target**2))
    snr = -10.0 * math.log10(esr) if esr > 0 else math.inf
    mae = float(np.mean(np.abs(err)))

    print(f"=== Evaluation of {model_path.name} on {split} split ({len(target)} samples) ===")
    print(f"  ESR : {esr:.6f}")
    print(f"  SNR : {snr:.2f} dB")
    print(f"  MAE : {mae:.6f}")
    print("==========================================================")
    return 0


def cmd_create_project(args):
    """Creates a new EI project and configures its impulse for this config.

    Prints the new project ID. Set EI_PROJECT_ID to that value before running
    the rest of the pipeline.
    """
    cfg  = _load_config(args.config)
    name = args.name or cfg.get("metadata", {}).get("name", "aida-x-model")
    result = _post("/api/projects/create",
                   {"projectName": name, "createApiKey": True})
    if not result.get("success"):
        raise SystemExit(f"Failed to create project: {result}")
    pid  = str(result["id"])
    key  = result.get("apiKey", {}).get("key", "")
    print(f"Project created: id={pid}  name={name}")
    if key:
        print(f"API key: {key}")
    print(f"  export EI_PROJECT_ID={pid}")
    if key:
        print(f"  export EI_STUDIO_API_KEY={key}")
    # configure impulse immediately
    _configure_impulse(pid, cfg)
    return pid


def _configure_impulse(pid: str, cfg: Dict) -> None:
    """Creates/updates the EI project impulse with axes and window from config.

    This must be called before uploading data so EI knows the sensor axis names
    and window parameters. The window is 500 ms (or training.segment_ms).
    """
    axes   = _axes_from_config(cfg)
    sr     = int(cfg.get("model_config", {}).get("samplerate", 48000))
    win_ms = int(round(float(cfg.get("training", {}).get("segment_ms", 500.0))))
    if "segment_length" in cfg.get("training", {}):
        win_ms = int(round(1000.0 * float(cfg["training"]["segment_length"]) / sr))

    # Get existing impulse to preserve dsp/learn block IDs
    existing = _get(_url("getImpulse", project_id=pid)).get("impulse", {})
    dsp_blocks  = existing.get("dspBlocks", [])
    learn_blocks = existing.get("learnBlocks", [])
    pp_blocks   = existing.get("postProcessingBlocks", [])

    input_block = {
        "type":              "time-series",
        "name":              "Time series",
        "title":             "Time series data",
        "axes":              axes,
        "windowSizeMs":      win_ms,
        "windowIncreaseMs":  win_ms,
        "frequencyHz":       sr,
        "padZeros":          False,
    }
    # Preserve existing block id if present
    if existing.get("inputBlocks"):
        input_block["id"] = existing["inputBlocks"][0]["id"]

    body = {
        "inputBlocks":          [input_block],
        "dspBlocks":            dsp_blocks,
        "learnBlocks":          learn_blocks,
        "postProcessingBlocks": pp_blocks,
    }
    result = _post(_url("createImpulse", project_id=pid), body)
    if result.get("success"):
        print(f"Impulse configured: axes={axes} window={win_ms} ms @ {sr} Hz")
    else:
        print(f"Warning: impulse config returned: {result.get('error', result)}")


def cmd_configure_impulse(args):
    """Configures the EI project impulse axes and window to match this config.

    Run this once per project when switching to a config with different param
    names or a different window size. Clears any generated features.
    """
    cfg = _load_config(args.config)
    pid = _project_id()
    _configure_impulse(pid, cfg)


def cmd_run(args):
    """Full pipeline: configure-impulse -> prepare -> upload -> generate-features -> train -> poll -> download."""
    print("=== configure-impulse ===")
    cmd_configure_impulse(args)

    print("\n=== prepare ===")
    cmd_prepare(args)

    print("\n=== upload ===")
    cmd_upload(args)

    print("\n=== generate-features ===")
    cmd_generate_features(args)

    print("\n=== train ===")
    job_id = cmd_train(args)

    print("\n=== poll ===")
    poll_args = argparse.Namespace(job_id=job_id, poll=True)
    rc = cmd_status(poll_args)
    if rc != 0:
        raise SystemExit("Training job failed.")

    print("\n=== download ===")
    cmd_download(args)

    print("\nDone. Model saved to", Path(args.experiment) / "artifacts")


# ---------------------------------------------------------------------------
# Entry point

def build_parser():
    p = argparse.ArgumentParser(
        prog="python3 -m ei.cli",
        description="AIDA-X Edge Impulse pipeline CLI",
    )
    sub = p.add_subparsers(dest="command", required=True)

    def with_config(sp):
        sp.add_argument("--config", required=True, help="v2 experiment config JSON")
        return sp

    def with_experiment(sp):
        sp.add_argument("--experiment", required=True, help="local experiment directory")
        return sp

    cp = sub.add_parser("create-project", help="create a new EI project and configure its impulse")
    with_config(cp)
    cp.add_argument("--name", default=None, help="project name (default: config metadata.name)")
    prep = with_config(with_experiment(sub.add_parser("prepare",       help="generate EI JSON dataset from recordings")))
    prep.add_argument("--max-duration", type=float, default=None, help="cap sample duration in seconds per split (e.g. 30.0)")
    prep.add_argument("--device-name", default=None, help="device name in EI (default: metadata.based or metadata.name)")
    run_sp = with_config(with_experiment(sub.add_parser("run",             help="full pipeline")))
    run_sp.add_argument("--max-duration", type=float, default=None, help="cap sample duration in seconds per split (e.g. 30.0)")
    run_sp.add_argument("--device-name", default=None, help="device name in EI (default: metadata.based or metadata.name)")
    with_experiment(sub.add_parser("upload",         help="upload EI JSON files to EI ingestion"))
    sub.add_parser("generate-features",              help="trigger DSP feature generation job")
    with_config(sub.add_parser("train",              help="start EI training job"))

    st = sub.add_parser("status", help="poll job status")
    st.add_argument("--job-id", required=True)
    st.add_argument("--poll", action="store_true", help="keep polling until done")

    with_experiment(sub.add_parser("download",  help="download model.aidax from EI"))

    cancel_p = sub.add_parser("cancel", help="cancel active jobs in Edge Impulse project")
    cancel_p.add_argument("--job-id", default=None, help="specific job ID to cancel (default: all active jobs)")
    cancel_p.add_argument("-y", "--yes", action="store_true", help="do not prompt for confirmation")

    eval_p = with_experiment(sub.add_parser("evaluate", help="evaluate exported model.aidax on a dataset split"))
    eval_p.add_argument("--model", default=None, help="path to model.aidax (default: <experiment>/artifacts/model.aidax)")
    eval_p.add_argument("--data-dir", default=None, help="path to dataset directory (default: <experiment>/dataset)")
    eval_p.add_argument("--split", default="test", choices=["train", "val", "test"], help="dataset split to evaluate (default: test)")

    return p


def main():
    args = build_parser().parse_args()
    dispatch = {
        "create-project":    cmd_create_project,
        "run":               cmd_run,
        "configure-dsp":     cmd_configure_dsp,
        "configure-impulse": cmd_configure_impulse,
        "prepare":           cmd_prepare,
        "upload":            cmd_upload,
        "generate-features": cmd_generate_features,
        "train":             cmd_train,
        "status":            cmd_status,
        "download":          cmd_download,
        "cancel":            cmd_cancel,
        "evaluate":          cmd_evaluate,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
