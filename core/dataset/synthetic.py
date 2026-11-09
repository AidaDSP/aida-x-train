import json
import gzip
import time
from pathlib import Path
import numpy as np

def create_synthetic_data(param_vol: float, param_gain: float, duration_sec: int = 5, sr: int = 48000) -> dict:
    """Generate a synthetic multi-parameter data payload for Edge Impulse."""
    n = duration_sec * sr
    t = np.arange(n) / sr
    
    # Synthetic dry guitar-like input (sine sweep + noise)
    drive = (np.sin(2 * np.pi * 110 * t) * 0.5 + np.random.normal(0, 0.05, n)).astype(np.float32)
    drive[:int(0.1 * sr)] = 0.0
    
    # Target: simple non-linearity with volume and gain parameters applied
    delay = 137
    tgt = np.zeros_like(drive)
    processed = np.tanh(drive * (1.0 + param_gain * 5.0))
    tgt[delay:] = (processed[:-delay] * param_vol).astype(np.float32)
    
    return {
        "protected": { "ver": "v1", "alg": "HS256", "iat": int(time.time()) },
        "signature": "0000000000000000000000000000000000000000000000000000000000000000",
        "payload": {
            "device_name": "AIDA-X_SYNTH",
            "device_type": "AIDA-X_TRAINER",
            "interval_ms": 1000.0 / sr,
            "sensors": [
                { "name": "input_audio", "units": "wav" },
                { "name": "param_vol", "units": "scalar" },
                { "name": "param_gain", "units": "scalar" },
                { "name": "target_audio", "units": "wav" }
            ],
            "values": np.column_stack((
                drive,
                np.full(n, param_vol, dtype=np.float32),
                np.full(n, param_gain, dtype=np.float32),
                tgt
            )).tolist()
        }
    }

def generate_ei_dataset(out_dir: str):
    """Generate Edge Impulse synthetic dataset."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    
    params = [(0.1, 0.5), (0.3, 0.5), (0.5, 0.5), (0.8, 0.5), (1.0, 0.5)]
    
    for vol, gain in params:
        # Train
        payload = create_synthetic_data(vol, gain, duration_sec=5)
        path = out_path / f"synth_vol_{vol}_gain_{gain}_train.json"
        with open(path, "w") as f:
            json.dump(payload, f)
            
        # Test
        payload = create_synthetic_data(vol, gain, duration_sec=1)
        path = out_path / f"synth_vol_{vol}_gain_{gain}_test.json"
        with open(path, "w") as f:
            json.dump(payload, f)
            
    print(f"Synthetic dataset generated in {out_dir}")
