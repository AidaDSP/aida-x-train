#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
aida-x-train-ei: AIDA-X Training for Edge Impulse
AIDA-X neural audio processor model refactored for Edge Impulse custom learning blocks.

This file contains the methods to generate the dataset on-the fly for the experiments.

Copyright (c) 2025 Aida DSP (Massimo Pennazio)
SPDX-License-Identifier: MIT
"""

import os, shutil
import csv
import numpy as np
from scipy import signal
from scipy.signal import chirp
import soundfile as sf

import json
import itertools

import random

def generate_measures_dataset(silence_duration=500, first_impulse_position=0, second_impulse_position=1000, low_freq=1000, high_freq=16000, sine_sweep_duration=2000, white_noise_duration=1000, samplerate: int = 48000):
    # Silence
    silence = np.zeros(int(silence_duration * samplerate // 1000))

    # Blips
    blips = np.zeros(int(1500 * samplerate // 1000)) # 1.5 seconds of audio for the blips
    blips[int(first_impulse_position * samplerate // 1000)] = 1
    blips[int(second_impulse_position * samplerate // 1000)] = 1

    # Sine sweeps
    sine_sweep_samples = int(sine_sweep_duration * samplerate // 1000)
    t = np.linspace(0, sine_sweep_duration/float(1000), sine_sweep_samples, endpoint=False)
    sine_sweeps = np.array([chirp(t, f0=low_freq, f1=high_freq, t1=sine_sweep_duration/float(1000), method='logarithmic') for _ in range(5)], dtype=np.float32)

    # White noise
    white_noises_samples = int(white_noise_duration * samplerate // 1000)
    white_noises = np.array([np.random.normal(0, 1, white_noises_samples) for i in range(1, 5)], dtype=np.float32)

    # Normalize sine sweeps and white noises
    sine_sweeps = sine_sweeps / np.max(np.abs(sine_sweeps), axis=1, keepdims=True)
    white_noises = white_noises / np.max(np.abs(white_noises), axis=1, keepdims=True)

    # Coefficients for amplitude increase
    dB_values = np.linspace(-40, -3, max(len(sine_sweeps), len(white_noises)))
    coeffs = 10**(dB_values / 20)

    # Apply coefficients to sine sweeps and white noises
    sine_sweeps = np.array([sine_sweeps[i] * coeffs[i] for i in range(len(sine_sweeps))], dtype=np.float32)
    white_noises = np.array([white_noises[i] * coeffs[i+1] for i in range(len(white_noises))], dtype=np.float32)

    # Concatenate all
    waveform = np.concatenate([silence, blips, *sine_sweeps, *white_noises]).astype(np.float32)

    # Generate info dictionary
    info = {
        'samplerate': [0, samplerate],
        'noise': [0, len(silence)],
        'blips': [len(silence) + int(first_impulse_position * samplerate // 1000), len(silence) + int(first_impulse_position * samplerate // 1000) + int(second_impulse_position * samplerate // 1000)],
        'sine_sweeps': [len(silence) + len(blips), len(silence) + len(blips) + (len(sine_sweeps) * sine_sweep_samples)],
        'white_noises': [len(silence) + len(blips) + (len(sine_sweeps) * sine_sweep_samples), len(silence) + len(blips) + (len(sine_sweeps) * sine_sweep_samples) + (len(white_noises) * white_noises_samples)],
        'number_of_sine_sweeps': len(sine_sweeps),
        'number_of_white_noises': len(white_noises)
    }

    return waveform, info

_V1_CALIBRATION_FREQS = [200, 600, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 12000, 25000, 35000, 50000, 80000]
_V1_CALIBRATION_FREQS_HZ = [31.847, 95.493, 238.732, 318.31, 397.887, 477.464, 557.042, 636.619, 716.197, 795.775, 1909.86, 3981.07, 5570.49, 7957.75, 12732.4]
_V1_FREQ_WEIGHTS = [1.0, 0.8, 0.75, 0.6, 0.55, 0.5, 0.5, 0.4, 0.35, 0.3, 0.25, 0.2, 0.35, 0.75, 1.0]
def createTestFile_v1(calibration_freqs=_V1_CALIBRATION_FREQS, freq_weights=_V1_FREQ_WEIGHTS, silence_duration=500, enable_sweep=False, samplerate: int = 48000):
    """
    Based on the original code from tubeAmp-Designer

    https://github.com/olegkapitonov/tubeAmp-Designer.git

    Copyright (c) 2020 Oleg Kapitonov
    SPDX - License - Identifier: GPL-3.0-only

    Args:
        calibration_freqs: List of calibration frequencies
        freq_weights: List of frequency weights
        silence_duration: Duration of silence sections in milliseconds (default: 500)
        enable_sweep: Whether to include the sweep section (default: True)
        samplerate: Sample rate in Hz (default: 48000)
    """
    TEST_SIGNAL_LENGTH_SEC = 1 # Define these as per your requirements
    TEST_SIGNAL_PAUSE_LENGTH_SEC = 0.1 # Define these as per your requirements
    POINTS_NUM = len(calibration_freqs) # Assuming calibration_freqs and freq_weights are of same length

    nSamples_signal = int(TEST_SIGNAL_LENGTH_SEC * samplerate)
    nSamples_pause = int(TEST_SIGNAL_PAUSE_LENGTH_SEC * samplerate)

    testSignal = []
    info = {}

    # Create silence (configurable duration)
    start = len(testSignal)
    testSignal.extend([0.0] * int(samplerate * silence_duration / 1000))
    info["silence_1"] = [start, len(testSignal)]

    # Create "breakup" test signal
    for j in range(POINTS_NUM):
        start = len(testSignal)
        for i in range(nSamples_signal):
            frameData = freq_weights[j] * pow(i / (nSamples_signal - 1.0), 2) * np.sin(calibration_freqs[j] * i / samplerate)
            testSignal.append(frameData)
        info[f"breakup_{j+1}"] = [start, len(testSignal)]

        start = len(testSignal)
        for k in range(len(testSignal) - 1, -1, -1):
            if (testSignal[k] * testSignal[k - 1]) < 0.0:
                break
            else:
                testSignal[k] = 0.0

        start = len(testSignal)
        testSignal.extend([0.0] * nSamples_pause)
        info[f"pause_{j+1}"] = [start, len(testSignal)]

    # Silence (configurable duration)
    start = len(testSignal)
    testSignal.extend([0.0] * int(samplerate * silence_duration / 1000))
    info["silence_2"] = [start, len(testSignal)]

    # Create sweep signal (optional)
    if enable_sweep:
        start = len(testSignal)
        testSignal.extend([0.0] * int(samplerate * 10))
        t = np.linspace(0, 10, samplerate * 10, endpoint=False)
        testSignal[start:] = chirp(t, f0=20.0, f1=samplerate / 2.0, t1=10, method='logarithmic', phi=0.01)
        info["sweep"] = [start, len(testSignal)]

        # Silence (configurable duration)
        start = len(testSignal)
        testSignal.extend([0.0] * int(samplerate * silence_duration / 1000))
        info["silence_3"] = [start, len(testSignal)]

    return np.array(testSignal, dtype=np.float32), info

def generate_sine_wave(frequency, samplerate, duration_samples):
    # Generate the time values
    t = np.arange(duration_samples) / samplerate

    # Generate the sine wave
    sine_wave = np.sin(frequency * t * 2 * np.pi).astype(np.float32)

    return sine_wave

def concatenate_arrays_and_info(array1, info1, array2, info2):
    """
    Concatenate two numpy arrays and merge their info dictionaries.
    The second info dictionary entries will be offset by the length of the first array.

    Args:
        array1 (np.ndarray): First array
        info1 (dict): Info dictionary for first array
        array2 (np.ndarray): Second array
        info2 (dict): Info dictionary for second array

    Returns:
        tuple: (concatenated_array, merged_info)
    """
    # Concatenate the arrays
    concatenated_array = np.concatenate([array1, array2])

    # Start with a copy of the first info dictionary
    merged_info = info1.copy()

    # Calculate offset for the second array's info
    offset = len(array1)

    # Add the second info dictionary entries with offset
    for key, values in info2.items():
        if isinstance(values, list) and len(values) == 2 and all(isinstance(v, int) for v in values):
            # Offset the start and end positions for audio segments
            merged_info[key] = [values[0] + offset, values[1] + offset]
        elif isinstance(values, int):
            # For non-list values, keep as is
            merged_info[key] = values + offset
        else:
            # Handle other types if necessary
            continue

    return concatenated_array, merged_info

def generate_dataset(experiment_name, num_params, num_samples, device_type, gain_type, genre_type, year, samplerate, is_real_hw):
    # Start from the measures dataset
    meas, info = generate_measures_dataset(samplerate=samplerate)
    # Add createTestFile_v1
    testfile_v1, info_v1 = createTestFile_v1(samplerate=samplerate)
    # Concatenate the two datasets
    meas, info = concatenate_arrays_and_info(meas, info, testfile_v1, info_v1)
    # @TODO: create the rest of the Dataset depending on the parameters, then concatenate with meas
    dataset = meas
    return dataset, info

def shift_info(info, shift: int = 0):
    new_info = {}
    for key, values in info.items():
        if isinstance(values, list) and len(values) == 2 and all(isinstance(v, int) for v in values):
            new_info[key] = [(v[0] + shift, v[1] + shift) for v in values]
        else:
            # Handle other types if necessary
            continue
    return new_info

def scale_info(info, scale_factor: float = 1.0):
    scaled_info = {}
    for key, values in info.items():
        if isinstance(values, list) and len(values) == 2 and all(isinstance(v, int) for v in values):
            scaled_info[key] = [(int(v[0] * scale_factor), int(v[1] * scale_factor)) for v in values]
        else:
            # Handle other types if necessary
            continue
    return scaled_info

def convert_csv_to_info(csv_path):
    info = {}
    with open(csv_path, 'r', encoding='UTF8') as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            tag, name, start, end, length, color = row
            if name not in info:
                info[name] = []
            info[name].append((int(start), int(end)))
    return info

def convert_info_to_csv(info):
    header = ['#', 'Name', 'Start', 'End', 'Length', 'Color']
    data = []
    counter = 1
    for key, values in info.items():
        if isinstance(values, list) and len(values) == 2 and all(isinstance(v, int) for v in values):
            tag = "R%d" % counter
            name = key
            start, end = values
            length = end - start
            color = '%06X' % random.randint(0, 0xFFFFFF) # Generate random 6-digit hex color
            data.append([tag, name, start, end, length, color])
            counter += 1
        else:
            # Handle other types if necessary
            continue
    return header, data

def save_csv(path, info):
    header, data = convert_info_to_csv(info)

    with open(path, 'w', encoding='UTF8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(data)

# This method returns the samplerate from the info dictionary
def get_info_samplerate(info):
    try:
        samplerate = int(info['samplerate'][1])
    except KeyError:
        print("Error: samplerate not found in info")
        exit(1)
    return samplerate

def parse_info(info):
    train_bounds = []
    test_bounds = []
    for key, values in info.items():
        if isinstance(values, list) and len(values) == 2 and all(isinstance(v, int) for v in values):
            if key.endswith("_train"):
                train_bounds.append((key, values))
            elif key.endswith("_test"):
                test_bounds.append((key, values))
        else:
            # Handle other types if necessary
            continue

    return train_bounds, test_bounds

def extract_audio_tag(in_file, path_csv, tag=''):
    """
    Extract audio bounds corresponding to tag occurences in a csv file and return them as numpy.ndarray
    """
    in_data, in_rate = librosa.load(in_file, sr=None, mono=True)
    in_data = librosa.resample(in_data, orig_sr=in_rate, target_sr=in_rate)
    bounds = []
    with open(path_csv) as csv_file:
        csv_reader = csv.reader(csv_file, delimiter=',')
        line_count = 0
        for row in csv_reader:
            if line_count != 0:
                if row[1] == tag:
                    bounds.append([int(row[2]), int(row[3])])
            line_count = line_count + 1
    out = np.ndarray([0], dtype=np.float32)

    for bounds in bounds:
        out = np.append(out, audio_splitter(in_data, bounds, unit='s'))
    return out

def bounds_from_csv(path_csv, tag=''):
    """
    Extract bounds corresponding to tag occurences in a csv file
    """
    bounds = []
    with open(path_csv) as csv_file:
        csv_reader = csv.reader(csv_file, delimiter=',')
        line_count = 0
        for row in csv_reader:
            if line_count != 0:
                if row[1] == tag:
                    bounds.append([int(row[2]), int(row[3])])
            line_count = line_count + 1
    return bounds

def generate_config_file(num_params, num_samples, experiment_name, input_path, params_labels_samples_values, metadata, model_config):
    """
    Generate a complete JSON configuration file for the training code.

    Args:
        num_params (int): Number of parameters to be tuned/configured.
        num_samples (int): Number of samples in the dataset.
        experiment_name (str): Name of the experiment.
        input_path (str): Path to the input audio file.
        params_labels_samples_values (dict): Dictionary where keys are parameter labels and values are lists of sample values for each parameter.
        metadata_dict (dict): Dictionary containing metadata information (version, date, loudness, gain, name, modeled_by, gear_type, gear_make, gear_model, tone_type, samplerate, dataset, license).
        model_config (dict): Dictionary containing model configuration (model, hidden_size, num_layers, unit_type, loss_functions, pre_filt, skip_con, csv_path, samplerate, normalization, inference_device).

    Returns:
        str: JSON string representation of the complete configuration object with model parameters, datasets, metadata, and normalization settings.
    """

    # Generate all combinations of sample values
    params_combinations = list(itertools.product(*params_labels_samples_values.values()))

    # Generate the datasets
    datasets = []
    for i, params in enumerate(params_combinations):
        # Generate the sample name
        sample_name = " ".join(f"{label} {value}" for label, value in zip(params_labels_samples_values.keys(), params))

        # Use the provided input_path
        input_file_path = input_path
        target_path = os.path.join(os.path.dirname(input_path), f"{sample_name}.wav")

        # Create dataset entry with parameter information
        dataset_entry = {
            "input": input_file_path,
            "target": target_path
        }

        # Add parameter names and values to the dataset entry
        for param_label, param_value in zip(params_labels_samples_values.keys(), params):
            dataset_entry[param_label.lower().replace(" ", "_")] = param_value

        datasets.append(dataset_entry)

    # Generate the JSON object with the new format
    json_obj = {
        "model_config": {
            "model": model_config.get("model", "SimpleRNN"),
            "hidden_size": model_config.get("hidden_size", 16),
            "num_layers": model_config.get("num_layers", 1),
            "unit_type": model_config.get("unit_type", "LSTM"),
            "loss_functions": model_config.get("loss_functions", {}),
            "pre_filt": model_config.get("pre_filt", "A-weighting-lp"),
            "skip_con": model_config.get("skip_con", 0),
            "samplerate": model_config.get("samplerate", 48000),
            "normalization": model_config.get("normalization", True),
            "inference_device": model_config.get("inference_device", "MOD AUDIO Dwarf")
        },
        "params": {
            "n": num_params,
            "datasets": datasets,
            "csv": model_config.get("csv_path", "")
        },
        "metadata": metadata
    }

    # Convert the JSON object to a string
    json_str = json.dumps(json_obj, indent=2)

    return json_str

# Fixed EI sensor layout. Must match ei/train.py and ei/cli.py.
MAX_EI_PARAMS = 2   # always upload this many param channels; unused ones are zero-filled

def generate_edge_impulse_dataset(config_path, out_dir=None, max_duration_sec=None, device_name=None):
    """Generate an Edge Impulse Data Acquisition CBOR dataset from real recordings.

    Reads a v2 experiment config, loads each (input, target) recording pair,
    applies the CSV region split, and writes EI CBOR files.

    device_name defaults to metadata['based'] or metadata['name'] from the config,
    or can be explicitly passed (e.g. from --device-name CLI option).

    If max_duration_sec is set (e.g. 30.0), each split (train/test) is capped to
    that duration in seconds to keep EI ingestion and feature generation fast.

    Files are named <entry_idx>_<param_label>_<category>_<chunk>.cbor and placed
    under <out_dir>/training/ and <out_dir>/testing/.

    Returns the output directory path.
    """
    import json as _json
    import time as _time
    import soundfile as _sf

    with open(config_path) as f:
        config = _json.load(f)

    if "model_config" not in config:
        raise ValueError(f"{config_path} is not a v2 config (missing model_config)")

    meta = config.get("metadata", {})
    resolved_device_name = device_name or meta.get("based") or meta.get("name") or "AIDA-X_CAPTURE"

    params_cfg   = config.get("params", {})
    n_params     = params_cfg.get("n", 0)
    datasets     = params_cfg.get("datasets", [])
    csv_path_cfg = params_cfg.get("csv", "")
    samplerate   = int(config.get("model_config", {}).get("samplerate", 48000))
    # Segment duration is 500 ms (0.5 s), derived from samplerate:
    # at 48000 Hz -> 24000 samples; at 44100 Hz -> 22050 samples.
    # Can also be explicitly specified via training.segment_length.
    segment_ms = float(config.get("training", {}).get("segment_ms", 500.0))
    segment_length = int(config.get("training", {}).get("segment_length", int(round(segment_ms * samplerate / 1000.0))))

    param_names = sorted(datasets[0]["params"].keys()) if datasets and datasets[0].get("params") else []

    # Always write MAX_EI_PARAMS param channels so the EI project axes are fixed.
    # Unused channels are zero-filled; ei/train.py slices them away using n_params.
    padded_param_names = list(param_names)
    pad_idx = 0
    while len(padded_param_names) < MAX_EI_PARAMS:
        pname = f"param_{pad_idx}"
        if pname not in padded_param_names:
            padded_param_names.append(pname)
        pad_idx += 1
    sensors = [{"name": "input_audio", "units": "wav"}]
    for name in padded_param_names:
        sensors.append({"name": name, "units": "scalar"})
    sensors.append({"name": "target_audio", "units": "wav"})

    if out_dir is None:
        out_dir = os.path.join(os.path.dirname(os.path.dirname(config_path)),
                               "dataset", "edgeimpulse")
    train_dir = os.path.join(out_dir, "training")
    test_dir  = os.path.join(out_dir, "testing")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir,  exist_ok=True)

    total_train = total_test = 0

    for entry_idx, entry in enumerate(datasets):
        input_path  = entry.get("input",  "")
        target_path = entry.get("target", "")
        param_vals  = entry.get("params", {})
        if not input_path or not target_path:
            continue

        param_label = "_".join(f"{k}{v}" for k, v in sorted(param_vals.items())) or str(entry_idx)

        inp_data, inp_sr  = _sf.read(input_path,  dtype="float32", always_2d=False)
        tgt_data, tgt_sr  = _sf.read(target_path, dtype="float32", always_2d=False)
        if inp_data.ndim > 1: inp_data = inp_data[:, 0]
        if tgt_data.ndim > 1: tgt_data = tgt_data[:, 0]

        # Resample to config samplerate if needed using scipy (no numba dependency)
        if inp_sr != samplerate:
            from math import gcd as _gcd
            from scipy.signal import resample_poly as _rp
            g = _gcd(inp_sr, samplerate)
            inp_data = _rp(inp_data, samplerate // g, inp_sr // g).astype(np.float32)
        if tgt_sr != samplerate:
            from math import gcd as _gcd
            from scipy.signal import resample_poly as _rp
            g = _gcd(tgt_sr, samplerate)
            tgt_data = _rp(tgt_data, samplerate // g, tgt_sr // g).astype(np.float32)

        # Time-align target audio to input audio using proximity-anchored xcorr
        from core.dataset.prepare import align
        tgt_data = align(inp_data, tgt_data, samplerate)

        n = min(len(inp_data), len(tgt_data))
        inp_data = inp_data[:n]
        tgt_data = tgt_data[:n]

        # Determine train/test bounds from CSV using core/dataset/prepare logic
        csv_path = csv_path_cfg if csv_path_cfg and os.path.exists(csv_path_cfg) else ""
        if csv_path:
            from pathlib import Path as _Path
            from core.dataset.prepare import _regions_from_csv
            regions = _regions_from_csv(_Path(csv_path), samplerate=samplerate, original_samplerate=inp_sr)
            train_bounds = [("train", b) for b in regions.get("train", [])]
            test_bounds  = [("test", b) for b in regions.get("val", []) + regions.get("test", [])]
        else:
            train_bounds = []
            test_bounds  = []

        if not train_bounds and not test_bounds:
            split = int(n * 0.8)
            train_bounds = [("train", (0, split))]
            test_bounds  = [("test",  (split, n))]

        def _write_segment(bounds, category, dir_path, idx_label):
            nonlocal total_train, total_test
            segs_in  = []
            segs_tgt = []
            for _, (s, e) in bounds:
                s, e = max(0, s), min(n, e)
                if e > s:
                    segs_in.append(inp_data[s:e])
                    segs_tgt.append(tgt_data[s:e])
            if not segs_in:
                return
            x = np.concatenate(segs_in).astype(np.float32)
            y = np.concatenate(segs_tgt).astype(np.float32)
            m = min(len(x), len(y))

            if max_duration_sec is not None and max_duration_sec > 0:
                max_samples = int(max_duration_sec * samplerate)
                m = min(m, max_samples)
                x = x[:m]
                y = y[:m]

            # Write pre-windowed CBOR files matching the training segment length.
            # When each file's length matches the impulse window size exactly, Edge Impulse
            # creates 1 window per file instantly without expensive sliding-window loops.
            import cbor2 as _cbor2

            max_samples_per_file = segment_length
            chunk_idx = 0
            for chunk_start in range(0, m, max_samples_per_file):
                chunk_end = min(chunk_start + max_samples_per_file, m)
                cx = x[chunk_start:chunk_end]
                cy = y[chunk_start:chunk_end]
                cm = len(cx)

                # Discard trailing incomplete segments shorter than segment_length so all windows match
                if cm < segment_length and chunk_start > 0:
                    continue

                cols = [cx.astype(np.float32).tolist()]
                for pname in padded_param_names:
                    cols.append([float(param_vals.get(pname, 0.0))] * cm)
                cols.append(cy.astype(np.float32).tolist())
                values = list(zip(*cols))

                payload = {
                    "protected": {"ver": "v1", "alg": "HS256", "iat": int(_time.time())},
                    "signature": "0" * 64,
                    "payload": {
                        "device_name":  resolved_device_name,
                        "device_type":  "AIDA-X_TRAINER",
                        "interval_ms":  1000.0 / samplerate,
                        "sensors":      sensors,
                        "values":       values,
                    },
                }
                fname = f"{idx_label}_{param_label}_{category}_{chunk_idx}.cbor"
                fpath = os.path.join(dir_path, fname)
                with open(fpath, "wb") as f:
                    f.write(_cbor2.dumps(payload))
                if category == "train":
                    total_train += 1
                else:
                    total_test += 1
                chunk_idx += 1

        _write_segment(train_bounds, "train", train_dir, entry_idx)
        _write_segment(test_bounds,  "test",  test_dir,  entry_idx)

    print(f"EI dataset written to {out_dir}  "
          f"({total_train} train, {total_test} test files)")
    return out_dir
