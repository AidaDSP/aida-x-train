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

def generate_edge_impulse_dataset(config_path):
    """
    Generate Edge Impulse dataset from config file with multi-channel WAV files.
    Channel layout depends on number of parameters (n):
    - If n=0: 2 channels (Dry, Target)
    - If n=1: 3 channels (Dry, Param1, Target)
    - If n=2: 4 channels (Dry, Param1, Param2, Target)
    - etc.
    Total channels = 2 + n

    Args:
        config_path (str): Path to the JSON config file

    Returns:
        str: Path to generated info.labels file
    """
    import json
    import soundfile as sf

    # Get project root directory
    project_root = os.path.dirname(os.path.dirname(__file__))

    # Read config file
    with open(config_path, 'r') as f:
        config = json.load(f)

    # Extract params section
    params = config.get('params', {})
    n_params = params.get('n', 0) # Number of parameters
    datasets = params.get('datasets', [])
    csv_path = params.get('csv', '')

    # Create output directories for training and testing
    base_dir = os.path.join(project_root, "dataset", "edgeimpulse")
    train_dir = os.path.join(base_dir, "training")
    test_dir = os.path.join(base_dir, "testing")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    # Initialize info.labels structure according to Edge Impulse format
    info_labels = {
        "version": 1,
        "files": []
    }

    # Process each dataset entry
    for param_idx, dataset in enumerate(datasets):
        input_path = dataset.get('input', '')
        target_path = dataset.get('target', '')

        if not input_path or not target_path:
            continue

        # Extract parameter values (excluding 'input' and 'target' keys)
        param_values = []
        for key, value in dataset.items():
            if key not in ['input', 'target'] and isinstance(value, (int, float)):
                param_values.append(float(value))

        # Use first parameter value for filename (or param_idx if no params)
        param_label = f"{param_values[0]:.1f}" if param_values else f"{param_idx}"

        # Load audio files
        try:
            input_data, input_sr = sf.read(input_path)
            target_data, target_sr = sf.read(target_path)
        except Exception as e:
            print(f"Error loading audio files: {e}")
            continue

        # Ensure sample rates match
        if input_sr != target_sr:
            print(f"Warning: Sample rate mismatch for param {param_idx}. Input: {input_sr}, Target: {target_sr}")
            continue

        # Load CSV info if available
        if csv_path and os.path.exists(csv_path):
            csv_info = convert_csv_to_info(csv_path)
        else:
            # If no CSV, treat entire file as single segment
            csv_info = {"full_audio": [0, len(input_data)]}

        # Separate train and test segments based on CSV tags
        train_segments, test_segments = parse_info(csv_info)

        # If no explicit train/test split found, use 80/20 split
        if not train_segments and not test_segments:
            all_segments = [(name, bounds) for name, bounds_list in csv_info.items()
                           for bounds in bounds_list]
            split_point = int(len(all_segments) * 0.8)
            train_segments = all_segments[:split_point] if split_point > 0 else all_segments
            test_segments = all_segments[split_point:] if split_point < len(all_segments) else all_segments[-1:]

        # Generate training file
        train_input_segments = []
        train_target_segments = []
        for segment_name, bounds in train_segments:
            start, end = bounds
            train_input_segments.append(input_data[start:end])
            train_target_segments.append(target_data[start:end])

        if train_input_segments:
            train_input_audio = np.concatenate(train_input_segments)
            train_target_audio = np.concatenate(train_target_segments)

            # Ensure input is mono (1D array) and target is mono
            if len(train_input_audio.shape) > 1:
                train_input_audio = train_input_audio[:, 0]
            if len(train_target_audio.shape) > 1:
                train_target_audio = train_target_audio[:, 0]

            # Ensure both have same length
            min_len = min(len(train_input_audio), len(train_target_audio))
            train_input_audio = train_input_audio[:min_len]
            train_target_audio = train_target_audio[:min_len]

            # Create multi-channel WAV: [Dry, Param1, Param2, ..., ParamN, Target]
            # Total channels = 2 + n_params
            num_channels = 2 + n_params
            multichannel_audio = np.zeros((min_len, num_channels), dtype=np.float32)
            multichannel_audio[:, 0] = train_input_audio # Channel 0: Dry (input)

            # Fill parameter channels (1 to n_params) with DC values
            for i in range(n_params):
                param_val = param_values[i] if i < len(param_values) else 0.0
                multichannel_audio[:, i + 1] = param_val

            multichannel_audio[:, -1] = train_target_audio # Last channel: Target

            # Save training file
            train_file = f"training/param_{param_label}_train.wav"
            sf.write(os.path.join(base_dir, train_file), multichannel_audio, input_sr, subtype='PCM_32')

            # Add to info.labels
            info_labels["files"].append({
                "path": train_file,
                "name": os.path.basename(train_file),
                "category": "training",
                "label": {
                    "type": "label",
                    "label": f"param_{param_label}"
                },
                "metadata": {
                    "sampleRate": input_sr,
                    "channels": num_channels,
                    "param_index": param_idx,
                    "param_values": param_values if param_values else []
                }
            })

        # Generate testing file
        test_input_segments = []
        test_target_segments = []
        for segment_name, bounds in test_segments:
            start, end = bounds
            test_input_segments.append(input_data[start:end])
            test_target_segments.append(target_data[start:end])

        if test_input_segments:
            test_input_audio = np.concatenate(test_input_segments)
            test_target_audio = np.concatenate(test_target_segments)

            # Ensure input is mono (1D array) and target is mono
            if len(test_input_audio.shape) > 1:
                test_input_audio = test_input_audio[:, 0]
            if len(test_target_audio.shape) > 1:
                test_target_audio = test_target_audio[:, 0]

            # Ensure both have same length
            min_len = min(len(test_input_audio), len(test_target_audio))
            test_input_audio = test_input_audio[:min_len]
            test_target_audio = test_target_audio[:min_len]

            # Create multi-channel WAV: [Dry, Param1, Param2, ..., ParamN, Target]
            # Total channels = 2 + n_params
            num_channels = 2 + n_params
            multichannel_audio = np.zeros((min_len, num_channels), dtype=np.float32)
            multichannel_audio[:, 0] = test_input_audio # Channel 0: Dry (input)

            # Fill parameter channels (1 to n_params) with DC values
            for i in range(n_params):
                param_val = param_values[i] if i < len(param_values) else 0.0
                multichannel_audio[:, i + 1] = param_val

            multichannel_audio[:, -1] = test_target_audio # Last channel: Target

            # Save testing file
            test_file = f"testing/param_{param_label}_test.wav"
            sf.write(os.path.join(base_dir, test_file), multichannel_audio, input_sr, subtype='PCM_32')

            # Add to info.labels
            info_labels["files"].append({
                "path": test_file,
                "name": os.path.basename(test_file),
                "category": "testing",
                "label": {
                    "type": "label",
                    "label": f"param_{param_label}"
                },
                "metadata": {
                    "sampleRate": input_sr,
                    "channels": num_channels,
                    "param_index": param_idx,
                    "param_values": param_values if param_values else []
                }
            })

    # Save info.labels file
    info_labels_path = os.path.join(base_dir, "info.labels")
    with open(info_labels_path, 'w') as f:
        json.dump(info_labels, f, indent=2)

    print(f"Generated Edge Impulse dataset in {base_dir}")
    print(f"Total files: {len(info_labels['files'])}")
    print(f"Training files: {len([f for f in info_labels['files'] if f['category'] == 'training'])}")
    print(f"Testing files: {len([f for f in info_labels['files'] if f['category'] == 'testing'])}")

    return info_labels_path
