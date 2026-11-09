# -*- coding: utf-8 -*-
"""
AIDA-X Dataset and Signal Generation Utilities

Methods to generate calibration signals, sweeps, and dataset measurements
for amplifier and virtual analog modeling experiments.

The test signals and sweeps modulated with an exponential/quadratic amplitude curve,
engineered to stimulate the edge-of-breakup non-linearities in tube amplifiers,
are based on and inspired by Oleg Kapitonov's tubeAmp-Designer project:
https://github.com/olegkapitonov/tubeAmp-Designer.git
Copyright (c) 2020 Oleg Kapitonov (SPDX-License-Identifier: GPL-3.0-only).

Copyright (c) 2025 Aida DSP (Massimo Pennazio)
SPDX-License-Identifier: MIT
"""

import os, shutil
import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from scipy import signal
from scipy.signal import chirp
import soundfile as sf

import json
import itertools

def generate_measures_dataset(silence_duration=500, first_impulse_position=0, second_impulse_position=1000, low_freq=1000, high_freq=16000, sine_sweep_duration=2000, white_noise_duration=1000, samplerate: int = 48000):
    # Silence
    silence = np.zeros(int(silence_duration * samplerate // 1000))

    # Blips
    blips = np.zeros(int(1500 * samplerate // 1000))  # 1.5 seconds of audio for the blips
    blips[int(first_impulse_position * samplerate // 1000)] = 1
    blips[int(second_impulse_position * samplerate // 1000)] = 1

    # Sine sweeps
    sine_sweep_samples = int(sine_sweep_duration * samplerate // 1000)
    t = np.linspace(0, sine_sweep_duration/float(1000), sine_sweep_samples, endpoint=False)
    sine_sweeps = np.array([chirp(t, f0=low_freq, f1=high_freq, t1=sine_sweep_duration/float(1000), method='logarithmic') for _ in range(5)])

    # White noise
    white_noises_samples = int(white_noise_duration * samplerate // 1000)
    white_noises = np.array([np.random.normal(0, 1, white_noises_samples) for i in range(1, 5)])

    # Normalize sine sweeps and white noises
    sine_sweeps = sine_sweeps / np.max(np.abs(sine_sweeps), axis=1, keepdims=True)
    white_noises = white_noises / np.max(np.abs(white_noises), axis=1, keepdims=True)

    # Coefficients for amplitude increase
    dB_values = np.linspace(-40, -3, max(len(sine_sweeps), len(white_noises)))
    coeffs = 10**(dB_values / 20)

    # Apply coefficients to sine sweeps and white noises
    sine_sweeps = np.array([sine_sweeps[i] * coeffs[i] for i in range(len(sine_sweeps))])
    white_noises = np.array([white_noises[i] * coeffs[i+1] for i in range(len(white_noises))])

    # Concatenate all
    waveform = np.concatenate([silence, blips, *sine_sweeps, *white_noises]).astype(np.float32)

    # Generate info dictionary
    info = {
        'noise': (0, len(silence)),
        'blips': (len(silence) + int(first_impulse_position * samplerate // 1000), len(silence) + int(first_impulse_position * samplerate // 1000) + int(second_impulse_position * samplerate // 1000)),
        'sine_sweeps': (len(silence) + len(blips), len(silence) + len(blips) + (len(sine_sweeps) * sine_sweep_samples)),
        'white_noises': (len(silence) + len(blips) + (len(sine_sweeps) * sine_sweep_samples), len(silence) + len(blips) + (len(sine_sweeps) * sine_sweep_samples) + (len(white_noises) * white_noises_samples)),
        'number_of_sine_sweeps': len(sine_sweeps),
        'number_of_white_noises': len(white_noises)
    }

    return waveform, info

_V1_CALIBRATION_FREQS = [200, 600, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000, 12000, 25000, 35000, 50000, 80000]
_V1_CALIBRATION_FREQS_HZ = [31.847, 95.493, 238.732, 318.31, 397.887, 477.464, 557.042, 636.619, 716.197, 795.775, 1909.86, 3981.07, 5570.49, 7957.75, 12732.4]
_V1_FREQ_WEIGHTS = [1.0, 0.8, 0.75, 0.6, 0.55, 0.5, 0.5, 0.4, 0.35, 0.3, 0.25, 0.2, 0.35, 0.75, 1.0]
def createTestFile_v1(calibration_freqs=_V1_CALIBRATION_FREQS, freq_weights=_V1_FREQ_WEIGHTS, samplerate: int = 48000):
    """
    Creates calibration signals and edge-of-breakup test signals.

    Generates sine tones across calibration frequencies modulated with an
    exponential/quadratic amplitude envelope (i / (N - 1))^2, engineered to
    progressively drive guitar amplifiers into their non-linear edge-of-breakup regime.
    Includes silence intervals and a logarithmic chirp sweep.

    Based on the original code from tubeAmp-Designer:
    https://github.com/olegkapitonov/tubeAmp-Designer.git

    Copyright (c) 2020 Oleg Kapitonov
    SPDX - License - Identifier: GPL-3.0-only
    """
    TEST_SIGNAL_LENGTH_SEC = 1  # Define these as per your requirements
    TEST_SIGNAL_PAUSE_LENGTH_SEC = 0.1  # Define these as per your requirements
    POINTS_NUM = len(calibration_freqs) # Assuming calibration_freqs and freq_weights are of same length

    nSamples_signal = int(TEST_SIGNAL_LENGTH_SEC * samplerate)
    nSamples_pause = int(TEST_SIGNAL_PAUSE_LENGTH_SEC * samplerate)

    testSignal = []
    info = {}

    # Create 1 sec of silence
    start = len(testSignal)
    testSignal.extend([0.0] * int(samplerate * 1))
    info["silence_1"] = (start, len(testSignal))

    # Create "breakup" test signal
    for j in range(POINTS_NUM):
        start = len(testSignal)
        for i in range(nSamples_signal):
            frameData = freq_weights[j] * pow(i / (nSamples_signal - 1.0), 2) * np.sin(calibration_freqs[j] * i / samplerate)
            testSignal.append(frameData)
        info[f"breakup_{j+1}"] = (start, len(testSignal))

        start = len(testSignal)
        for k in range(len(testSignal) - 1, -1, -1):
            if (testSignal[k] * testSignal[k - 1]) < 0.0:
                break
            else:
                testSignal[k] = 0.0

        start = len(testSignal)
        testSignal.extend([0.0] * nSamples_pause)
        info[f"pause_{j+1}"] = (start, len(testSignal))

    # 1 sec of silence
    start = len(testSignal)
    testSignal.extend([0.0] * int(samplerate * 1))
    info["silence_2"] = (start, len(testSignal))

    # Create sweep signal
    start = len(testSignal)
    testSignal.extend([0.0] * int(samplerate * 10))
    t = np.linspace(0, 10, samplerate * 10, endpoint=False)
    testSignal[start:] = chirp(t, f0=20.0, f1=samplerate / 2.0, t1=10, method='logarithmic', phi=0.01)
    info["sweep"] = (start, len(testSignal))

    # 1 sec of silence
    start = len(testSignal)
    testSignal.extend([0.0] * int(samplerate * 1))
    info["silence_3"] = (start, len(testSignal))

    return np.array(testSignal), info

def generate_sine_wave(frequency, samplerate, duration_samples):
    # Generate the time values
    t = np.arange(duration_samples) / samplerate

    # Generate the sine wave
    sine_wave = np.sin(frequency * t * 2 * np.pi).astype(np.float32)

    return sine_wave

def generate_input_dataset(
    out_wav: Union[str, Path] = "input.wav",
    out_csv: Union[str, Path] = "input.csv",
    samplerate: int = 48000,
    include_breakup: bool = True,
    subtype: str = "PCM_24",
) -> Tuple[str, str]:
    """Generates an excitation input audio dataset in standard WAV format and
    matching Reaper CSV region markers file.

    The excitation waveform contains:
    - Initial calibration silence and timing blips (for delay calibration)
    - Multitone logarithmic sine sweeps and white noise bursts
    - Optional Oleg Kapitonov edge-of-breakup test tones and sweeps (pow 2 amplitude modulated)
    - Samplerate marker for rescaling in Reaper

    Args:
        out_wav: Destination .wav path.
        out_csv: Destination Reaper .csv path.
        samplerate: Audio sample rate in Hz (default 48000).
        include_breakup: Whether to include Kapitonov edge-of-breakup calibration sweeps.
        subtype: WAV PCM subtype (default 'PCM_24').

    Returns:
        Tuple of (out_wav, out_csv) paths.
    """
    meas_wave, meas_info = generate_measures_dataset(samplerate=samplerate)
    combined_info = dict(meas_info)
    combined_wave = meas_wave

    if include_breakup:
        breakup_wave, breakup_info = createTestFile_v1(samplerate=samplerate)
        offset = len(combined_wave)
        shifted_breakup_info = shift_info(breakup_info, shift=offset)
        combined_info.update(shifted_breakup_info)
        combined_wave = np.concatenate([combined_wave, breakup_wave]).astype(np.float32)

    # Samplerate region marker so Reaper CSV can be rescaled across sample rates
    combined_info["samplerate"] = (0, samplerate)

    out_wav_path = Path(out_wav)
    out_csv_path = Path(out_csv)
    out_wav_path.parent.mkdir(parents=True, exist_ok=True)
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)

    sf.write(str(out_wav_path), combined_wave, samplerate, subtype=subtype, format="WAV")
    save_csv(str(out_csv_path), combined_info)

    return str(out_wav_path), str(out_csv_path)


def generate_dataset(experiment_name, num_params, num_samples, device_type, gain_type, genre_type, year, samplerate, is_real_hw):
    # Create the files and return their paths
    meas, info = generate_measures_dataset(samplerate=samplerate)
    dataset = meas
    dir = os.path.join(os.path.dirname(__file__), "Audio/Dataset/" + experiment_name)
    if not os.path.exists(dir):
        os.makedirs(dir)
    dst = os.path.join(os.path.dirname(__file__), "Audio/Dataset/" + experiment_name + "/" + "input.wav")
    sf.write(dst, dataset, samplerate, subtype='PCM_24', format='WAV')
    csv = os.path.join(os.path.dirname(__file__), "Audio/Dataset/" + experiment_name + "/" + "input.csv")
    save_csv(csv, info)
    return [dst, csv]

def shift_info(info, shift: int = 0):
    new_info = {}
    for key, value in info.items():
        new_info[key] = (value[0] + shift, value[1] + shift)
    return new_info

def scale_info(info, scale_factor: float = 1.0):
    scaled_info = {}
    for key, value in info.items():
        scaled_info[key] = tuple(int(v * scale_factor) for v in value)
    return scaled_info

def convert_csv_to_info(csv_path):
    info = {}
    with open(csv_path, 'r', encoding='UTF8') as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            tag, name, start, end, length, color = row
            info[name] = (int(start), int(end))
    return info

def convert_info_to_csv(info):
    header = ['#', 'Name', 'Start', 'End', 'Length', 'Color']
    data = []
    counter = 1
    for key, value in info.items():
        if type(value) == int:
            pass
        else:
            tag = "R%d" % counter
            name = key
            start = value[0]
            end = value[1]
            length = end - start
            color = 'FFFF00' # Pick a color
            data.append([tag, name, start, end, length, color])
            counter += 1

    return header, data

def save_csv(path, info):
    header, data = convert_info_to_csv(info)

    with open(path, 'w', encoding='UTF8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(data)

# This method deducts the samplerate from the noise duration,
# which is passed as an argument in milliseconds.
def get_info_samplerate(info, noise_duration: float = 500):
    noise_duration_info = info['noise'][1] - info['noise'][0]
    samplerate = int(noise_duration_info / (noise_duration / 1000.0))
    return samplerate

# This method generates the dataset portion of the JSON configuration file used by training code.
# The params_labels_samples_values is a dictionary where the keys are the parameter labels and the values
# are lists of sample values.
def generate_config_json_dataset(num_params, num_samples, experiment_name, input_path, params_labels_samples_values):
    # Generate all combinations of sample values
    params_combinations = list(itertools.product(*params_labels_samples_values.values()))

    # Generate the datasets
    datasets = []
    for i, params in enumerate(params_combinations):
        # Generate the sample name
        sample_name = " ".join(f"{label} {value}" for label, value in zip(params_labels_samples_values.keys(), params))

        # Use the provided input_path
        input_file_path = input_path
        target_path = os.path.join(os.path.dirname(input_path), f"{sample_name}.flac")
        datasets.append({
            "params": list(params),
            "input": input_file_path,
            "target": target_path
        })

    # Generate the JSON object
    json_obj = {
        "n": num_params,
        "datasets": datasets
    }

    # Convert the JSON object to a string
    json_str = json.dumps(json_obj, indent=2)

    return json_str
