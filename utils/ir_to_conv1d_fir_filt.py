import os, sys, shutil
sys.path.append(os.path.join(os.path.dirname(__file__), "../"))

import soundfile as sf
import librosa

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import windows
from scipy.signal import freqz
from scipy.signal import savgol_filter
import torch
import torch.nn as nn

from generate import generate_measures_dataset
from nam_utils import STANDARD_SAMPLE_RATE, _DataInfo, _calibrate_delay_v_all

USE_WINDOWING = False

# Generate measures dataset
in_audio, info = generate_measures_dataset(samplerate=int(STANDARD_SAMPLE_RATE))

# Save the dataset to a flac file
sf.write('input.flac', in_audio, int(STANDARD_SAMPLE_RATE))

# Generate fake output, comment to use the real output
shutil.copyfile('input.flac', 'output.flac')

# Read the dataset from the flac file
path = 'output.flac'
out_audio, samplerate = librosa.load(path, sr=None, mono=True)
if samplerate != STANDARD_SAMPLE_RATE:
    print("Is necessary to resample audio file %s from %d to %d" % (path, samplerate, STANDARD_SAMPLE_RATE))
    out_audio = librosa.resample(out_audio, orig_sr=samplerate, target_sr=STANDARD_SAMPLE_RATE)

# Introduce a known delay in the output
delay = 30
out_audio = np.roll(out_audio, delay)

# Populate _DataInfo with the dataset information from header, data
data_info = _DataInfo(
    major_version=1,
    rate=STANDARD_SAMPLE_RATE,
    noise_interval=(0, 6_000),
    first_blips_start=0,
    blip_locations=((24_000, 72_000),),
    t_blips=96_000,
    train_start=0,
    validation_start=0,
    t_validate=0,
)

# Calculate the delay in the input-output pair based on blips
delay = _calibrate_delay_v_all(data_info, out_audio)
print("Delay: %d" % delay)

# Delay compensation
if delay < 0:
    out_audio = np.concatenate(np.zeros(abs(delay)), out_audio).astype(np.float32)
elif delay >= 0:
    out_audio = out_audio[delay:].astype(np.float32)
else:
    print("Error in calculating delay!")
    raise ValueError

# Extract the sine sweep response
sine_sweep_start = info['sine_sweeps'][0]
sine_sweep_end = info['sine_sweeps'][0] + ((info['sine_sweeps'][1] - info['sine_sweeps'][0]) // info['number_of_sine_sweeps'])
sine_sweep_response = out_audio[sine_sweep_start:sine_sweep_end]

# Calculate the impulse response
impulse_response = np.fft.ifft(sine_sweep_response)
impulse_response = np.real(impulse_response)

# Coefficients of the FIR filter are the impulse response,
# windowed if necessary
if USE_WINDOWING:
    window = windows.hamming(len(impulse_response))
    impulse_response_windowed = impulse_response * window / max(window) # Normalize the window, preserve the gain
    fir_filter_coefficients = impulse_response_windowed
else:
    fir_filter_coefficients = impulse_response

# Plot the Bode diagram of the filter
# remember that sweep sine range was from 1000 to 16000 Hz
N = 4096
w, h = freqz(b=fir_filter_coefficients, a=1, worN=N)
plt.figure()
x_axis = w * STANDARD_SAMPLE_RATE / (2 * np.pi) # From normalized frequencies to Hz
print(x_axis[0], x_axis[-1])
h_dB = 20 * np.log10(abs(h))
h_dB_smoothed = savgol_filter(h_dB, N//5, 3)
plt.semilogx(x_axis, h_dB_smoothed)
xlim_lower = 1000
xlim_upper = 16000
ylim_upper = 20 * np.log10(max(abs(h))) + 5
ylim_lower = ylim_upper - 50
plt.xlim([xlim_lower, xlim_upper])
plt.ylim([ylim_lower, ylim_upper])
title = "FIR filter frequency response"
plt.title(title)
plt.xlabel('Frequency [Hz]')
plt.ylabel('Amplitude [dB]')
plt.grid(which='both', axis='both')
plt.savefig(title + ".jpeg")
#plt.show()

exit(0)

# Implement the FIR filter with torch.nn.Conv1d
class FIRFilter(nn.Module):
    def __init__(self, impulse_response):
        super(FIRFilter, self).__init__()
        self.impulse_response = torch.tensor(impulse_response, dtype=torch.float).unsqueeze(0).unsqueeze(0)
        self.conv = nn.Conv1d(1, 1, kernel_size=self.impulse_response.shape[2], padding=self.impulse_response.shape[2]//2, bias=False)
        self.conv.weight = nn.Parameter(self.impulse_response)

    def forward(self, x):
        return self.conv(x)

# Test the FIR filter
fir_filter_torch = FIRFilter(impulse_response)
test_signal = torch.randn(1, 1, 1000)
filtered_signal = fir_filter_torch(test_signal)