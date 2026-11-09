import os, shutil, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "../"))

import numpy as np
import soundfile as sf
import librosa

from generate import generate_measures_dataset, createTestFile_v1, save_csv
from generate import _V1_CALIBRATION_FREQS, _V1_FREQ_WEIGHTS
from analyze import findResponse, findBreakupPoints

SAMPLERATE = 48000

waveform, info = createTestFile_v1(calibration_freqs=_V1_CALIBRATION_FREQS, freq_weights=_V1_FREQ_WEIGHTS, samplerate=SAMPLERATE)
print(info)

sf.write('input2.flac', waveform, SAMPLERATE)
save_csv('input2.csv', info)

# Read the dataset from the flac file
path = 'input2_processed.flac'
out_audio, samplerate = librosa.load(path, sr=None, mono=True)
if samplerate != SAMPLERATE:
    print("Is necessary to resample audio file %s from %d to %d" % (path, samplerate, 48000))
    out_audio = librosa.resample(out_audio, orig_sr=samplerate, target_sr=SAMPLERATE)

_, info_clean = findBreakupPoints(_V1_CALIBRATION_FREQS, out_audio, info, SAMPLERATE)
print(info_clean)
save_csv('input2_clean.csv', info_clean)

IR = findResponse(_V1_CALIBRATION_FREQS, _V1_FREQ_WEIGHTS, out_audio, info, SAMPLERATE)

# Save the impulse response to a wav file
sf.write('ir.wav', IR, SAMPLERATE)
