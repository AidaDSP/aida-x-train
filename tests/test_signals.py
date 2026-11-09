import os, shutil, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "../"))

import numpy as np
import soundfile as sf

from core.dataset.signals import generate_input_dataset, generate_measures_dataset, save_csv

waveform, info = generate_measures_dataset(samplerate=48000)
print(info)

sf.write('input1.wav', waveform, 48000, subtype='PCM_24', format='WAV')
save_csv('input1.csv', info)
