import os, shutil, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "../"))

import numpy as np

from generate import generate_measures_dataset
from nam_utils import STANDARD_SAMPLE_RATE, _DataInfo, _calibrate_delay_v_all

# Generate measures dataset
waveform, header, data = generate_measures_dataset(samplerate=STANDARD_SAMPLE_RATE)

# Introduce a known delay in the output
delay = 150 # [samples]
waveform = np.roll(waveform, delay)

# Populate _DataInfo
data_info = _DataInfo(
    major_version=-1,
    rate=STANDARD_SAMPLE_RATE,
    t_blips=96_000,
    first_blips_start=0,
    t_validate=0,
    train_start=0,
    validation_start=0,
    noise_interval=(0, 6_000),
    blip_locations=((24_000, 72_000),),
)

# Calibrate the delay in the input-output pair based on blips
delay = _calibrate_delay_v_all(data_info, waveform)
print("Delay: %d" % delay)
