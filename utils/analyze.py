# -*- coding: utf-8 -*-
"""

AIDA-X-TRAIN Gradio UI

This file contains the methods to analyze the audio data.

"""

import numpy as np
from scipy import signal, interpolate, fftpack

def peak(data, target=None):
    """
    Based on pyloudnorm from https://github.com/csteinmetz1/pyloudnorm/blob/1fb914693e07f4bea06fdb2e4bd2d6ddc1688a9e/pyloudnorm/normalize.py#L5
    Copyright (c) 2021 Steinmetz, Christian J. and Reiss, Joshua D.
    SPDX - License - Identifier: MIT
    """
    """ Peak normalize a signal.

    Normalize an input signal to a user specifed peak amplitude.
    Params
    -------
    data : ndarray
        Input multichannel audio data.
    target : float
        Desired peak amplitude in dB. If not provided, returns measured peak level in dB.
    Returns
    -------
    output : ndarray / np.float32
        Peak normalized output data or measured peak level in dB.
    """
    # Find the amplitude of the largest peak
    current_peak = np.max(np.abs(data))

    # If no target is provided, it's a measure
    if not target:
        return np.multiply(20.0, np.log10(current_peak)).astype(np.float32)

    # Calculate the gain needed to scale to the desired peak level
    gain = np.power(10.0, target/20.0) / current_peak
    output = gain * data

    # Check for potentially clipped samples
    if np.max(np.abs(output)) >= 1.0:
        print("Possible clipped samples in output.")

    return output

def findBreakupPoint(calibration_freq, data, samplerate):
    """
    Based on the original code from tubeAmp-Designer

    https://github.com/olegkapitonov/tubeAmp-Designer.git

    Copyright (c) 2020 Oleg Kapitonov
    SPDX - License - Identifier: GPL-3.0-only
    """
    calibration_freq_hz = calibration_freq / (2 * np.pi)

    periodInSamples = samplerate / calibration_freq_hz
    periodsNum = len(data) / periodInSamples

    rmsArray = []
    for j in np.arange(int(periodsNum) - 2):
        rmsSum = 0.0
        for i in np.arange(int(periodInSamples)):
            rmsSum += np.power(data[i + j * int(periodInSamples)], 2)
        rms = np.sqrt(np.sqrt(rmsSum / periodInSamples))
        rmsArray.append((rms, j * periodInSamples + periodInSamples / 2))

    stepCoeff = rmsArray[-1][0] / np.power(rmsArray[-1][1], 1)
    breakupMax = 0.0
    breakupMaxTime = 0.0
    breakupRmsAtMax = 0.0
    breakupIsBad = False
    noiseFloor = rmsArray[0][0] * 1.2

    for i in np.arange(len(rmsArray) - 1):
        denoisedValue = rmsArray[i][0] - noiseFloor
        if denoisedValue < 0:
            denoisedValue = 0.0
        errorValue = np.abs(denoisedValue - np.power(rmsArray[i][1], 1) * stepCoeff)
        if errorValue > breakupMax:
            breakupMax = errorValue
            breakupMaxTime = rmsArray[i][1]
            breakupRmsAtMax = rmsArray[i][0]

    if ((np.abs(breakupRmsAtMax - rmsArray[-1][0]) / rmsArray[-1][0] > 0.2)):
        breakupIsBad = True
    else:
        breakupIsBad = False

    breakupMaxTimeS = breakupMaxTime / samplerate

    return breakupMax, breakupMaxTime, breakupRmsAtMax, breakupIsBad, breakupMaxTimeS

def findBreakupPoints(calibration_freqs, data, info, samplerate: int = 48000):
    breakupPoints = {}
    info_ = {}
    counter = 0
    for key in info:
        if key.startswith('breakup_'):
            start, end = info[key]
            chunk = data[start:end]
            Max, MaxTime, RmsAtMax, IsBad, MaxTimeS = findBreakupPoint(calibration_freqs[counter], chunk, samplerate)
            breakupPoints[calibration_freqs[counter]] = Max, MaxTime, IsBad, MaxTimeS
            if IsBad:
                info_[f"clean_bad_{counter+1}"] = (start, int(MaxTime) + start)
            else:
                info_[f"clean_{counter+1}"] = (start, int(MaxTime) + start)
            counter += 1
    return breakupPoints, info_

def findResponse(calibration_freqs, freq_weights, data, info, samplerate: int = 48000):
    breakupPoints, _ = findBreakupPoints(calibration_freqs, data, info, samplerate)
    responsePoints = np.zeros(len(calibration_freqs))

    # Calculate the response points based on the response times at breakup points and the freq weights
    POINTS_NUM = len(calibration_freqs) # Assuming calibration_freqs and freq_weights are of same length
    for j in range(POINTS_NUM):
        responsePoints[j] = breakupPoints[calibration_freqs[j]][-1] * breakupPoints[calibration_freqs[j]][-1] / freq_weights[j]

    # Normalize the response points
    maxResponse = max(responsePoints)
    for j in range(POINTS_NUM):
        responsePoints[j] = responsePoints[j] / maxResponse
        if responsePoints[j] < 0.01:
            responsePoints[j] = 0.01

    w_in = np.array(calibration_freqs)
    A_in = responsePoints
    IR_size = 4096
    return frequency_response_to_impulse_response(w_in, A_in, IR_size, samplerate)

def frequency_response_to_impulse_response(w_in, A_in, IR_size, samplerate: int = 48000):
    # Extend the frequency and amplitude arrays by adding a far point
    far_point = A_in[-1] / 100.0
    far_point_w = w_in[-1] * 10.0
    A_in = np.append(A_in, far_point)
    w_in = np.append(w_in, far_point_w)

    # Create symmetric amplitude and frequency arrays
    A_sym = np.concatenate((np.log(A_in[::-1]), np.log(A_in)))
    w_sym = np.concatenate((-np.log10(w_in[::-1]), np.log10(w_in)))

    # Calculate the frequency step size for the spectrum
    spectrum_freq_step = samplerate / IR_size
    # Calculate the number of points for the Hilbert transform
    hilbert_count = 2 * int(np.floor(far_point_w / 2.0 / np.pi / spectrum_freq_step))

    # Create a cubic spline interpolation of the symmetric amplitude response
    spline = interpolate.CubicSpline(w_sym, A_sym)
    # Initialize arrays for the interpolated log amplitude response and the frequency values
    Alog = np.zeros(hilbert_count)
    ww = np.zeros(hilbert_count)

    # Fill in the interpolated log amplitude response and the frequency values
    for i in range(hilbert_count):
        ww[i] = 2.0 * np.pi * (-spectrum_freq_step * hilbert_count / 2.0 + spectrum_freq_step * hilbert_count / 2.0 * 2.0 / hilbert_count * i)
        if ww[i] < 0:
            Alog[i] = spline(-np.log10(-ww[i]))
        elif ww[i] != 0:
            Alog[i] = spline(np.log10(ww[i]))
        if ww[i] == 0.0:
            Alog[i] = spline(0.0)

    # Perform the FFT of the interpolated log amplitude response
    out = fftpack.fft(Alog)
    out[0] = 0
    out[hilbert_count//2] = 0

    # Perform the Hilbert transform by swapping the real and imaginary parts of the FFT result
    for i in range(1, hilbert_count//2):
        a, b = out[i].real, out[i].imag
        out[i] = complex(-b, a)

    # Perform the inverse FFT to get the minimum phase response
    F = fftpack.ifft(out)
    F_interp = F[hilbert_count//2:] / hilbert_count

    # Initialize an array for the spectrum
    spectrum_count = IR_size // 2 + 1
    spectrum = np.zeros(spectrum_count, dtype=complex)

    # Fill in the spectrum with the amplitude and phase response
    for i in range(1, spectrum_count):
        A = np.exp(Alog[i + hilbert_count//2]) * np.exp(1j * F_interp[i])
        spectrum[i] = A

    spectrum[0] = 0
    # Perform the inverse FFT of the spectrum to get the impulse response
    IR_internal = fftpack.ifft(spectrum, n=IR_size)

    # Find the maximum sample value and the start sample of the impulse
    max_sample = np.max(np.abs(IR_internal))
    impulse_start_sample = 0

    for i in range(IR_size - 1, 3, -1):
        rms = np.sqrt(np.mean(np.square(IR_internal[i-4:i+1])))
        if rms < max_sample / 100.0:
            impulse_start_sample = i
            break

    # Initialize an array for the impulse response
    IR = np.zeros(IR_size)
    # Fill in the impulse response with the shifted and normalized impulse response
    IR[:IR_size - impulse_start_sample] = IR_internal[impulse_start_sample:].real / IR_size
    IR[IR_size - impulse_start_sample:] = IR_internal[:impulse_start_sample].real / IR_size

    return IR
