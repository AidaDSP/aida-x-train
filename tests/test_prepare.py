"""Tests for core.dataset.prepare — alignment and polarity handling.

Each synthetic signal is built from a minimal set of components:
  - a short noise floor (to let find_blip calibrate its threshold)
  - a rectangular blip at a known sample position
  - a burst of sinusoidal programme content after the blip

The target signal is constructed by:
  1. delaying the input by a known number of samples
  2. optionally inverting it (polarity = -1) to simulate a high-gain
     tube preamp whose odd number of cascading triode stages flips phase

After align() runs, the target should lag the input by at least
CAUSAL_MARGIN samples, regardless of polarity.
"""

import numpy as np
import pytest

from core.dataset.prepare import (
    CAUSAL_MARGIN,
    PrepareError,
    _detect_polarity,
    _refine_delay,
    align,
    find_blip,
)

SR = 44100  # sample rate used throughout


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_signal(delay_samples: int = 0, polarity: int = 1,
                 samplerate: int = SR) -> tuple:
    """Build a (input, target) pair with a known integer sample delay.

    Layout (all times in samples at *samplerate*):
      [0   … 0.08 s)   silence (noise floor ≈ 0)
      [0.08 … 0.20 s)  low-level noise  (amplitude 5e-4, for threshold calibration)
      [0.25 s]         alignment blip   (amplitude 1.0, single-sample impulse)
      [0.40 … end)     sinusoidal programme content
    """
    length = int(2.5 * samplerate)
    x = np.zeros(length, dtype=np.float32)

    # Noise floor in the calibration window
    noise_start = int(0.08 * samplerate)
    noise_end   = int(0.20 * samplerate)
    rng = np.random.default_rng(42)
    x[noise_start:noise_end] = rng.uniform(-5e-4, 5e-4, noise_end - noise_start)

    # Blip
    blip_pos = int(0.25 * samplerate)
    x[blip_pos] = 1.0

    # Programme content (multi-tone so the xcorr has clear structure)
    t = np.arange(length) / samplerate
    programme_start = int(0.40 * samplerate)
    x[programme_start:] += 0.5 * np.sin(2 * np.pi * 82.0   * t[programme_start:])
    x[programme_start:] += 0.3 * np.sin(2 * np.pi * 440.0  * t[programme_start:])
    x[programme_start:] += 0.2 * np.sin(2 * np.pi * 1200.0 * t[programme_start:])

    # Build target: delay then optionally invert
    y = np.zeros(length, dtype=np.float32)
    if delay_samples < length:
        y[delay_samples:] = (polarity * x)[: length - delay_samples]

    return x, y


# ---------------------------------------------------------------------------
# _detect_polarity
# ---------------------------------------------------------------------------

class TestDetectPolarity:
    def test_non_inverting(self):
        x, y = _make_signal(delay_samples=100, polarity=+1)
        assert _detect_polarity(x, y, SR) == +1

    def test_inverting(self):
        x, y = _make_signal(delay_samples=100, polarity=-1)
        assert _detect_polarity(x, y, SR) == -1


# ---------------------------------------------------------------------------
# _refine_delay
# ---------------------------------------------------------------------------

class TestRefineDelay:
    @pytest.mark.parametrize("true_delay", [50, 100, 200, 500])
    def test_non_inverting_amp(self, true_delay):
        """Raw xcorr argmax finds the correct delay on a non-inverting amp."""
        x, y = _make_signal(delay_samples=true_delay, polarity=+1)
        coarse = find_blip(y, SR) - find_blip(x, SR)
        refined = _refine_delay(x, y, coarse, SR)
        assert abs(refined - true_delay) <= 2  # within 2 samples

    @pytest.mark.parametrize("true_delay", [50, 100, 200, 500])
    def test_phase_inverted_amp(self, true_delay):
        """Phase-inverted target: proximity anchor selects the correct alignment peak.

        On an inverting device, raw xcorr argmax lands on the positive rebound
        half-cycle rather than the true structural onset. The proximity-anchored
        refinement must select the negative peak and recover the true delay.
        """
        x, y = _make_signal(delay_samples=true_delay, polarity=-1)
        coarse = find_blip(y, SR) - find_blip(x, SR)
        refined = _refine_delay(x, y, coarse, SR)
        assert abs(refined - true_delay) <= 2

    def test_inverting_argmax_is_wrong(self):
        """Confirm that naive argmax gives the wrong answer on an inverting signal.

        Regression check: on a phase-inverting signal, argmax chooses the
        positive rebound half-cycle, resulting in an error of roughly half
        the excitation fundamental period.
        """
        from scipy.signal import correlate

        true_delay = 200
        x, y = _make_signal(delay_samples=true_delay, polarity=-1)
        coarse = find_blip(y, SR) - find_blip(x, SR)

        window = min(int(10.0 * SR), len(x) // 4)
        start  = max(find_blip(x, SR) + SR, len(x) // 8)
        radius = max(64, int(0.02 * SR))
        low    = start + coarse - radius
        high   = start + coarse + window + radius

        corr = correlate(y[low:high], x[start:start+window], mode='valid', method='fft')
        naive_delay = coarse + int(corr.argmax()) - radius  # polarity-unaware

        # The naive argmax must be wrong for an inverting amp
        assert abs(naive_delay - true_delay) > 5, (
            "argmax gave the correct answer for an inverting amp — "
            "the test signal may not exercise the polarity ambiguity"
        )


# ---------------------------------------------------------------------------
# align
# ---------------------------------------------------------------------------

class TestAlign:
    def test_aligned_signal_has_correct_length(self):
        x, y = _make_signal(delay_samples=200, polarity=+1)
        assert len(align(x, y, SR)) == len(x)

    def test_alignment_removes_known_delay(self):
        """After alignment the programme burst should be synchronised with input."""
        true_delay = 300
        x, y = _make_signal(delay_samples=true_delay, polarity=+1)
        y_aligned = align(x, y, SR)

        programme_start = int(0.40 * SR)
        corr = float(np.dot(
            x[programme_start : programme_start + 100],
            y_aligned[programme_start : programme_start + 100],
        ))
        assert corr > 0, "aligned target does not correlate with input at programme start"

    @pytest.mark.parametrize("polarity", [+1, -1])
    def test_causal_margin_applied(self, polarity):
        """The first sample of the aligned target must be silence.

        delay = refined + CAUSAL_MARGIN.  Since the programme burst in y
        starts at 0.40 s and the delay is much smaller, y_aligned[0] must
        come from the pre-burst silence in y.
        """
        true_delay = 200
        x, y = _make_signal(delay_samples=true_delay, polarity=polarity)
        y_aligned = align(x, y, SR)
        assert y_aligned[0] == pytest.approx(0.0, abs=1e-5)

    def test_phase_inverted_amp_does_not_raise(self):
        """An inverting amp must not trigger the causality guard."""
        x, y = _make_signal(delay_samples=150, polarity=-1)
        y_aligned = align(x, y, SR)
        assert len(y_aligned) == len(x)

    def test_offset_shifts_delay(self):
        """A positive align_offset reduces the effective delay."""
        x, y = _make_signal(delay_samples=300, polarity=+1)
        y_no_offset   = align(x, y, SR, offset=0)
        y_with_offset = align(x, y, SR, offset=10)
        p = int(0.40 * SR)
        assert not np.allclose(y_no_offset[p:p+20], y_with_offset[p:p+20])

    def test_mismatched_signals_raise(self):
        """Reversed input/target (target precedes input) must raise PrepareError."""
        x, y = _make_signal(delay_samples=200, polarity=+1)
        with pytest.raises(PrepareError, match="negative"):
            align(y, x, SR)
