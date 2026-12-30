"""Preparation of the signals: resampling to 32 Hz and a causal high-pass filter. Nothing else is done to them."""
from fractions import Fraction

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt, sosfilt_zi

FS = 32                        # Hz, sampling rate inside the network
WIN_S, HOP_S = 8, 2            # window length and distance between two estimates, seconds
WIN, HOP = FS * WIN_S, FS * HOP_S
SOS = butter(2, 0.4 / (FS / 2), 'high', output='sos')


def causal_highpass(x):
    """Second-order Butterworth filter at 0.4 Hz along the first axis. Removes slow drift and gravity, uses past samples only."""
    zi = sosfilt_zi(SOS)[:, :, None] * x[0][None, None, :]
    return sosfilt(SOS, x, axis=0, zi=zi)[0]


def to_32hz(x, fs):
    """(samples, channels) at fs Hz -> 32 Hz."""
    x = np.asarray(x, float)
    r = Fraction(FS / fs).limit_denominator(1000)
    return x if r == 1 else resample_poly(x - x[0], r.numerator, r.denominator, axis=0) + x[0]
