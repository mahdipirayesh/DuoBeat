"""DuoBeat for your own recordings."""
from dataclasses import dataclass

import numpy as np
import torch

from .inference import calibrate, hr_and_raw_confidence, load_checkpoint, posteriors
from .paths import DEFAULT_MODEL
from .signals import FS, HOP, HOP_S, WIN, WIN_S, causal_highpass, to_32hz


@dataclass
class Estimate:
    """One value every 2 s. Each describes the 8 s that end at `time`."""
    time: np.ndarray           # seconds since the start of the recording
    hr: np.ndarray             # heart rate, BPM
    confidence: np.ndarray     # probability that hr is within 5 BPM of the ECG
    probability: np.ndarray    # (windows, 191): P(HR) for 30, 31, ... 220 BPM

    def reported(self, threshold=0.8):
        """The heart rate where the confidence reaches the threshold, NaN elsewhere."""
        return np.where(self.confidence >= threshold, self.hr, np.nan)


class DuoBeat:
    """
    >>> model = DuoBeat()
    >>> out = model(ppg, acc, fs_ppg=64, fs_acc=32)
    >>> out.time, out.reported(0.8)
    """

    def __init__(self, model=DEFAULT_MODEL, device=None):
        """model: a file from models/, or one you trained yourself."""
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        self.net, self.scale, self.info = load_checkpoint(model, self.device)

    def __call__(self, ppg, acc, fs_ppg, fs_acc=None, pulse_up=True):
        """
        ppg       (samples,), any unit. More than one optical channel: pass their mean
        acc       (samples, 3), in g, gravity included or not
        fs_ppg    sampling rate of the PPG in Hz, fs_acc of the accelerometer (default: the same)
        pulse_up  False if the signal falls when blood arrives, as the raw light intensity of the Samsung Galaxy Watch does

        Both signals must start at the same moment and be continuous. Cut a recording at every gap longer than half a second and
        call the model once for each piece.
        """
        ppg, acc = np.asarray(ppg, float), np.asarray(acc, float)
        if ppg.ndim != 1 or acc.ndim != 2 or acc.shape[1] != 3:
            raise ValueError(f'expected ppg (samples,) and acc (samples, 3), got {ppg.shape} and {acc.shape}')
        if not (np.isfinite(ppg).all() and np.isfinite(acc).all()):
            raise ValueError('the signals contain NaN: cut the recording at the gaps and pass each piece on its own')
        x = causal_highpass(to_32hz(ppg[:, None] if pulse_up else -ppg[:, None], fs_ppg))[:, 0]
        a = causal_highpass(to_32hz(acc, fs_acc or fs_ppg))
        n = min(len(x), len(a))
        if n < WIN:
            raise ValueError('the recording is shorter than one window of 8 s')
        T = (n - WIN) // HOP + 1
        n, past = WIN + (T - 1) * HOP, int(self.net.ctx_s * FS)       # before the start of the recording: zeros
        x = torch.as_tensor(np.r_[np.zeros(past), x[:n]], dtype=torch.float32)[None]
        a = torch.as_tensor(np.r_[np.zeros((past, 3)), a[:n]], dtype=torch.float32)[None]
        p = posteriors(self.net, [(x, a)])[0].numpy()
        hr, raw = hr_and_raw_confidence(p)
        return Estimate(WIN_S + HOP_S * np.arange(T), hr, calibrate(raw, self.scale), p)
