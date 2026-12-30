"""
Heart rate of a made-up recording: a pulse that rises from 70 to 120 BPM, seen by a sensor at 64 Hz, while the arm starts to swing halfway through.

  python examples/estimate.py

Replace ppg and acc by your own signals.
"""
import numpy as np

from duobeat import DuoBeat

rng = np.random.default_rng(0)
seconds, fs_ppg, fs_acc = 180, 64, 32

t = np.arange(seconds * fs_ppg) / fs_ppg
true_hr = np.interp(t, [0, 60, 150, 180], [70, 70, 120, 120])
phase = 2 * np.pi * np.cumsum(true_hr / 60) / fs_ppg
swing = np.where(t > 90, np.sin(2 * np.pi * 0.9 * t), 0)               # 54 swings per minute
ppg = np.sin(phase) + 0.4 * np.sin(2 * phase + 1) + 1.0 * swing + 0.2 * rng.normal(size=len(t))

ta = np.arange(seconds * fs_acc) / fs_acc
acc = 0.01 * rng.normal(size=(len(ta), 3)) + [0, 0, 1]                 # in g, gravity on the z axis
acc[:, 0] += np.where(ta > 90, 0.3 * np.sin(2 * np.pi * 0.9 * ta + 0.5), 0)

out = DuoBeat()(ppg, acc, fs_ppg=fs_ppg, fs_acc=fs_acc)

print(' time   true   DuoBeat  confidence')
for i in range(3, len(out.time), 8):
    true = true_hr[(t > out.time[i] - 8) & (t <= out.time[i])].mean()
    shown = f'{out.hr[i]:7.1f}' if out.confidence[i] >= 0.8 else '   none'
    print(f'{out.time[i]:4.0f} s  {true:5.1f}  {shown}  {out.confidence[i]:8.2f}')
