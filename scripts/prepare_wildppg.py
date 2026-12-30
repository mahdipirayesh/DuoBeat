"""
WildPPG (Meier, Demirel, Holz, NeurIPS 2024; CC BY-NC-SA 4.0) -> cache/wildppg_*.npz, in the format of prepare_data.py.

  bash scripts/download_data.sh wildppg                 (20 GB)
  python scripts/prepare_wildppg.py --workers 8         (needs about 5 GB of memory per worker)

Extra training people only: 16 people from another country and another lab, about 13 h each, wrist PPG (530 nm) and wrist accelerometer.
They are never validated or tested on.

Reference HR: R peaks of the chest ECG (own detector below), 60 / mean RR of each 8 s window, 2 s apart. A window counts only if its
beats are regular and span it.
"""
import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.io as sio
from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter1d
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt

from duobeat.paths import CACHE, DATA
from duobeat.signals import FS, causal_highpass
from prepare_data import MIN_PART_S, save

RAW = DATA / 'WildPPG'
F0 = 128


def r_peaks(ecg, fs=F0):
    """Times (s) of the R peaks."""
    b = sosfiltfilt(butter(2, [6, 22], 'band', fs=fs, output='sos'), ecg.astype(float))
    e = np.sqrt(uniform_filter1d(b ** 2, int(0.10 * fs)))
    top = maximum_filter1d(e, int(2.0 * fs))[::fs]                        # height of the QRS complexes around each second
    top = np.interp(np.arange(len(e)) / fs, np.arange(len(top)), median_filter(top, 15))
    pk, _ = find_peaks(e, height=0.45 * top, distance=int(0.30 * fs), prominence=0.25 * top)
    w = int(0.08 * fs)
    pk = pk[(pk > w + 1) & (pk < len(b) - w - 2)]
    sign = 1 if np.median([b[p - w:p + w].max() + b[p - w:p + w].min() for p in pk[:5000]]) > 0 else -1
    q = np.array([p - w + np.argmax(sign * b[p - w:p + w + 1]) for p in pk])
    y0, y1, y2 = sign * b[q - 1], sign * b[q], sign * b[q + 1]
    d = y0 - 2 * y1 + y2
    return np.unique(q + np.where(d < 0, 0.5 * (y0 - y2) / np.where(d < 0, d, 1), 0).clip(-0.5, 0.5)) / fs


def window_hr(beats, ends, win=8.0):
    """HR of the window that ends at each `ends` (s), and whether it can be trusted."""
    rr = np.diff(beats)
    med = median_filter(rr, 7)
    good = (rr > 0.29) & (rr < 1.8) & (np.abs(rr - med) < 0.22 * med)
    c_rr, c_bad = np.r_[0, np.cumsum(rr)], np.r_[0, np.cumsum(~good)]
    a, b = np.searchsorted(beats, ends - win), np.searchsorted(beats, ends, 'right') - 1      # first and last beat inside
    n = np.maximum(b - a, 0)
    i, j = np.clip(a, 0, len(c_rr) - 1), np.clip(b, 0, len(c_rr) - 1)
    span = c_rr[j] - c_rr[i]
    ok = (n >= 3) & (c_bad[j] - c_bad[i] == 0) & (span > win - 3.2)
    return np.where(ok, 60 * n / np.maximum(span, 1e-6), 0.0), ok


def excluded(note):
    """Sample ranges the authors mark as unusable for the wrist device or for all devices (Matlab indexing)."""
    out = []
    for s in re.split(r'(?<=[.;])\s+', note):
        m = re.search(r'[Ii]ndex (\d+) to (\d+)', s)
        if m and ('wrist' in s or 'all devices' in s or 'sternum' in s):
            out.append((int(m[1]) - 1, int(m[2])))
    return out


def one(path):
    d = sio.loadmat(path, variable_names=['id', 'notes', 'wrist', 'sternum'])
    pid = str(d['id'][0])
    note = ' '.join(map(str, d['notes'].ravel()))
    w, s = d['wrist'][0, 0], d['sternum'][0, 0]
    v = lambda s_, k: s_[k][0, 0]['v'].ravel().astype(float)
    assert all(int(q[k][0, 0]['fs'].ravel()[0]) == F0 for q, k in ((w, 'ppg_g'), (w, 'acc_x'), (s, 'ecg')))
    ppg, acc, ecg = v(w, 'ppg_g'), np.stack([v(w, f'acc_{a}') for a in 'xyz'], 1), v(s, 'ecg')
    n = min(len(ppg), len(acc), len(ecg))
    ppg, acc, ecg = ppg[:n], acc[:n], ecg[:n]
    beats = r_peaks(ecg)
    bad = ~np.isfinite(ppg) | ~np.isfinite(acc).all(1)
    for a, b in excluded(note):
        bad[a:b] = True
    # a stretch in which the PPG does not change at all for > 0.5 s is a missing chunk as well
    same = np.r_[False, np.diff(ppg) == 0]
    edge = np.flatnonzero(np.diff(np.r_[0, same.astype(int), 0]))
    for a, b in zip(edge[::2], edge[1::2]):
        if b - a > 0.5 * F0:
            bad[a - 1:b] = True
    edge = np.flatnonzero(np.diff(np.r_[1, bad.astype(int), 1]))
    parts = [(a, b) for a, b in zip(edge[::2], edge[1::2]) if (b - a) / F0 >= MIN_PART_S]
    out = []
    for k, (a, b) in enumerate(parts):
        x = np.column_stack([ppg[a:b], acc[a:b]])
        x = causal_highpass(resample_poly(x - x[0], 1, F0 // FS, axis=0) + x[0])
        ends = np.arange(8.0, len(x) / FS, 2.0)
        lab, ok = window_hr(beats, a / F0 + ends)
        out.append(save(f'wildppg_{pid}_part{k + 1}', x[:, :1] * 1000, x[:, 1:], ends, lab, ok, np.zeros(len(ends), bool),
                        ['wild'] * len(ends), dataset='wildppg', subject=f'wildppg_{pid}', parent=f'wildppg_{pid}',
                        device='wrist', t0=a / F0))
    return pid, [m for m in out if m], bad.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    index = []
    with ProcessPoolExecutor(a.workers) as ex:
        for pid, metas, bad in ex.map(one, sorted(RAW.glob('WildPPG_Part_*.mat'))):
            index += metas
            ok = np.concatenate([np.load(CACHE / f"{m['rec']}.npz")['lab_ok'] for m in metas])
            print(f"{pid}: {sum(m['minutes'] for m in metas) / 60:.1f} h in {len(metas)} files, {100 * bad:.2f}% of the signal left out, "
                  f'{100 * ok.mean():.1f}% of the windows with a reference', flush=True)
    (CACHE / 'index_wildppg.json').write_text(json.dumps(index, indent=1))
    print(len(index), 'files,', len({m['subject'] for m in index}), 'people,', sum(m['n_labels'] for m in index), 'windows')


if __name__ == '__main__':
    main()
