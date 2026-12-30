"""
Raw datasets -> cache/: one small file per continuous recording (32 Hz signals and reference HR) and cache/index.json.

  python scripts/prepare_data.py --workers 8            (about 1 minute)

What happens to the signals. Every step uses past samples only, apart from the 0.3 s of the anti-alias filter:
  1. resampled to 32 Hz
  2. causal second-order high-pass at 0.4 Hz on the PPG and on each accelerometer axis (removes slow drift and gravity)
  3. accelerometer in g. PPG in the units of the device (the network normalises each window). The raw PPG of the Galaxy Watch is
     light intensity, which falls when blood arrives, so it is turned over to point the same way as the others.

Missing data are not filled and not masked, they are left out. A recording is cut at every gap longer than 0.5 s and each side becomes
its own file (galaxy_P15_part1, galaxy_P15_part2, ...). Only windows that lie completely inside one file exist.

Reference HR: value lab[i] describes the 8 s window that ENDS at lab_end[i] seconds.
  PPG-DaLiA, SPC : the labels of the datasets (8 s windows, 2 s apart)
  GalaxyPPG      : HR from the ECG of the Polar H10 chest strap, every second, from data/galaxyppg_reference (docs/DATA.md)

`subject` is the PERSON. Splits are made on it, so the two devices of a GalaxyPPG participant always stay together.
"""
import argparse
import json
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, resample_poly, sosfiltfilt

from duobeat.paths import CACHE, DATA, REFERENCE
from duobeat.signals import FS, causal_highpass

DALIA = DATA / 'PPG_DaLiA' / 'PPG_FieldStudy'
SPC = DATA / 'IEEEPPG'
GALAXY = DATA / 'GalaxyPPG' / 'Dataset'
WIN_S = 8.0
GAP_S = 0.5            # a longer hole in the signal cuts the recording
MIN_PART_S = 24.0      # shorter leftovers between two gaps are not used
G = 9.80665
DALIA_ACT = {0: 'transient', 1: 'sitting', 2: 'stairs', 3: 'table_soccer', 4: 'cycling', 5: 'driving',
             6: 'lunch', 7: 'walking', 8: 'working'}


def save(rec, ppg, acc, lab_end, lab, lab_ok, ev, act, **meta):
    """One continuous recording: ppg (N, C), acc (N, 3) in g, both 32 Hz and already filtered. Reference windows
    that are not completely inside it are dropped."""
    ppg2 = ppg if ppg.shape[1] == 2 else np.repeat(ppg, 2, axis=1)       # two PPG columns for every dataset
    lab_end = np.asarray(lab_end, float)
    k = (lab_end >= WIN_S - 1e-6) & (lab_end <= len(ppg) / FS + 1 / FS)
    if k.sum() < 2:                                                       # signal without any reference: nothing to use
        return None
    np.savez(CACHE / f'{rec}.npz', x=np.column_stack([ppg2, acc]).astype(np.float32),
             lab_end=lab_end[k], lab=np.asarray(lab, np.float32)[k], lab_ok=np.asarray(lab_ok, bool)[k],
             ev=np.asarray(ev, bool)[k], act=np.asarray(act).astype('U24')[k])
    return {'rec': rec, 'n': int(len(ppg)), 'minutes': round(len(ppg) / FS / 60, 1), 'n_labels': int(k.sum()),
            'n_eval': int(np.sum(np.asarray(ev, bool)[k])), 'parent': rec, **meta}


# ─────────────────────────────── PPG-DaLiA ───────────────────────────────
class SafeUnpickler(pickle.Unpickler):
    """Rebuilds numpy arrays and plain containers only (no code execution)."""
    ALLOWED = {('numpy.core.multiarray', '_reconstruct'), ('numpy._core.multiarray', '_reconstruct'),
               ('numpy.core.multiarray', 'scalar'), ('numpy._core.multiarray', 'scalar'),
               ('numpy', 'ndarray'), ('numpy', 'dtype'), ('copy_reg', '_reconstructor'),
               ('copyreg', '_reconstructor'), ('__builtin__', 'object'), ('builtins', 'object')}

    def find_class(self, module, name):
        if (module, name) in self.ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f'blocked global {module}.{name}')


def do_dalia(sid):
    with open(DALIA / sid / f'{sid}.pkl', 'rb') as f:
        d = SafeUnpickler(f, encoding='latin1').load()
    w = d['signal']['wrist']
    acc = np.asarray(w['ACC'], float)
    if np.median(np.linalg.norm(acc, axis=1)) > 20:                       # raw unit 1/64 g
        acc = acc / 64
    ppg = resample_poly(np.asarray(w['BVP'], float).reshape(-1, 1), 1, 2, axis=0)   # 64 -> 32 Hz
    n = min(len(ppg), len(acc))
    lab = np.asarray(d['label'], float).ravel()
    act4 = np.asarray(d['activity'], float).ravel()                       # 4 Hz activity code
    c = np.clip(((np.arange(len(lab)) * 2 + 4) * 4).astype(int), 0, len(act4) - 1)
    ones = np.ones(len(lab), bool)
    return [save(f'dalia_{sid}', causal_highpass(ppg[:n]), causal_highpass(acc[:n]),
                 np.arange(len(lab)) * 2 + WIN_S, lab, ones, ones, [DALIA_ACT[int(a)] for a in act4[c]],
                 dataset='dalia', subject=f'dalia_{sid}', device='E4', t0=0.0)]


# ─────────────────────────────── IEEE SPC 2015 (Monash TSER .ts) ───────────────────────────────
def do_ieee(split):
    X, y = [], []
    with open(SPC / f'IEEEPPG_{split.upper()}.ts') as f:
        for line in f:
            if line.strip().lower() == '@data':
                break
        for line in f:
            if line.strip():
                p = line.strip().split(':')
                X.append(np.stack([np.array(q.split(','), float) for q in p[:-1]]))
                y.append(float(p[-1]))
    X, y, hop = np.stack(X), np.array(y), 250
    groups = [[0]]                                                        # stitch overlapping windows back together
    for k in range(1, len(X)):
        if np.array_equal(X[k][:, :-hop], X[k - 1][:, hop:]):
            groups[-1].append(k)
        else:
            groups.append([k])
    out = []
    for r, g in enumerate(groups):
        sig = np.concatenate([X[g[0]]] + [X[k][:, -hop:] for k in g[1:]], axis=1).T   # (N, 5) at 125 Hz
        s = resample_poly(sig, 32, 125, axis=0)
        lab, ones = y[g], np.ones(len(g), bool)
        rec = f'ieee_{split}_{r + 1:02d}'
        # The .ts files do not say which test recordings share a person (10 recordings, 8 people), so all
        # test recordings form ONE group: none is ever used for training. See src/duobeat/splits.py.
        out.append(save(rec, causal_highpass(s[:, :2]), causal_highpass(s[:, 2:]),
                        np.arange(len(g)) * 2 + WIN_S, lab, ones, ones, ['protocol'] * len(g),
                        dataset=f'ieee_{split}', subject=rec if split == 'train' else 'ieee_test_group',
                        device='wristband', t0=0.0))
    return out


# ─────────────────────────────── GalaxyPPG (Galaxy Watch 5 and Empatica E4) ───────────────────────────────
def envelope(t, mag, fs, grid):
    h = np.abs(sosfiltfilt(butter(2, 0.5 / (fs / 2), 'high', output='sos'), mag))
    i = np.clip(np.searchsorted(grid, t, 'right') - 1, 0, len(grid) - 1)
    s, c = np.bincount(i, h, len(grid)), np.bincount(i, minlength=len(grid))
    return np.log1p(20 * np.where(c > 0, s / np.maximum(c, 1), np.nan))


def clock_lag(a, b, max_lag):
    """Steps to add to b's clock so that its motion envelope matches a's."""
    best = (-2.0, 0)
    for k in range(-max_lag, max_lag + 1):
        x, y = a[max(0, k):len(a) + min(0, k)], b[max(0, -k):len(b) - max(0, k)]
        m = ~(np.isnan(x) | np.isnan(y))
        if m.sum() > 200:
            best = max(best, (np.corrcoef(x[m], y[m])[0, 1], k))
    return best[1], best[0]


def do_galaxy(sid):
    d = GALAXY / sid
    ref = pd.read_csv(REFERENCE / f'{sid}.csv.gz')
    end = ref['t_unix'].to_numpy(float) + WIN_S / 2                       # reference windows are centred on t_unix
    lab = ref['ecg_hr'].to_numpy(float)
    lab_ok = ref['ecg_hr_valid'].astype(bool).to_numpy() & ~np.isnan(lab)
    ev = lab_ok & ref['in_protocol'].astype(bool).to_numpy()
    act = np.where(ref['treadmill_label'].astype(bool), 'treadmill_' + ref['session'].astype(str), ref['category'].astype(str))
    lab = np.nan_to_num(lab)
    out = []

    # Galaxy Watch, 25 Hz, PPG and ACC share timestamps; status != 0 means no PPG
    ppg = pd.read_csv(d / 'GalaxyWatch' / 'PPG.csv')
    acc = pd.read_csv(d / 'GalaxyWatch' / 'ACC.csv')
    m = ppg.merge(acc[['timestamp', 'x', 'y', 'z']], on='timestamp').drop_duplicates('timestamp').sort_values('timestamp')
    m = m[m.status == 0]
    t, s = m.timestamp.to_numpy(float) / 1e3, m[['ppg', 'x', 'y', 'z']].to_numpy(float)
    s[:, 0] *= -1                                                         # light intensity -> pulse upwards
    s[:, 1:] /= G
    parts = [i for i in np.split(np.arange(len(t)), np.where(np.diff(t) > GAP_S)[0] + 1)
             if t[i[-1]] - t[i[0]] >= MIN_PART_S]
    for k, idx in enumerate(parts):
        g25 = np.arange(t[idx[0]], t[idx[-1]], 1 / 25)                    # exact 25 Hz grid, then 25 -> 32 Hz
        seg = np.column_stack([np.interp(g25, t[idx], s[idx, c]) for c in range(4)])
        base = seg[0].copy()
        seg = causal_highpass(resample_poly(seg - base, 32, 25, axis=0) + base)
        out.append(save(f'galaxy_{sid}' + (f'_part{k + 1}' if len(parts) > 1 else ''), seg[:, :1], seg[:, 1:],
                        end - t[idx[0]], lab, lab_ok, ev, act, dataset='galaxy', subject=f'galaxy_{sid}',
                        parent=f'galaxy_{sid}', device='GalaxyWatch5', t0=float(t[idx[0]])))

    # Empatica E4 on the other wrist: same person, same session, own clock
    b, a = pd.read_csv(d / 'E4' / 'BVP.csv'), pd.read_csv(d / 'E4' / 'ACC.csv')
    tb, ta = b.timestamp.to_numpy(float) / 1e6, a.timestamp.to_numpy(float) / 1e6
    ag = a[['x', 'y', 'z']].to_numpy(float) / 64
    res = 0.2
    grid = np.arange(max(t[0], ta[0]), min(t[-1], ta[-1]), res)
    k, r = clock_lag(envelope(t, np.linalg.norm(s[:, 1:], axis=1), 25, grid),
                     envelope(ta, np.linalg.norm(ag, axis=1), 32, grid), int(20 / res))
    lag = k * res
    if r < 0.8:
        raise RuntimeError(f'{sid}: E4 clock could not be aligned (r = {r:.2f})')
    p32 = resample_poly(b['value'].to_numpy(float).reshape(-1, 1), 1, 2, axis=0)
    i0 = int(round((ta[0] - tb[0]) * FS))                                 # both start together; guard anyway
    p32, ag = (p32[i0:], ag) if i0 >= 0 else (p32, ag[-i0:])
    n = min(len(p32), len(ag))
    t0 = max(ta[0], tb[0]) + lag                                          # E4 start on the watch clock
    out.append(save(f'galaxyE4_{sid}', causal_highpass(p32[:n]), causal_highpass(ag[:n]),
                    end - t0, lab, lab_ok, ev, act, dataset='galaxy_e4', subject=f'galaxy_{sid}', device='E4',
                    t0=float(t0), clock_lag_s=round(lag, 1), clock_r=round(float(r), 3)))
    return out


def run(job):
    kind, arg = job
    return {'dalia': do_dalia, 'ieee': do_ieee, 'galaxy': do_galaxy}[kind](arg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    jobs = [('dalia', f'S{i}') for i in range(1, 16)] + [('ieee', 'train'), ('ieee', 'test')]
    jobs += [('galaxy', f'P{i:02d}') for i in range(2, 25)]               # P01 has no watch data
    with ProcessPoolExecutor(a.workers) as ex:
        index = [m for out in ex.map(run, jobs) for m in out if m is not None]
    (CACHE / 'index.json').write_text(json.dumps(index, indent=1))
    df = pd.DataFrame(index)
    print(df.groupby('dataset').agg(files=('rec', 'size'), recordings=('parent', 'nunique'), people=('subject', 'nunique'),
                                    hours=('minutes', lambda v: round(v.sum() / 60, 1)),
                                    labels=('n_labels', 'sum'), eval_windows=('n_eval', 'sum')).to_string())


if __name__ == '__main__':
    main()
