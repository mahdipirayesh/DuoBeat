"""
The heart rate that the devices compute themselves, on the test windows of the paper.

  python scripts/compare_devices.py --workers 8

Empatica E4   HR.csv of the recording (one value per second from Empatica's own algorithm), in PPG-DaLiA and GalaxyPPG
Galaxy Watch  the HR the watch shows its wearer, in GalaxyPPG

A device averages over several seconds, so its value belongs to a slightly earlier moment. To be fair, the whole series of a device is shifted by the
one delay, the same for all people of the dataset, that gives the device its lowest error. The delay is chosen in favour of the device.

Writes results/windows/devices.csv.gz (HR of the device for every test window) and results/tables/devices.csv
"""
import argparse
import json
import zipfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.signal import fftconvolve, resample_poly

from duobeat.paths import CACHE, REFERENCE, RESULTS
from duobeat.signals import FS, causal_highpass
from prepare_data import DALIA, GALAXY

DELAYS = np.r_[-10:31, 32:121:2]                   # seconds
DEVICE = {'dalia': 'Empatica E4', 'galaxy_e4': 'Empatica E4', 'galaxy': 'Galaxy Watch 5'}


def read_e4(raw):
    """Empatica format: start time, sampling rate, values."""
    v = np.array(raw.decode().split(), float)
    return v[0], v[1], v[2:]


def dalia(sid):
    """HR.csv lies in the E4 archive with its own clock. The signals of the dataset were cut out of the same recording, in some cases also stretched by
    up to 1.2 s to match the chest device. So nine pieces of one minute of PPG are looked up in the archive and a straight line maps one clock to the other."""
    with zipfile.ZipFile(DALIA / sid / f'{sid}_E4.zip') as z:
        get = lambda n: z.read(next(x for x in z.namelist() if x.split('/')[-1] == n))
        t_bvp, fs, bvp = read_e4(get('BVP.csv'))
        t_hr, fs_hr, hr = read_e4(get('HR.csv'))
    assert fs == 64
    raw = causal_highpass(resample_poly(bvp.reshape(-1, 1), 1, 2, axis=0))[:, 0]
    x = np.load(CACHE / f'dalia_{sid}.npz')['x'][:, 0].astype(float)
    n = 60 * FS
    at, there = np.linspace(n, len(x) - 2 * n, 9).astype(int), []
    s1, s2 = np.r_[0, np.cumsum(raw)], np.r_[0, np.cumsum(raw ** 2)]
    norm = np.sqrt(np.maximum(s2[n:] - s2[:-n] - (s1[n:] - s1[:-n]) ** 2 / n, 1e-9))
    for i in at:
        k = x[i:i + n] - x[i:i + n].mean()
        r = fftconvolve(raw, k[::-1], 'valid') / norm / np.sqrt((k ** 2).sum())
        assert r.max() > 0.95, (sid, i, r.max())
        there.append(r.argmax())
    there = np.array(there)
    line = np.polyfit(there / FS, at / FS, 1)
    assert np.abs(np.polyval(line, there / FS) - at / FS).max() < 0.1, sid
    return f'dalia_{sid}', np.polyval(line, t_hr - t_bvp + np.arange(len(hr)) / fs_hr), hr


def galaxy_e4(sid):
    h = pd.read_csv(GALAXY / sid / 'E4' / 'HR.csv')
    m = next(x for x in json.loads((CACHE / 'index.json').read_text()) if x['rec'] == f'galaxyE4_{sid}')
    return m['parent'], h.timestamp.to_numpy(float) / 1e6 + m['clock_lag_s'], h['value'].to_numpy(float)      # on the clock of the watch


def galaxy(sid):
    w = pd.read_csv(REFERENCE / f'{sid}.csv.gz', usecols=['t_unix', 'watch_hr'])
    return f'galaxy_{sid}', w.t_unix.to_numpy(float), w.watch_hr.to_numpy(float)


def run(job):
    return {'dalia': dalia, 'galaxy_e4': galaxy_e4, 'galaxy': galaxy}[job[0]](job[1])


def at_times(t, v, q):
    """Value of the series nearest to the times q, NaN if there is none within half a second or if the device gave none."""
    o = np.argsort(t)
    t, v = t[o], v[o]
    i = np.clip(np.searchsorted(t, q), 1, len(t) - 1)
    i -= (q - t[i - 1]) < (t[i] - q)
    x = v[i].copy()
    x[np.abs(t[i] - q) > 0.51] = np.nan
    return np.where(x > 0, x, np.nan)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    w = pd.read_csv(RESULTS / 'windows' / 'folds.csv.gz')
    w = w[w.dataset.isin(DEVICE)].reset_index(drop=True)
    jobs = [(d, r.split('_')[1]) for d in DEVICE for r in sorted(w[w.dataset == d].recording.unique())]
    with ProcessPoolExecutor(a.workers) as ex:
        series = {r: (t, v) for r, t, v in ex.map(run, jobs)}
    w['device_hr'], table = np.nan, []
    ks = [c[3:] for c in w if c.startswith('hr_')]
    for d in DEVICE:
        groups = {r: g for r, g in w[w.dataset == d].groupby('recording') if np.isfinite(series[r][1]).any()}

        def shifted(s):
            return {r: at_times(*series[r], g.t_unix.to_numpy() + s) for r, g in groups.items()}

        def error(s):
            return np.mean([np.nanmean(np.abs(v - groups[r].reference)) for r, v in shifted(s).items() if np.isfinite(v).any()])
        delay = min(DELAYS, key=error)
        rows = []
        for r, v in shifted(delay).items():
            g = groups[r]
            w.loc[g.index, 'device_hr'] = v
            e, q = np.abs(v - g.reference.to_numpy()), []
            for k in ks:
                both = np.isfinite(v) & (g[f'confidence_{k}'].to_numpy() >= 0.8)
                q.append((both.sum(), e[both].mean(), np.abs(g[f'hr_{k}'] - g.reference).to_numpy()[both].mean()) if both.any() else (0, np.nan, np.nan))
            if np.isfinite(v).any():
                rows.append(np.nanmean(q, 0))
        n, dev, ours = np.array(rows).T
        x = n >= 10                                # a person needs at least ten common windows
        table.append({'device': DEVICE[d], 'dataset': d, 'people': int(x.sum()), 'delay_s': int(delay), 'device_mae': dev[x].mean(), 'device_mae_sd': dev[x].std(ddof=1),
                      'duobeat_mae': ours[x].mean(), 'duobeat_mae_sd': ours[x].std(ddof=1), 'better_for': int((ours[x] < dev[x]).sum())})
    w['device_hr'] = w.device_hr.round(2)
    w[['file', 'window_end_s', 'device_hr']].to_csv(RESULTS / 'windows' / 'devices.csv.gz', index=False, compression={'method': 'gzip', 'mtime': 0})
    (RESULTS / 'tables').mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(table)
    table.to_csv(RESULTS / 'tables' / 'devices.csv', index=False, float_format='%.5f')
    print(table.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
