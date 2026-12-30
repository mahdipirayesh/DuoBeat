"""From a trained network to one HR and one confidence per test window, and from those to errors per recording."""
import numpy as np
import pandas as pd
import torch

from .inference import TOLERANCE, calibrate, fit_scale, hr_and_raw_confidence, posteriors
from .splits import family

NAMES = {'dalia': 'PPG-DaLiA', 'galaxy': 'GalaxyPPG, Galaxy Watch', 'galaxy_e4': 'GalaxyPPG, E4', 'ieee_train': 'SPC training set', 'ieee_test': 'SPC test'}
MAIN = ['dalia', 'galaxy', 'galaxy_e4', 'ieee_test']


def predict(model, store, recs):
    """{recording file: P(HR), one row per label}. Every recording runs causally from its start to its end."""
    seqs = [(r, rows, ppg, acc) for r in recs for ppg, acc, rows in store.eval_sequences(r, model.ctx_s)]
    out = {}
    for (r, rows, _, _), p in zip(seqs, posteriors(model, [(ppg, acc) for _, _, ppg, acc in seqs])):
        out.setdefault(r, np.zeros((len(store.ev[store.id[r]]['lab_end']), p.shape[1]), np.float32))[rows] = p.numpy()
    return out


def confidence_scale(store, preds, families=('dalia', 'galaxy', 'ieee')):
    """The two numbers of the calibration, from P(HR) of the validation people."""
    groups = []
    for r, p in preds.items():
        e, f = store.ev[store.id[r]], family(store.meta[store.id[r]]['subject'])
        use = e['ev'].copy()
        if f == 'galaxy':                          # labels every second: neighbouring windows share 7 of 8 s, so take every fourth
            use[np.arange(len(use)) % 4 > 0] = False
        if f in families and use.any():
            h, c = hr_and_raw_confidence(p[use])
            groups.append((f, c, np.abs(h - e['lab'][use]) <= TOLERANCE))
    return fit_scale(groups)


def windows(store, preds, scale):
    """One row per test window: who, when, activity, reference, HR and confidence."""
    rows = []
    for r, p in preds.items():
        i = store.id[r]
        e, m = store.ev[i], store.meta[i]
        use = e['ev']
        if use.any():
            h, c = hr_and_raw_confidence(p[use])
            rows.append(pd.DataFrame({'dataset': m['dataset'], 'person': m['subject'], 'recording': m['parent'], 'file': r,
                                      'window_end_s': e['lab_end'][use].round(3), 't_unix': np.round(m['t0'] + e['lab_end'][use] - 4, 3),
                                      'activity': e['act'][use], 'reference': e['lab'][use], 'hr': h, 'confidence': calibrate(c, scale)}))
    return pd.concat(rows, ignore_index=True)


def per_recording(df, threshold=0.8):
    """df: windows with one pair of columns hr_K, confidence_K per training repeat K. The errors describe ONE network: they are
    computed for each repeat and averaged, the estimates themselves are never averaged."""
    out, ks = [], [c[3:] for c in df if c.startswith('hr_')]
    for (d, person, r), g in df.groupby(['dataset', 'person', 'recording'], sort=False):
        ref, q = g.reference.to_numpy(), []
        for k in ks:
            a, c = np.abs(g[f'hr_{k}'].to_numpy() - ref), g[f'confidence_{k}'].to_numpy()
            if np.isnan(a).all():
                continue
            s = c >= threshold
            q.append({'mae_every_window': a.mean(), 'reported': s.mean(), **({'mae_reported': a[s].mean(), 'within_5': (a[s] <= 5).mean(),
                      'above_10': (a[s] > 10).mean()} if s.any() else {})})
        if q:
            out.append({'dataset': d, 'person': person, 'recording': r, 'windows': len(g), **pd.DataFrame(q).mean().to_dict()})
    return pd.DataFrame(out)


def summary(df, threshold=0.8):
    """Mean and standard deviation over recordings, for each dataset."""
    p = per_recording(df, threshold)
    rows = []
    for d in [d for d in NAMES if (p.dataset == d).any()]:
        g = p[p.dataset == d]
        rows.append({'dataset': d, 'recordings': len(g), 'mae_reported': g.mae_reported.mean(), 'mae_reported_sd': g.mae_reported.std(),
                     'mae_reported_median': g.mae_reported.median(), 'reported': g.reported.mean(), 'within_5': g.within_5.mean(),
                     'above_10': g.above_10.mean(), 'mae_every_window': g.mae_every_window.mean(), 'mae_every_window_sd': g.mae_every_window.std()})
    return pd.DataFrame(rows)


def error_against_share(df, thresholds=np.r_[np.arange(0, 0.95, 0.01), np.arange(0.95, 1, 0.001)]):
    """Share of the windows with a value and their MAE for every threshold on the confidence: mean over repeats, then over recordings.
    {dataset: (share, mae)}, only for thresholds at which every recording still has reported windows."""
    out = {}
    for (d, _), g in df.groupby(['dataset', 'recording'], sort=False):
        q = []
        for k in [c[3:] for c in df if c.startswith('hr_')]:
            a, c = np.abs(g[f'hr_{k}'] - g.reference).to_numpy(), g[f'confidence_{k}'].to_numpy()
            if not np.isnan(a).all():
                o = np.argsort(-c, kind='stable')
                n = np.searchsorted(-c[o], -thresholds, 'right')               # windows with at least this confidence
                q.append((n / len(g), np.where(n > 0, np.r_[np.nan, np.cumsum(a[o])][n] / np.maximum(n, 1), np.nan)))
        out.setdefault(d, []).append(np.mean(q, 0))
    out = {d: np.mean(v, 0) for d, v in out.items()}                           # NaN as soon as one recording is silent
    return {d: (share[np.isfinite(mae)], mae[np.isfinite(mae)]) for d, (share, mae) in out.items()}


def calibration(df, bins=10):
    """Confidence against how often the HR really was within 5 BPM. One row per dataset, repeat and tenth of the confidence."""
    rows = []
    for d, g in df.groupby('dataset', sort=False):
        for k in [c[3:] for c in df if c.startswith('hr_')]:
            x = g.dropna(subset=[f'hr_{k}'])
            c, good = x[f'confidence_{k}'].to_numpy(), (np.abs(x[f'hr_{k}'] - x.reference) <= TOLERANCE).to_numpy()
            b = np.clip((c * bins).astype(int), 0, bins - 1)
            rows += [{'dataset': d, 'repeat': k, 'bin': j, 'confidence': c[b == j].mean(), 'right': good[b == j].mean(), 'share': (b == j).mean()}
                     for j in range(bins) if (b == j).any()]
    return pd.DataFrame(rows)


def round_weights(model, bits=8):
    """Rounds every weight matrix to whole numbers of `bits` bits, one scale per output channel. Vectors stay as they are."""
    top = 2 ** (bits - 1) - 1
    with torch.no_grad():
        for p in model.parameters():
            if p.ndim > 1:
                s = p.abs().flatten(1).amax(1).clamp_min(1e-12).view(-1, *[1] * (p.ndim - 1)) / top
                p.copy_((p / s).round() * s)
    return model
