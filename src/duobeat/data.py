"""
All recordings on the GPU, random training sequences with augmentation, and exact evaluation windows.

A training example is a SEQUENCE of T windows (8 s each, 2 s apart) from one recording, preceded by
`ctx_s` seconds of extra past so that longer analysis windows never need the future.

Every file in cache/ is continuous (scripts/prepare_data.py cuts out missing pieces), so there is no mask for the signal. Only the time before the start of a file is padded with zeros.
"""
import math

import numpy as np
import torch

from .paths import CACHE
from .signals import FS, HOP, HOP_S, WIN, WIN_S
from .splits import extra_index, load_index

LAB_DT = 0.5                                       # labels are stored on a 0.5 s grid of window END times


class Store:
    def __init__(self, device, recs=None):
        want = set(recs) if recs is not None else None
        self.meta = [m for m in load_index() + (extra_index() if want else []) if want is None or m['rec'] in want]
        self.id = {m['rec']: i for i, m in enumerate(self.meta)}
        xs, labs, lmask, self.ev = [], [], [], []
        off, loff, self.off, self.n, self.loff, self.ln = 0, 0, [], [], [], []
        for m in self.meta:
            z = np.load(CACHE / f"{m['rec']}.npz")
            xs.append(z['x'])
            e, y, ok = z['lab_end'], z['lab'].astype(float), z['lab_ok']
            grid = np.arange(0, len(z['x']) / FS + LAB_DT, LAB_DT)
            j = np.clip(np.searchsorted(e, grid, 'right') - 1, 0, len(e) - 2)
            w = np.clip((grid - e[j]) / (e[j + 1] - e[j]), 0, 1)
            good = ok[j] & ok[j + 1] & (grid >= e[0]) & (grid <= e[-1]) & (e[j + 1] - e[j] < 2.5)
            labs.append(((1 - w) * y[j] + w * y[j + 1]).astype(np.float32)); lmask.append(good)
            self.off.append(off); self.n.append(len(z['x'])); off += len(z['x'])
            self.loff.append(loff); self.ln.append(len(grid)); loff += len(grid)
            self.ev.append({k: z[k] for k in ('lab_end', 'lab', 'lab_ok', 'ev', 'act')})
        t = lambda a, dt: torch.as_tensor(np.concatenate(a), dtype=dt, device=device)
        self.x = t(xs, torch.float32)
        self.lab, self.lmask = t(labs, torch.float32), t(lmask, torch.bool)
        L = lambda a: torch.as_tensor(a, dtype=torch.long, device=device)
        self.off, self.n, self.loff, self.ln = L(self.off), L(self.n), L(self.loff), L(self.ln)
        self.device = device

    # ── raw access ──────────────────────────────────────────────────────────────────────────────
    def gather(self, r, pos):
        """Cubic (Catmull-Rom) interpolation at fractional sample positions `pos` (B, L) of recordings r (B,).
        Before the start of the recording: zeros."""
        i = pos.floor()
        f = (pos - i).unsqueeze(-1)
        i = i.long()
        n, off = self.n[r][:, None], self.off[r][:, None]
        g = lambda k: self.x[off + (i + k).clamp(min=torch.zeros_like(n), max=n - 1)]
        a, b, c, d = g(-1), g(0), g(1), g(2)
        x = b + 0.5 * f * (c - a + f * (2 * a - 5 * b + 4 * c - d + f * (3 * (b - c) + d - a)))
        return x * (i >= 0).unsqueeze(-1)

    def label_at(self, r, end_s):
        """Reference HR of the 8 s window ending at end_s (B, T), and whether it is valid."""
        p = end_s / LAB_DT
        i = p.floor().long()
        f = p - i
        hi = self.ln[r][:, None] - 2
        valid = (i >= 0) & (i <= hi)
        i = self.loff[r][:, None] + i.clamp(min=torch.zeros_like(hi), max=hi)
        return (1 - f) * self.lab[i] + f * self.lab[i + 1], valid & self.lmask[i] & self.lmask[i + 1]

    # ── training sequences ──────────────────────────────────────────────────────────────────────
    def weights(self, recs, dataset_weight, min_s):
        """Sampling probability per file: the dataset's weight, shared in proportion to duration within a person's
        recording and equally between recordings. Files shorter than min_s seconds cannot hold a sequence."""
        w = torch.zeros(len(self.meta), device=self.device)
        ms = [self.meta[self.id[r]] for r in recs]
        ms = [m for m in ms if m['n'] >= min_s * FS]
        for m in ms:
            same = [q for q in ms if q['parent'] == m['parent']]
            n_par = len({q['parent'] for q in ms if q['dataset'] == m['dataset']})
            w[self.id[m['rec']]] = dataset_weight[m['dataset']] / n_par * m['n'] / sum(q['n'] for q in same)
        return w

    def batch(self, w, B, T, ctx_s, aug, gen):
        """Returns ppg (B, L), acc (B, L, 3), hr (B, T), has_ref (B, T); L = ctx + 8 s + (T-1) * 2 s.
        has_ref is False only where the ECG gives no usable reference (nothing to learn from there)."""
        dev = self.device
        U = lambda *s: torch.rand(*s, device=dev, generator=gen)
        r = torch.multinomial(w, B, replacement=True, generator=gen)
        L = int(ctx_s * FS) + WIN + (T - 1) * HOP
        s = torch.where(U(B) < aug['p_stretch'], torch.exp((2 * U(B) - 1) * math.log(aug['stretch'])), torch.ones(B, device=dev))
        n = self.n[r].float()
        start = -ctx_s * FS + U(B) * (n + ctx_s * FS - L * s).clamp(min=0)      # may begin before the recording: zeros
        pos = start[:, None] + s[:, None] * torch.arange(L, device=dev)
        x = self.gather(r, pos)
        ends = (start[:, None] + s[:, None] * (int(ctx_s * FS) + WIN + torch.arange(T, device=dev) * HOP)) / FS
        hr, mask = self.label_at(r, ends)
        hr = hr * s[:, None]                                                    # faster playback = higher HR
        mask = mask & (hr > 32) & (hr < 215)
        ppg, acc = x[..., :2], x[..., 2:]

        # PPG: random mix of the two optical channels (identical except on IEEE SPC), random polarity
        sd = ppg.std(1, keepdim=True) + 1e-6
        m = torch.where(U(B, 1) < 0.5, torch.full((B, 1), 0.5, device=dev), U(B, 1))
        ppg = (ppg / sd * torch.stack([m, 1 - m], -1)).sum(-1)
        ppg = ppg * torch.where(U(B, 1) < aug['p_flip'], -1.0, 1.0)
        # movement: random 3-D rotation (the watch can sit on either wrist, in any orientation) and small gain error
        if aug['rotate']:
            q = torch.randn(B, 4, device=dev, generator=gen)
            a, b, c, d = (q / q.norm(dim=1, keepdim=True)).unbind(1)
            R = torch.stack([1 - 2 * (c * c + d * d), 2 * (b * c - a * d), 2 * (b * d + a * c),
                             2 * (b * c + a * d), 1 - 2 * (b * b + d * d), 2 * (c * d - a * b),
                             2 * (b * d - a * c), 2 * (c * d + a * b), 1 - 2 * (b * b + c * c)], 1).view(B, 3, 3)
            acc = torch.einsum('bij,blj->bli', R, acc)
        acc = acc * torch.exp(0.2 * (2 * U(B, 1, 1) - 1))
        # simulated movement artifact: a random mix of this sequence's own accelerometer axes, delayed, leaks into the PPG
        on = (U(B, 1) < aug['p_artifact']).float()
        v = torch.randn(B, 1, 3, device=dev, generator=gen)
        art = (acc * v / v.norm(dim=-1, keepdim=True)).sum(-1)
        lag = (U(B, 1) * 0.6 * FS).long()
        art = art.gather(1, (torch.arange(L, device=dev)[None] - lag).clamp(min=0))
        art = art / (art.std(1, keepdim=True) + 0.02)
        ppg = ppg + on * U(B, 1) * aug['artifact'] * art
        # sensor noise (not used in the final recipe: aug['noise'] = 0)
        ppg = ppg + aug['noise'] * U(B, 1) * torch.randn(B, L, device=dev, generator=gen)
        return ppg, acc, hr, mask

    # ── evaluation: every labelled window of a recording, in order ──────────────────────────────────
    def eval_sequences(self, rec, ctx_s):
        """[(ppg, acc, label_rows)] with one row of labels per 2 s step. GalaxyPPG has labels every second and
        gives two interleaved 2 s sequences."""
        r = self.id[rec]
        e = self.ev[r]['lab_end']
        k = max(1, int(round(HOP_S / np.median(np.diff(e)))))
        out = []
        for j in range(k):
            rows = np.arange(j, len(e), k)
            T = len(rows)
            assert np.allclose(np.diff(e[rows]), HOP_S, atol=1e-3), rec
            L = int(ctx_s * FS) + WIN + (T - 1) * HOP
            start = round(e[rows[0]] * FS) - WIN - int(ctx_s * FS)
            pos = (start + torch.arange(L, device=self.device, dtype=torch.float64))[None]
            x = self.gather(torch.tensor([r], device=self.device), pos).float()
            out.append((x[..., :2].mean(-1), x[..., 2:], rows))
        return out
