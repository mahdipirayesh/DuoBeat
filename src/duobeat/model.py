"""
The network.

  PPG window      ─► PPG encoder      ─► summary (256) ─┐
                                                        ├─► context of the last minute ─┬─► own vote ───────────────┐
  movement window ─► movement encoder ─► summary (256) ─┘                               ▼ how to read the evidence  ├─► tracker ─► P(HR)
  spectra of both at every candidate HR, 30 to 220 BPM ───────────────────────► scoring of the candidates ──────────┘

Encoder    two convolutions and two BiLSTM layers, one encoder per sensor with its own weights (CompactEncoder).
Context    causal temporal convolutions over the summaries of the last 31 windows.
Evidence   amplitude of PPG and movement at every candidate HR and its harmonics (HRSpectrum), and the coherence between them.
Scoring    small convolutions along the HR axis and over past windows. The context scales and shifts their channels (FiLM).
Tracker    a learned Bayes filter that carries the belief from one window to the next.

The output for a window depends on samples up to the end of that window only.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .signals import FS, HOP, WIN

HR = torch.arange(30, 221).float()                 # candidate heart rates (BPM)
K = len(HR)

DEFAULT = dict(
    wave=True, spec=True, ppg=True, imu=True,      # encoders, evidence, PPG, movement (False: left out)
    temporal='tcn', filter=True, coh=True,         # context, tracker, coherence between PPG and movement
    motion_filter=True,                            # the tracker's transition depends on the context
    encoder='compact',                             # 'compact': 2 convolutions + BiLSTM layers; 'deep': 7 convolutions + 1 BiLSTM layer
    emb=256, lstm=32, lstm_layers=2,               # length of a summary; BiLSTM units per direction; BiLSTM layers (compact only)
    strides=(2, 2, 2, 2),                          # of the convolutions (compact uses the first two)
    spec_win=(8, 16), harmonics=(1, 2, 3, 0.5), spec_ch=48, dec_ch=48, dec_layers=4,
    drop=0.1, emb_drop=0.2)


# ───────────────────────────── encoders ─────────────────────────────
class ResidualBlock(nn.Module):
    def __init__(self, cin, cout, k, stride, drop):
        super().__init__()
        self.conv1, self.bn1 = nn.Conv1d(cin, cout, k, stride, k // 2, bias=False), nn.BatchNorm1d(cout)
        self.conv2, self.bn2 = nn.Conv1d(cout, cout, k, 1, k // 2, bias=False), nn.BatchNorm1d(cout)
        self.skip = nn.Sequential(nn.Conv1d(cin, cout, 1, stride, bias=False), nn.BatchNorm1d(cout))
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        y = self.drop(F.relu(self.bn1(self.conv1(x))))
        return F.relu(self.bn2(self.conv2(y)) + self.skip(x))


class DeepEncoder(nn.Module):
    """The larger encoder the compact one was compared with: seven convolutions with residual connections and one BiLSTM layer.
    (N, channels, samples) -> (N, emb)"""

    def __init__(self, cin, c):
        super().__init__()
        s = c['strides']
        self.stem = nn.Sequential(nn.Conv1d(cin, 64, 15, s[0], 7), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(c['drop']))
        self.blocks = nn.Sequential(ResidualBlock(64, 128, 7, s[1], c['drop']), ResidualBlock(128, 256, 5, s[2], c['drop']),
                                    ResidualBlock(256, 512, 3, s[3], c['drop']))
        self.lstm = nn.LSTM(512, c['lstm'], batch_first=True, bidirectional=True)
        self.out = nn.Sequential(nn.Linear(2 * c['lstm'], 256), nn.ReLU(), nn.Dropout(c['emb_drop']), nn.Linear(256, c['emb']))

    def forward(self, x):
        h, _ = self.lstm(self.blocks(self.stem(x)).transpose(1, 2))
        return self.out(h.mean(1))


class CompactEncoder(nn.Module):
    """The encoder of DuoBeat: two convolutions, two BiLSTM layers, mean over time. The BiLSTM layers read 64 steps of 1/8 s, short
    enough to follow the shape of single pulses. (N, channels, samples) -> (N, emb)"""

    def __init__(self, cin, c):
        super().__init__()
        s = c['strides']
        conv = lambda a, b, k, stride: nn.Sequential(nn.Conv1d(a, b, k, stride, k // 2), nn.BatchNorm1d(b), nn.ReLU(), nn.Dropout(c['drop']))
        self.convs = nn.Sequential(conv(cin, 64, 15, s[0]), conv(64, 128, 7, s[1]))
        n = c['lstm_layers']
        self.lstm = nn.LSTM(128, c['lstm'], num_layers=n, batch_first=True, bidirectional=True, dropout=c['drop'] if n > 1 else 0.0) if n else None
        self.out = nn.Sequential(nn.Linear(2 * c['lstm'] if n else 128, 256), nn.ReLU(), nn.Dropout(c['emb_drop']), nn.Linear(256, c['emb']))

    def forward(self, x):
        h = self.convs(x).transpose(1, 2)
        if self.lstm is not None:
            h, _ = self.lstm(h)
        return self.out(h.mean(1))


# ───────────────────────────── HR-aligned spectrum ─────────────────────────────
class HRSpectrum(nn.Module):
    """Amplitude at h * f(HR) for every candidate HR and harmonic h, from a Hann window of `sec` seconds."""

    def __init__(self, sec, harmonics):
        super().__init__()
        n = int(sec * FS)
        t = (torch.arange(n) - n) / FS
        w = torch.hann_window(n, periodic=True)
        f = (HR[None] / 60 * torch.tensor(harmonics, dtype=torch.float32)[:, None]).reshape(-1)
        ang = 2 * math.pi * t[:, None] * f[None]
        self.n, self.h = n, len(harmonics)
        self.register_buffer('win', w / w.sum(), persistent=False)
        self.register_buffer('cos', torch.cos(ang) * (2 * w / w.sum())[:, None], persistent=False)
        self.register_buffer('sin', torch.sin(ang) * (2 * w / w.sum())[:, None], persistent=False)

    @torch.autocast('cuda', enabled=False)
    def forward(self, x):                          # (..., n) -> amplitude (..., harmonics, K), rms (..., 1, 1)
        x = x.float()
        x = x - (x * self.win).sum(-1, keepdim=True)
        a = torch.sqrt((x @ self.cos) ** 2 + (x @ self.sin) ** 2 + 1e-12)
        rms = torch.sqrt((x ** 2 * self.win).sum(-1) + 1e-12)
        return a.unflatten(-1, (self.h, K)), rms[..., None, None]


class Coherence(nn.Module):
    """How much of the PPG at each candidate frequency is phase-locked to the movement over the last `sec` seconds
    (4 s Hann segments, 1 s apart). Motion artifacts are locked to the movement, the pulse is not."""

    def __init__(self, sec=16, harmonics=(1, 2)):
        super().__init__()
        n = 4 * FS
        t, w = torch.arange(n) / FS, torch.hann_window(n, periodic=True)
        f = (HR[None] / 60 * torch.tensor(harmonics, dtype=torch.float32)[:, None]).reshape(-1)
        ang = 2 * math.pi * t[:, None] * f[None]
        self.n, self.seg, self.h = int(sec * FS), n, len(harmonics)
        self.channels = 2 * self.h
        self.register_buffer('cos', torch.cos(ang) * (2 * w / w.sum())[:, None], persistent=False)
        self.register_buffer('sin', torch.sin(ang) * (2 * w / w.sum())[:, None], persistent=False)

    @torch.autocast('cuda', enabled=False)
    def forward(self, ppg, acc):                   # (B, T, n), (B, T, 3, n) -> (B, T, 2 * harmonics, K)
        def ft(x):
            x = x.float().unfold(-1, self.seg, FS)
            x = x - x.mean(-1, keepdim=True)
            return x @ self.cos, x @ self.sin
        pr, pi = ft(ppg)                           # (B, T, segments, F)
        ar, ai = ft(acc)                           # (B, T, 3, segments, F)
        pp, aa = (pr ** 2 + pi ** 2).sum(-2), (ar ** 2 + ai ** 2).sum(-2)
        re = (pr[:, :, None] * ar + pi[:, :, None] * ai).sum(-2)
        im = (pi[:, :, None] * ar - pr[:, :, None] * ai).sum(-2)
        c = (re ** 2 + im ** 2).sum(2) / (pp * aa.sum(2) + 1e-9 + pp * 1e-4)     # 1e-4 g^2: no motion, no coherence
        rms = ppg.float().std(-1, keepdim=True) + 1e-6
        left = torch.sqrt(pp / pr.shape[-2] * (1 - c.clamp(max=1))) / (1.414 * rms)
        return torch.cat([c.unflatten(-1, (self.h, K)), torch.log1p(10 * left).unflatten(-1, (self.h, K))], 2)


class SpecEncoder(nn.Module):
    """Convolutions along the HR axis, shared by all candidates: (N, cin, K) -> (N, cout, K)"""

    def __init__(self, cin, cout, drop):
        super().__init__()
        layers, c = [], cin + 1
        for d in (1, 2, 4):
            layers += [nn.Conv1d(c, cout, 9, padding=4 * d, dilation=d), nn.BatchNorm1d(cout), nn.ReLU(), nn.Dropout(drop)]
            c = cout
        self.net = nn.Sequential(*layers)
        self.register_buffer('pos', ((HR - 125) / 95)[None, None], persistent=False)

    def forward(self, x):
        return self.net(torch.cat([x, self.pos.expand(len(x), 1, K).to(x)], 1))


# ───────────────────────────── decoder ─────────────────────────────
class CausalTCN(nn.Module):
    """(B, T, cin) -> (B, T, c); each output sees the current and up to 30 earlier windows (about 1 min)."""

    def __init__(self, cin, c, drop, dil=(1, 2, 4, 8)):
        super().__init__()
        self.inp = nn.Linear(cin, c)
        self.conv = nn.ModuleList(nn.Conv1d(c, c, 3, dilation=d) for d in dil)
        self.bn = nn.ModuleList(nn.BatchNorm1d(c) for _ in dil)
        self.dil, self.drop = dil, nn.Dropout(drop)

    def forward(self, x):
        x = self.inp(x).transpose(1, 2)
        for conv, bn, d in zip(self.conv, self.bn, self.dil):
            x = x + self.drop(F.relu(bn(conv(F.pad(x, (2 * d, 0))))))
        return x.transpose(1, 2)


class QueryBlock(nn.Module):
    """Residual block over (past windows, HR axis), modulated by the context vector of each window."""

    def __init__(self, c, ctx, dk, dt, drop):
        super().__init__()
        self.dk, self.dt = dk, dt
        self.freq = nn.Conv2d(c, c, (1, 9), padding=(0, 4 * dk), dilation=(1, dk))
        self.time = nn.Conv2d(c, c, (3, 1), dilation=(dt, 1))
        self.bn1, self.bn2 = nn.BatchNorm2d(c), nn.BatchNorm2d(c)
        self.film = nn.Linear(ctx, 2 * c) if ctx else None
        self.drop = nn.Dropout(drop)

    def forward(self, x, ctx):                     # x (B, c, T, K), ctx (B, T, ctx)
        y = self.bn1(self.freq(x))
        if self.film is not None:
            g, b = self.film(ctx).permute(0, 2, 1)[..., None].chunk(2, 1)
            y = y * (1 + g) + b
        y = self.drop(F.relu(y))
        return F.relu(x + self.bn2(self.time(F.pad(y, (0, 0, 2 * self.dt, 0)))))


class BayesFilter(nn.Module):
    """belief(t) ∝ (transition * belief(t-1)) x evidence(t). The transition is a learned kernel over HR changes per 2 s
    step plus a small probability of a jump to any HR, which lets the filter leave a wrong lock. With `ctx` the kernel's
    width and drift follow the context vector (HR moves faster, and upwards, when exercise starts)."""
    R = 25                                         # largest regular change per step (BPM)

    def __init__(self, ctx=0):
        super().__init__()
        self.register_buffer('d', torch.arange(-self.R, self.R + 1).float(), persistent=False)
        self.kernel = nn.Parameter(-self.d.abs() / 2.0)
        self.jump = nn.Parameter(torch.tensor(-4.0))
        self.gain = nn.Parameter(torch.tensor(0.0))
        self.shape = nn.Linear(ctx, 2) if ctx else None
        if ctx:
            nn.init.zeros_(self.shape.weight)
            nn.init.zeros_(self.shape.bias)

    def kernels(self, B, T, ctx):                  # (B, T, 2R+1); entry t moves the belief from t-1 to t
        if self.shape is None:
            return torch.softmax(self.kernel, 0).expand(B, T, -1)
        w, m = (2 * torch.tanh(self.shape(ctx.float()) / 2)).unbind(-1)
        return torch.softmax(self.kernel * torch.exp(w)[..., None] + m[..., None] * self.d / 5, -1)

    def move(self, b, ker, eps):
        b = (F.pad(b, (self.R, self.R)).unfold(-1, 2 * self.R + 1, 1) * ker.flip(-1)[:, None]).sum(-1)
        return (1 - eps) * b / b.sum(-1, keepdim=True).clamp_min(1e-30) + eps / K

    @torch.autocast('cuda', enabled=False)
    def forward(self, logits, ctx=None):           # (B, T, K) -> log belief (B, T, K)
        B, T = logits.shape[:2]
        ev = torch.log_softmax(logits.float(), -1) * self.gain.exp()
        ev = (ev - ev.amax(-1, keepdim=True)).exp()
        ker, eps = self.kernels(B, T, ctx), torch.sigmoid(self.jump)
        b, out = torch.full_like(ev[:, 0], 1 / K), []
        for t in range(T):
            if t:
                b = self.move(b, ker[:, t], eps)
            b = b * ev[:, t]
            b = b / b.sum(-1, keepdim=True).clamp_min(1e-30)
            out.append(b)
        return torch.log(torch.stack(out, 1).clamp_min(1e-12))


class DuoBeatNet(nn.Module):
    def __init__(self, **over):
        super().__init__()
        c = self.c = {**DEFAULT, **over}
        assert c['wave'] or c['spec']
        self.ctx_s = max([WIN / FS] + ([max(c['spec_win'])] if c['spec'] else []) + [16] * bool(c['coh'])) - WIN / FS
        E, d = c['emb'], c['drop']
        if c['wave']:
            Encoder = {'deep': DeepEncoder, 'compact': CompactEncoder}[c['encoder']]
            self.enc_ppg = Encoder(1, c) if c['ppg'] else None
            self.enc_imu = Encoder(4, c) if c['imu'] else None
            n = E * (bool(c['ppg']) + bool(c['imu']))
            self.context = CausalTCN(n, E, d) if c['temporal'] == 'tcn' else nn.Sequential(nn.Linear(n, E), nn.ReLU())
            self.global_head = nn.Sequential(nn.Linear(E, 256), nn.ReLU(), nn.Dropout(c['emb_drop']), nn.Linear(256, K))
        if c['spec']:
            H, W, C = len(c['harmonics']), len(c['spec_win']), c['spec_ch']
            self.spectra = nn.ModuleList(HRSpectrum(s, c['harmonics']) for s in c['spec_win'])
            self.spec_ppg = SpecEncoder(H * W, C, d) if c['ppg'] else None
            self.spec_imu = SpecEncoder(2 * H * W, C, d) if c['imu'] else None
            self.coherence = Coherence() if c['coh'] else None
            self.spec_coh = SpecEncoder(self.coherence.channels, C // 2, d) if c['coh'] else None
            self.mix = nn.Conv2d(C * (bool(c['ppg']) + bool(c['imu'])) + C // 2 * bool(c['coh']), c['dec_ch'], 1)
            dt = lambda i: 2 ** i if c['temporal'] == 'tcn' else 1
            self.blocks = nn.ModuleList(QueryBlock(c['dec_ch'], E if c['wave'] else 0, 2 ** (i % 3), dt(i), d)
                                        for i in range(c['dec_layers']))
            self.query_head = nn.Conv2d(c['dec_ch'], 1, 1)
        self.filter = BayesFilter(E if c['motion_filter'] and c['wave'] else 0) if c['filter'] else None
        # how many earlier windows the network (without the filter) can see
        self.reach = 0
        if c['temporal'] == 'tcn':
            self.reach += 30 if c['wave'] else 0
        if c['spec']:
            self.reach += sum(2 * b.dt for b in self.blocks)

    # windows ending at the same instants, for any window length n: (B, T, ..., n)
    def windows(self, x, n):
        return x[:, int(self.ctx_s * FS) + WIN - n:].unfold(1, n, HOP)

    def forward(self, ppg, acc):
        """ppg (B, L), acc (B, L, 3) -> dict of (B, T, K): `logits` (evidence of each window, the sum of `parts`: the
        context's own vote and the vote of the candidate evidence), `logp` (final log P)."""
        c = self.c
        B = len(ppg)
        parts_out, ctx, e = [], None, {}
        if c['wave']:
            parts = []
            if c['ppg']:
                w = self.windows(ppg, WIN)
                w = w - w.mean(-1, keepdim=True)
                w = (w / (w.std(-1, keepdim=True) + 1e-6)).clamp(-5, 5)
                e['ppg'] = self.enc_ppg(w.reshape(-1, 1, WIN)).view(B, -1, c['emb'])
                parts.append(e['ppg'])
            if c['imu']:
                w = self.windows(acc, WIN)                                        # (B, T, 3, WIN)
                rms = w.pow(2).mean((-1, -2), keepdim=True).sqrt()
                level = ((torch.log10(rms + 0.003) + 1.5)).expand(-1, -1, 1, WIN)  # strength of the movement as 4th channel
                w = torch.cat([w / (rms + 0.01), level], 2)
                e['imu'] = self.enc_imu(w.reshape(-1, 4, WIN)).view(B, -1, c['emb'])
                parts.append(e['imu'])
            ctx = self.context(torch.cat(parts, -1))
            parts_out.append(self.global_head(ctx))
        if c['spec']:
            maps = []
            if c['ppg']:
                m = []
                for s in self.spectra:
                    a, rms = s(self.windows(ppg, s.n))
                    m.append(torch.log1p(10 * a / (1.414 * rms + 1e-6)))
                T = m[0].shape[1]
                maps.append(self.spec_ppg(torch.cat(m, 2).flatten(0, 1)))
            if c['imu']:
                m = []
                for s in self.spectra:
                    a, rms = s(self.windows(acc, s.n))                             # (B, T, 3, H, K)
                    a, rms = a.pow(2).sum(2).sqrt(), rms.pow(2).sum(2).sqrt()       # over the axes: orientation-free
                    m += [torch.log1p(10 * a / (1.414 * rms + 0.01)), torch.log1p(a / 0.01) / 3]
                T = m[0].shape[1]
                maps.append(self.spec_imu(torch.cat(m, 2).flatten(0, 1)))
            if c['coh']:
                n = self.coherence.n
                maps.append(self.spec_coh(self.coherence(self.windows(ppg, n), self.windows(acc, n)).flatten(0, 1)))
            x = torch.cat(maps, 1).view(B, T, -1, K).transpose(1, 2)               # (B, C, T, K)
            x = self.mix(x)
            for blk in self.blocks:
                x = blk(x, ctx)
            parts_out.append(self.query_head(x)[:, 0])
        parts_out = [x.float() for x in parts_out]
        logits = sum(parts_out)
        logp = self.filter(logits, ctx) if self.filter is not None else torch.log_softmax(logits, -1)
        return {'logits': logits, 'parts': parts_out, 'logp': logp, 'emb': e, 'ctx': ctx}


def n_params(m):
    return sum(p.numel() for p in m.parameters())
