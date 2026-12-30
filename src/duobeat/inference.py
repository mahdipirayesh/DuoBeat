"""From signals to P(HR), and from P(HR) to one heart rate with a calibrated confidence."""
import numpy as np
import torch
from scipy.optimize import minimize

from .model import HR, K, DuoBeatNet
from .signals import HOP, WIN, FS

TOLERANCE = 5.0                # BPM. Confidence = probability that the reported HR is this close to the ECG


# ───────────── trained networks ─────────────
def save_checkpoint(path, state, cfg, scale, **info):
    """Weights are stored in half precision."""
    torch.save({'model': {k: v.half() if v.is_floating_point() else v for k, v in state.items()}, 'cfg': cfg,
                'scale': tuple(map(float, scale)), 'info': info}, path)


def load_checkpoint(path, device='cpu'):
    """(network, confidence scale (a, b), info). info names the people used for training, validation and testing."""
    c = torch.load(path, map_location='cpu', weights_only=True)
    model = DuoBeatNet(**c['cfg'])
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in c['model'].items()})
    return model.to(device).eval(), tuple(c['scale']), c['info']


# ───────────── P(HR) ─────────────
@torch.no_grad()
def posteriors(model, sequences, chunk=600):
    """[(ppg (1, L), acc (1, L, 3))] -> [P(HR) (windows, 191)]. L = extra past + 8 s + (windows - 1) * 2 s at 32 Hz.
    Every sequence runs from its start to its end. Long ones are cut into chunks that overlap by more than the network can look
    back. The tracker then runs once over the whole sequence."""
    model.eval()
    dev, past, ctx_n = next(model.parameters()).device, model.reach + 1, int(model.ctx_s * FS)
    tracker, model.filter = model.filter, None
    logits, ctx = [], []
    try:
        for ppg, acc in sequences:
            T, lo, cx = (ppg.shape[1] - ctx_n - WIN) // HOP + 1, [], []
            for a in range(0, T, chunk):
                a0 = max(0, a - past)
                i0, i1 = a0 * HOP, ctx_n + WIN + (min(T, a + chunk) - 1) * HOP
                with torch.autocast('cuda', torch.bfloat16, enabled=dev.type == 'cuda'):
                    y = model(ppg[:, i0:i1].to(dev), acc[:, i0:i1].to(dev))
                lo.append(y['logits'][0, a - a0:].float())
                if y['ctx'] is not None:
                    cx.append(y['ctx'][0, a - a0:].float())
            logits.append(torch.cat(lo))
            ctx.append(torch.cat(cx) if cx else None)
    finally:
        model.filter = tracker
    if tracker is not None:                        # all sequences in one batch, padded after their end
        pad = lambda v: torch.nn.utils.rnn.pad_sequence(v, batch_first=True)
        logp = tracker(pad(logits), pad(ctx) if ctx[0] is not None else None)
        logits = [logp[i, :len(x)] for i, x in enumerate(logits)]
    return [torch.softmax(x, -1).cpu() for x in logits]


# ───────────── heart rate and confidence ─────────────
def median_hr(p):
    """P(HR) (..., 191) -> HR. The median of the distribution has the lowest expected absolute error."""
    hr, c = HR.to(p), p.cumsum(-1)
    k = (c < 0.5).sum(-1, keepdim=True).clamp(max=K - 1)
    lo = torch.where(k > 0, c.gather(-1, (k - 1).clamp(min=0)), torch.zeros_like(c[..., :1]))
    return (hr[k] - 0.5 + (0.5 - lo) / p.gather(-1, k).clamp_min(1e-9))[..., 0]


def mass_near(p, hr_hat, tol=TOLERANCE):
    """Probability within `tol` BPM of hr_hat: the confidence before calibration."""
    hr = HR.to(p)
    edge = lambda e: (e[..., None] - (hr - 0.5)).clamp(0, 1)          # share of each 1 BPM bin below e
    return (p * (edge(hr_hat + tol) - edge(hr_hat - tol))).sum(-1)


def hr_and_raw_confidence(p):
    """numpy arrays (windows,), from P(HR) (windows, 191)."""
    q = torch.as_tensor(np.asarray(p), dtype=torch.float32)
    q = q / q.sum(-1, keepdim=True)
    h = median_hr(q)
    return h.numpy().astype(float), mass_near(q, h).numpy().astype(float)


def calibrate(raw, scale):
    """Logistic function with the two numbers fitted on validation people. Changes the confidence, never the HR."""
    c = np.clip(raw, 1e-3, 1 - 1e-3)
    return 1 / (1 + np.exp(-(scale[0] + scale[1] * np.log(c / (1 - c)))))


def fit_scale(groups):
    """groups: [(dataset family, raw confidence, HR within 5 BPM of the ECG?)] of validation people -> (a, b) with the lowest log loss.
    Every family counts equally. A weak pull towards (0, 1), which means no change, keeps the fit stable with few people."""
    fam = np.concatenate([np.full(len(c), f) for f, c, _ in groups])
    conf, good = (np.concatenate([g[i] for g in groups]) for i in (1, 2))
    names, code = np.unique(fam, return_inverse=True)
    w = 1 / np.bincount(code)[code]

    def loss(ab):
        q = np.clip(calibrate(conf, ab), 1e-6, 1 - 1e-6)
        return -(w * np.where(good, np.log(q), np.log(1 - q))).sum() + 0.01 * (ab[0] ** 2 + (ab[1] - 1) ** 2)
    return tuple(float(v) for v in minimize(loss, [0.0, 1.0], method='Nelder-Mead').x)
