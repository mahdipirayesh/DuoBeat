"""Training of one network. The test people of the fold are never loaded here."""
import copy
import json
import math
import os
import time

import numpy as np
import torch

from . import splits
from .data import Store
from .evaluation import confidence_scale, predict
from .inference import median_hr, save_checkpoint
from .model import HR, DuoBeatNet, n_params
from .paths import RUNS
from .signals import HOP_S, WIN_S

RECIPE = dict(                                     # the recipe of the paper
    steps=8000, B=32, T=32,                        # B sequences of T windows per step
    lr=1e-3, wd=0.02, warmup=0.05, clip=1.0, ema=0.998,
    sigma=1.5,                                     # width of the target distribution around the ECG heart rate, BPM
    aux=0.3, aux_parts=0.3,                        # extra losses: before the tracker, and for each vote alone
    w_dalia=0.4, w_galaxy=0.2, w_galaxy_e4=0.2, w_ieee_train=0.2, w_wildppg=0.4,       # share of each dataset in a batch (relative)
    p_stretch=0.7, stretch=1.4,                    # playback up to 1.4 times faster or slower, the HR changes with it
    p_flip=0.0, rotate=1, p_artifact=0.3, artifact=1.5, noise=0.0)


def loss_fn(out, hr, mask, c):
    """Cross entropy against a narrow bell around the ECG heart rate. Windows without a reference have weight 0."""
    grid = HR.to(hr)
    hr = torch.where(mask, hr, torch.full_like(hr, 100.0))
    tgt = torch.exp(-0.5 * ((grid - hr[..., None]) / c['sigma']) ** 2)
    tgt = tgt / tgt.sum(-1, keepdim=True)
    n = mask.sum().clamp(min=1)
    ce = lambda lp: (-(tgt * lp).sum(-1) * mask).sum() / n
    loss = ce(out['logp'])
    if c['aux']:
        loss = loss + c['aux'] * ce(torch.log_softmax(out['logits'], -1))
    if c['aux_parts'] and len(out['parts']) > 1:
        loss = loss + c['aux_parts'] * sum(ce(torch.log_softmax(x, -1)) for x in out['parts'])
    return loss


def validation_error(store, preds):
    """MAE over all windows: mean over the recordings of a dataset."""
    err = {}
    for r, p in preds.items():
        e, m = store.ev[store.id[r]], store.meta[store.id[r]]
        a = np.abs(median_hr(torch.as_tensor(p)).numpy() - e['lab'])[e['ev']]
        if len(a):
            err.setdefault(m['dataset'], {}).setdefault(m['parent'], []).append(a)
    return {d: float(np.mean([np.concatenate(v).mean() for v in q.values()])) for d, q in err.items()}


def train(name, protocol='folds', fold=0, seed=0, exclude=(), check_every=1000, save_every=1000, **over):
    """Writes runs/NAME/foldXX_seedS.pt. `over` changes entries of RECIPE or of the network (model.DEFAULT). An interrupted
    run continues from its last saved state, a finished one is skipped."""
    c = {**RECIPE, **{k: v for k, v in over.items() if k in RECIPE}}
    net = {k: v for k, v in over.items() if k not in RECIPE}
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    stem = f'fold{fold:02d}_seed{seed}'
    final, resume = out / f'{stem}.pt', out / f'{stem}.resume'
    if final.exists():
        print(final, 'is already trained')
        return final
    same = json.dumps([protocol, fold, seed, list(exclude), c, net], sort_keys=True)
    old = torch.load(resume, map_location='cpu', weights_only=True) if resume.exists() else {}
    old = old if old.get('config') == same else {}
    log = open(out / f'{stem}.log', 'a' if old else 'w')
    say = lambda *a: (print(*a, flush=True), print(*a, file=log, flush=True))

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(1000 * fold + seed)
    gen = torch.Generator(dev).manual_seed(77 + 1000 * fold + seed)

    parts = splits.fold_recordings(protocol, fold, exclude)
    extra = [m['rec'] for m in splits.extra_index()] if c['w_wildppg'] else []
    if c['w_wildppg'] and not extra:
        raise SystemExit('WildPPG is not prepared. Run scripts/prepare_wildppg.py, or train without it: --variant no_wildppg')
    store = Store(dev, parts['train'] + parts['val'] + extra)
    model = DuoBeatNet(**net).to(dev)
    ema = copy.deepcopy(model)
    say(json.dumps({'fold': fold, 'seed': seed, 'recipe': c, 'network': model.c, 'parameters': n_params(model)}))
    say(f"training on {len(parts['train']) + len(extra)} files, validation on {', '.join(parts['val'])}")

    decay, rest = [p for p in model.parameters() if p.ndim > 1], [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': c['wd']}, {'params': rest, 'weight_decay': 0.0}],
                            lr=c['lr'], betas=(0.9, 0.98), fused=dev.type == 'cuda')
    warm = max(1, int(c['warmup'] * c['steps']))
    rate = lambda i: min((i + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(1, max(0, i - warm) / (c['steps'] - warm)))) + 1e-3)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, rate)
    share = {d: c[f'w_{d}'] for d in ('dalia', 'galaxy', 'galaxy_e4', 'ieee_train', 'wildppg')}
    w = store.weights(parts['train'] + extra, share, min_s=(WIN_S + (c['T'] - 1) * HOP_S) * c['stretch'] + 1)

    run, first, t0 = 0.0, 1, time.time()
    if old:                                        # goes on as if nothing had happened
        model.load_state_dict(old['model']); ema.load_state_dict(old['ema'])
        opt.load_state_dict(old['opt']); sched.load_state_dict(old['sched'])
        gen.set_state(old['gen']); torch.set_rng_state(old['rng'])
        if dev.type == 'cuda':
            torch.cuda.set_rng_state(old['rng_cuda'])
        run, first, t0 = old['run'].to(dev), old['step'] + 1, t0 - old['seconds']
        say('resumed after step', old['step'])

    for step in range(first, c['steps'] + 1):
        model.train()
        ppg, acc, hr, mask = store.batch(w, c['B'], c['T'], model.ctx_s, c, gen)
        with torch.autocast('cuda', torch.bfloat16, enabled=dev.type == 'cuda'):
            o = model(ppg, acc)
        loss = loss_fn(o, hr, mask, c)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), c['clip'])
        opt.step(); sched.step()
        with torch.no_grad():                      # moving average of the weights: this is the network that is kept
            d = min(c['ema'], (step + 1) / (step + 10))
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - d)
            for a, b in zip(ema.buffers(), model.buffers()):
                a.copy_(b) if not a.is_floating_point() else a.lerp_(b, 1 - d)
        run = 0.98 * run + 0.02 * loss.detach() if step > 1 else loss.detach()
        if step % check_every == 0 or step == c['steps']:
            if not math.isfinite(float(run)):
                raise RuntimeError('training diverged')
            v = validation_error(store, predict(ema, store, parts['val']))
            say(f'step {step} loss {float(run):.3f} validation MAE ' + ' '.join(f'{k}={x:.2f}' for k, x in v.items()) + f' | {time.time() - t0:.0f} s')
        if step % save_every == 0 and step < c['steps']:
            tmp = resume.with_suffix('.tmp')
            torch.save({'config': same, 'step': step, 'model': model.state_dict(), 'ema': ema.state_dict(), 'opt': opt.state_dict(),
                        'sched': sched.state_dict(), 'run': run, 'seconds': time.time() - t0, 'gen': gen.get_state(), 'rng': torch.get_rng_state(),
                        'rng_cuda': torch.cuda.get_rng_state() if dev.type == 'cuda' else None}, tmp)
            os.replace(tmp, resume)                # never a half-written file

    # the confidence is calibrated on validation people of the datasets the network was trained on
    trained = [f for f, k in (('dalia', ('w_dalia',)), ('galaxy', ('w_galaxy', 'w_galaxy_e4')), ('ieee', ('w_ieee_train',))) if any(c[x] for x in k)]
    scale = confidence_scale(store, predict(ema, store, parts['val']), trained)
    person = {m['rec']: m['subject'] for m in store.meta}
    who = lambda recs: sorted({person[r] for r in recs})
    save_checkpoint(final, ema.state_dict(), model.c, scale, protocol=protocol, fold=fold, seed=seed, exclude=list(exclude),
                    train_people=who(parts['train'] + extra), val_people=who(parts['val']), test_recordings=sorted(parts['test']))
    resume.unlink(missing_ok=True)
    say(f'{final} | confidence scale {scale[0]:.3f} {scale[1]:.3f} | {time.time() - t0:.0f} s')
    return final
