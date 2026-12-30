"""
Runs trained networks on their test recordings.

  python scripts/evaluate.py                                      the released networks -> results/windows/{folds,one_model,unseen}.csv.gz
  python scripts/evaluate.py runs/NAME --out NAME                 networks you trained  -> results/windows/NAME.csv.gz
  python scripts/evaluate.py models/folds --out folds_8bit --bits 8       weights rounded to 8 bits

A result file has one row per test window and one pair of columns hr_K, confidence_K per training repeat K. Every checkpoint knows its own test
recordings, and the script stops if one of their people was used for its training or validation. A GPU is used when there is one.
"""
import argparse
import re
from pathlib import Path

import pandas as pd
import torch

from duobeat import evaluation
from duobeat.data import Store
from duobeat.inference import load_checkpoint
from duobeat.paths import MODELS, RESULTS
from duobeat.splits import load_index

KEY = ['dataset', 'person', 'recording', 'file', 'window_end_s', 't_unix', 'activity', 'reference']
PERSON = {m['rec']: m['subject'] for m in load_index()}


def run(files, out, bits=None):
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    store, repeats = Store(dev, list(PERSON)), {}
    for f in files:
        fold, seed = map(int, re.fullmatch(r'fold(\d+)_seed(\d+)', f.stem).groups())
        net, scale, info = load_checkpoint(f, dev)
        test = info['test_recordings']
        seen = {PERSON[r] for r in test} & {*info['train_people'], *info['val_people']}
        assert not seen, f'{f}: {seen} are training or validation people'
        if bits:                                   # keeps the confidence scale of the full network, as a device would
            evaluation.round_weights(net, bits)
        # the 15 folds of a repeat test different people. One model and unseen datasets test the same people in every fold
        k = seed if info['protocol'] == 'folds' and not info['exclude'] else fold
        repeats.setdefault(k, []).append(evaluation.windows(store, evaluation.predict(net, store, test), scale))
        print(f, len(test), 'recordings', flush=True)
    table = None
    for k, parts in sorted(repeats.items()):
        d = pd.concat(parts, ignore_index=True).rename(columns={'hr': f'hr_{k}', 'confidence': f'confidence_{k}'})
        d[f'hr_{k}'], d[f'confidence_{k}'] = d[f'hr_{k}'].round(2), d[f'confidence_{k}'].round(6)
        table = d if table is None else table.merge(d, on=KEY, how='outer', validate='one_to_one')
    order = {d: i for i, d in enumerate(evaluation.NAMES)}
    table = table.sort_values(['recording', 'file', 'window_end_s']).sort_values('dataset', key=lambda s: s.map(order), kind='stable')
    path = RESULTS / 'windows' / f'{out}.csv.gz'
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, compression={'method': 'gzip', 'mtime': 0})
    print(f'\n{path}: {len(table)} windows. Windows with a confidence of at least 0.8, mean over recordings:')
    print(evaluation.summary(table).round(3).to_string(index=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folder', nargs='?', type=Path, help='folder with foldXX_seedY.pt files (default: all released networks)')
    ap.add_argument('--out', help='name of the result file')
    ap.add_argument('--bits', type=int, help='round the weights to this many bits first')
    a = ap.parse_args()
    if a.folder:
        files = sorted(a.folder.rglob('fold*_seed*.pt'))
        assert files, f'no networks in {a.folder}'
        run(files, a.out or a.folder.name, a.bits)
    else:
        for name in ('folds', 'one_model', 'unseen'):
            run(sorted((MODELS / name).rglob('fold*_seed*.pt')), name, a.bits)
