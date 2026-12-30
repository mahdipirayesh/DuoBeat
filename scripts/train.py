"""
Trains DuoBeat, or a variant of it.

  python scripts/train.py --name mine                                  all 15 folds, one repeat (about 20 min per fold on one GPU)
  python scripts/train.py --name mine --fold 0,1 --seed 2              two folds of the third repeat
  python scripts/train.py --name one --protocol one_model --fold 0     one network for everybody (the kind the package uses by default)
  python scripts/train.py --name unseen_dalia --exclude dalia --fold 0,1,2          PPG-DaLiA is left out and tested
  python scripts/train.py --name ppg_only --variant ppg_only           an ablation of the paper, see configs/variants.json
  python scripts/train.py --name wide --set lstm=64 steps=4000         any option of train.RECIPE or model.DEFAULT

Networks go to runs/NAME/. Finished folds are skipped and interrupted ones continue, so the same command can simply be run again.
Then:  python scripts/evaluate.py runs/NAME
"""
import argparse
import ast
import json
from pathlib import Path

from duobeat.model import DEFAULT
from duobeat.splits import N_FOLDS
from duobeat.train import RECIPE, train

VARIANTS = json.loads((Path(__file__).resolve().parents[1] / 'configs' / 'variants.json').read_text())


def value(s):
    try:
        return ast.literal_eval(s)
    except (ValueError, SyntaxError):
        return s


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--name', required=True, help='folder below runs/')
ap.add_argument('--protocol', choices=list(N_FOLDS), default='folds')
ap.add_argument('--fold', default='all', help='one fold, a list such as 0,3,5, or all')
ap.add_argument('--seed', type=int, default=0, help='training repeat. The paper uses 0, 1 and 2')
ap.add_argument('--exclude', default='', help='datasets left out of training and tested: dalia, galaxy, ieee')
ap.add_argument('--variant', choices=list(VARIANTS), default='duobeat')
ap.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE')
a = ap.parse_args()
over = {**VARIANTS[a.variant], **{k: value(v) for k, v in (s.split('=', 1) for s in a.set)}}
over = {k: tuple(v) if isinstance(v, list) else v for k, v in over.items()}
unknown = set(over) - set(RECIPE) - set(DEFAULT)
if unknown:
    raise SystemExit(f'unknown options: {", ".join(sorted(unknown))}')
for f in range(N_FOLDS[a.protocol]) if a.fold == 'all' else map(int, a.fold.split(',')):
    train(a.name, a.protocol, f, a.seed, tuple(x for x in a.exclude.split(',') if x), **over)
