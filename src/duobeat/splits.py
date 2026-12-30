"""
Who is trained on, validated on and tested. The unit is always the PERSON, never the recording or the window.

folds       15 folds. Every person of PPG-DaLiA is tested once (leave one person out). The people of GalaxyPPG and of the SPC training
            set are spread over the same folds, so each of them is also tested once, by networks that never saw them.
one_model   One network, trained on the design people of all datasets together and tested once on everybody else. Folds 0 to 2
            differ only in who of the design people is used for validation.

`exclude` leaves whole datasets out of training and tests on them (datasets the network has never seen).

In every fold the training, validation and test people are disjoint. Validation people set the two numbers of the confidence, test
people are only predicted. Both devices and all pieces of a person stay on the same side.

The SPC test recordings (10 recordings of 8 people, the archive does not say who is who) are never trained or validated on.
Recording j is predicted by the network of fold j. The people of WildPPG are only ever added to the training data.
"""
import json

import numpy as np

from .paths import CACHE

DALIA_DESIGN = [f'dalia_S{i}' for i in (1, 3, 6, 9, 10, 12, 14)]
GALAXY_DESIGN = [f'galaxy_P{i:02d}' for i in range(2, 13)]
N_FOLDS = {'folds': 15, 'one_model': 3}
N_VAL = {'folds': dict(dalia=2, galaxy=2, ieee=1), 'one_model': dict(dalia=1, galaxy=1, ieee=1)}


def load_index():
    """One entry per continuous piece of a recording that can be tested, written by scripts/prepare_data.py."""
    return json.loads((CACHE / 'index.json').read_text())


def extra_index():
    """Recordings that are only ever used for training (WildPPG)."""
    f = CACHE / 'index_wildppg.json'
    return json.loads(f.read_text()) if f.exists() else []


def family(person):
    return person.split('_')[0]                    # dalia | galaxy | ieee


def is_design(person):
    """People whose results were allowed to influence the design of the network."""
    f = family(person)
    if f == 'dalia':
        return person in DALIA_DESIGN
    if f == 'galaxy':
        return person in GALAXY_DESIGN
    return person != 'ieee_test_group'


def people(index=None):
    out = {'dalia': [], 'galaxy': [], 'ieee': []}
    for p in sorted({m['subject'] for m in index or load_index()}):
        if p != 'ieee_test_group':
            out[family(p)].append(p)
    return out


def fold_people(protocol, fold, exclude=(), index=None):
    """{'train': set, 'val': set, 'test': set} of people."""
    k = N_FOLDS[protocol]
    assert 0 <= fold < k
    split = {'train': set(), 'val': set(), 'test': set()}
    for i, (fam, ps) in enumerate(people(index).items()):
        order = list(np.random.RandomState(100 + i).permutation(ps))
        if fam in exclude:
            split['test'] |= set(order)
            continue
        test = [] if exclude else order[fold::k]
        if protocol == 'one_model':
            test = [p for p in order if not is_design(p)]
        rest = [p for p in order if p not in test]
        val = list(np.random.RandomState(1000 * (i + 1) + fold).permutation(rest))[:N_VAL[protocol][fam]]
        split['test'] |= set(test)
        split['val'] |= set(val)
        split['train'] |= set(rest) - set(val)
    return split


def fold_recordings(protocol, fold, exclude=(), index=None):
    """The same as names of recordings."""
    idx = index or load_index()
    out = {k: [m['rec'] for m in idx if m['subject'] in v] for k, v in fold_people(protocol, fold, exclude, idx).items()}
    tests = sorted(m['rec'] for m in idx if m['subject'] == 'ieee_test_group')
    if 'ieee' in exclude or protocol == 'one_model':
        out['test'] += tests
    elif not exclude and fold < len(tests):
        out['test'].append(tests[fold])
    return out
