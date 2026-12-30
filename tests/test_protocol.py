"""Is the evaluation honest? Needs the prepared recordings (scripts/prepare_data.py)."""
import numpy as np
import pytest
import torch

from duobeat import splits
from duobeat.paths import CACHE, MODELS

if not (CACHE / 'index.json').exists():
    pytest.skip('run scripts/prepare_data.py first', allow_module_level=True)

from duobeat.data import FS, Store
from duobeat.evaluation import predict
from duobeat.inference import load_checkpoint
from duobeat.model import DuoBeatNet
from duobeat.train import RECIPE

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
PERSON = {m['rec']: m['subject'] for m in splits.load_index()}
RELEASED = sorted(MODELS.rglob('fold*_seed*.pt'))


@pytest.fixture(scope='module')
def store():
    return Store(DEV, ['dalia_S6', 'ieee_train_01'])


def test_nobody_is_on_two_sides_and_everybody_is_tested_once():
    tested = []
    for f in range(splits.N_FOLDS['folds']):
        r = splits.fold_recordings('folds', f)
        p = {k: {PERSON[x] for x in v} for k, v in r.items()}
        assert p['train'] and p['val'] and p['test']
        assert not p['train'] & p['val'] and not p['train'] & p['test'] and not p['val'] & p['test']
        tested += r['test']
    assert sorted(tested) == sorted(PERSON)


def test_both_devices_and_all_pieces_of_a_person_stay_together():
    for f in range(splits.N_FOLDS['folds']):
        for v in splits.fold_recordings('folds', f).values():
            for x in v:
                if x.startswith('galaxy'):
                    assert {y for y in PERSON if PERSON[y] == PERSON[x]} <= set(v)


def test_spc_test_recordings_are_never_trained_or_validated_on():
    for protocol, n in splits.N_FOLDS.items():
        for f in range(n):
            r = splits.fold_recordings(protocol, f)
            assert not [x for x in r['train'] + r['val'] if x.startswith('ieee_test')]


def test_an_excluded_dataset_is_tested_completely_and_never_seen():
    for fam in ('dalia', 'galaxy', 'ieee'):
        r = splits.fold_recordings('folds', 1, exclude=(fam,))
        assert not [x for x in r['train'] + r['val'] if x.startswith(fam)]
        assert set(r['test']) == {x for x in PERSON if x.startswith(fam)}


def test_one_model_is_trained_on_design_people_and_tested_on_all_others():
    for f in range(splits.N_FOLDS['one_model']):
        r = splits.fold_recordings('one_model', f)
        assert all(splits.is_design(PERSON[x]) for x in r['train'] + r['val'])
        assert set(r['test']) == {x for x, p in PERSON.items() if not splits.is_design(p)}


def test_extra_people_are_nobody_we_test():
    extra = splits.extra_index()
    if not extra:
        pytest.skip('WildPPG is not prepared')
    assert not {m['subject'] for m in extra} & set(PERSON.values()) and not {m['rec'] for m in extra} & set(PERSON)


@pytest.mark.parametrize('path', RELEASED, ids=lambda p: '/'.join(p.parts[-3:]))
def test_released_networks_were_trained_on_exactly_these_splits(path):
    i = torch.load(path, map_location='cpu', weights_only=True)['info']
    want = splits.fold_recordings(i['protocol'], i['fold'], tuple(i['exclude']))
    who = lambda recs: {PERSON[r] for r in recs}
    assert {p for p in i['train_people'] if not p.startswith('wildppg')} == who(want['train'])
    assert set(i['val_people']) == who(want['val']) and set(i['test_recordings']) == set(want['test'])


def test_recordings_are_continuous_and_labels_lie_inside():
    for m in splits.load_index():
        z = np.load(CACHE / f"{m['rec']}.npz")
        assert np.isfinite(z['x']).all()
        assert (z['lab_end'] >= 8 - 1e-6).all() and (z['lab_end'] <= len(z['x']) / FS + 0.04).all()
        assert np.allclose(np.diff(z['lab_end']), np.median(np.diff(z['lab_end'])), atol=1e-3), m['rec']


def test_sampled_labels_match_the_reference(store):
    r, e = torch.tensor([store.id['dalia_S6']], device=DEV), store.ev[store.id['dalia_S6']]
    y, ok = store.label_at(r, torch.as_tensor(e['lab_end'][5:500], dtype=torch.float32, device=DEV)[None])
    assert ok.all() and np.allclose(y[0].cpu().numpy(), e['lab'][5:500], atol=1e-3)


def test_faster_playback_raises_the_heart_rate():
    """A stretched pure tone must land on the stretched label."""
    s = Store(DEV, ['ieee_train_01'])
    t = torch.arange(len(s.x), device=DEV) / FS
    s.x[:, :2] = torch.sin(2 * np.pi * 1.5 * t)[:, None]     # 90 BPM
    s.lab[:], s.lmask[:] = 90.0, True
    aug = {**RECIPE, 'p_stretch': 1.0, 'p_artifact': 0.0}
    g = torch.Generator(DEV).manual_seed(0)
    ppg, _, hr, _ = s.batch(s.weights(['ieee_train_01'], {'ieee_train': 1.0}, 60), 16, 16, 0, aug, g)
    f = torch.fft.rfftfreq(16384, 1 / FS).to(DEV) * 60
    peak = f[torch.fft.rfft(ppg * torch.hann_window(ppg.shape[1], device=DEV), 16384).abs().argmax(1)]
    assert hr.std() > 5 and (peak - hr[:, 0]).abs().max() < 1.0


def test_the_package_gives_the_same_values_as_the_evaluation():
    """DuoBeat(...) on the prepared signals of a recording against the evaluation code, which reads them from the store."""
    from duobeat import DuoBeat
    from duobeat.inference import hr_and_raw_confidence, calibrate, posteriors
    m = DuoBeat(device='cpu')
    s = Store('cpu', ['ieee_test_01'])
    a = predict(m.net, s, ['ieee_test_01'])['ieee_test_01']
    x = s.x
    past = torch.zeros(int(m.net.ctx_s * FS), 5)
    b = posteriors(m.net, [(torch.cat([past, x])[None, :, :2].mean(-1), torch.cat([past, x])[None, :, 2:])])[0].numpy()[:len(a)]
    assert np.abs(a - b).max() < 1e-4


def test_cutting_a_long_recording_into_chunks_changes_nothing(store):
    from duobeat.inference import posteriors
    torch.manual_seed(0)
    m = DuoBeatNet().to(DEV)
    q = [(p, a) for p, a, _ in store.eval_sequences('dalia_S6', m.ctx_s)]
    assert (posteriors(m, q, chunk=10 ** 6)[0] - posteriors(m, q, chunk=300)[0]).abs().max() < 5e-3


@pytest.mark.parametrize('path', RELEASED[:1])
def test_checkpoints_load(path):
    net, scale, info = load_checkpoint(path)
    assert not net.training and len(scale) == 2 and scale[1] > 0 and info['test_recordings']
