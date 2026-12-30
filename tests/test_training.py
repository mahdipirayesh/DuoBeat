"""An interrupted training run must end like one that was never stopped. Needs the prepared recordings."""
import numpy as np
import pytest
import torch

from duobeat import train as T
from duobeat.paths import CACHE

if not (CACHE / 'index.json').exists():
    pytest.skip('run scripts/prepare_data.py first', allow_module_level=True)


def test_resume(tmp_path, monkeypatch):
    parts = {'train': ['ieee_train_01', 'ieee_train_02'], 'val': ['ieee_train_03'], 'test': ['ieee_train_04']}
    monkeypatch.setattr(T.splits, 'fold_recordings', lambda *a: {k: list(v) for k, v in parts.items()})
    small = dict(steps=8, B=2, T=8, w_wildppg=0.0, w_dalia=0.0, w_galaxy=0.0, w_galaxy_e4=0.0, emb=32, lstm=16, spec_ch=8, dec_ch=8, check_every=4, save_every=3)
    loss, calls = T.loss_fn, []

    def killed(*a):
        calls.append(1)
        if len(calls) == 8:                        # the last saved state is the one after step 6
            raise KeyboardInterrupt
        return loss(*a)
    monkeypatch.setattr(T, 'RUNS', tmp_path / 'whole')
    whole = torch.load(T.train('x', **small), weights_only=True)
    monkeypatch.setattr(T, 'RUNS', tmp_path / 'killed')
    monkeypatch.setattr(T, 'loss_fn', killed)
    with pytest.raises(KeyboardInterrupt):
        T.train('x', **small)
    monkeypatch.setattr(T, 'loss_fn', loss)
    path = T.train('x', **small)
    assert 'resumed after step 6' in path.with_suffix('.log').read_text() and not path.with_suffix('.resume').exists()
    again = torch.load(path, weights_only=True)
    assert again['info'] == whole['info'] and again['info']['test_recordings'] == ['ieee_train_04']
    if not torch.cuda.is_available():              # sums on a GPU differ slightly from run to run
        assert all(torch.allclose(whole['model'][k].float(), again['model'][k].float(), atol=1e-3) for k in whole['model'])
        assert np.allclose(whole['scale'], again['scale'], atol=1e-2)
