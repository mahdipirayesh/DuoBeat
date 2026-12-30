"""The network, the confidence and the package. Needs no dataset."""
import numpy as np
import pytest
import torch

from duobeat import DuoBeat
from duobeat.inference import calibrate, fit_scale, hr_and_raw_confidence, mass_near, median_hr
from duobeat.model import HR, K, BayesFilter, CompactEncoder, DuoBeatNet, n_params
from duobeat.signals import FS, HOP, WIN
from duobeat.train import RECIPE, loss_fn


def pulse(hr, seconds, fs, noise=0.05, seed=0):
    t = np.arange(int(seconds * fs)) / fs
    p = 2 * np.pi * hr / 60 * t
    return np.sin(p) + 0.4 * np.sin(2 * p + 1) + noise * np.random.RandomState(seed).randn(len(t))


def test_the_network_of_the_paper():
    m = DuoBeatNet()
    assert n_params(m) == 1_777_895
    for e in (m.enc_ppg, m.enc_imu):
        assert isinstance(e, CompactEncoder) and sum(isinstance(x, torch.nn.Conv1d) for x in e.modules()) == 2
        assert e.lstm.num_layers == 2 and e.lstm.bidirectional and e.lstm.hidden_size == 32


@pytest.mark.parametrize('over', [{}, {'filter': False}, {'imu': False, 'coh': False}, {'ppg': False, 'coh': False}, {'wave': False}, {'spec': False},
                                  {'lstm_layers': 1}, {'lstm_layers': 0}, {'strides': (4, 4)}, {'encoder': 'deep', 'lstm': 64}])
def test_a_window_does_not_depend_on_later_samples(over):
    torch.manual_seed(0)
    m = DuoBeatNet(**over).eval()
    n = int(m.ctx_s * FS) + WIN + 59 * HOP
    end = int(m.ctx_s * FS) + WIN + 39 * HOP       # last sample that window 39 may use
    ppg, acc = torch.randn(1, n), torch.randn(1, n, 3)
    p2, a2 = ppg.clone(), acc.clone()
    p2[:, end:], a2[:, end:] = torch.randn(1, n - end) * 100, torch.randn(1, n - end, 3)
    with torch.no_grad():
        x, y = m(ppg, acc)['logp'], m(p2, a2)['logp']
    d = (x - y).abs().amax((0, 2))                 # largest change of each window's output
    assert d[:40].max() < 1e-3 and d[40:].min() > 20 * d[:40].max()


def test_the_tracker_gives_probabilities_and_can_leave_a_wrong_value():
    ev = torch.full((1, 40, K), -4.0)
    ev[:, :20, 40], ev[:, 20:, 100] = 4.0, 4.0     # the evidence jumps from 70 to 130 BPM
    p = BayesFilter()(ev).exp()
    assert torch.allclose(p.sum(-1), torch.ones(1, 40), atol=1e-4)
    assert abs(median_hr(p[0, 19]) - 70) < 2 and abs(median_hr(p[0, -1]) - 130) < 2


def test_confidence_is_the_probability_of_being_within_5_bpm():
    p = torch.softmax(torch.as_tensor(np.random.RandomState(0).randn(50, K) * 3), -1)
    h = median_hr(p)
    draws = HR[torch.multinomial(p, 20000, replacement=True)] + torch.rand(50, 20000) - 0.5
    assert ((draws - h[:, None]).abs() <= 5).float().mean(1).sub(mass_near(p, h)).abs().max() < 0.02
    assert ((draws < h[:, None]).float().mean(1) - 0.5).abs().max() < 0.02


def test_calibration_repairs_overconfidence_and_keeps_the_order():
    rng = np.random.RandomState(0)
    true = rng.uniform(0.3, 1, 5000)
    raw = 1 / (1 + (1 / true - 1) ** 2)            # claims more than it keeps
    good = rng.rand(5000) < true
    ab = fit_scale([('dalia', raw, good)])
    c = calibrate(raw, ab)
    assert np.abs(c - true).mean() < 0.3 * np.abs(raw - true).mean() and ab[1] > 0


def test_windows_without_reference_do_not_affect_the_loss():
    lp = torch.log_softmax(torch.randn(2, 6, K), -1)
    out, hr, mask = {'logp': lp, 'logits': lp, 'parts': [lp]}, torch.full((2, 6), 80.0), torch.ones(2, 6, dtype=torch.bool)
    mask[:, 4:] = False
    a = loss_fn(out, hr, mask, RECIPE)
    hr[:, 4:] = 0.0
    assert torch.allclose(a, loss_fn(out, hr, mask, RECIPE))


# ───────────── the package on signals made here ─────────────
@pytest.fixture(scope='module')
def model():
    return DuoBeat(device='cpu')


@pytest.mark.parametrize('hr, fs', [(62, 64), (95, 25), (140, 100)])
def test_finds_a_clean_pulse(model, hr, fs):
    acc = np.random.RandomState(1).randn(60 * 32, 3) * 0.004 + [0, 0, 1]
    out = model(pulse(hr, 60, fs), acc, fs_ppg=fs, fs_acc=32)
    assert len(out.time) == len(out.hr) == 27 and out.time[0] == 8 and out.probability.shape == (27, K)
    assert np.abs(out.hr[5:] - hr).max() < 3 and out.confidence[5:].mean() > 0.8
    assert np.nanmax(np.abs(out.reported()[5:] - hr)) < 3


def test_noise_gets_a_low_confidence(model):
    rng = np.random.RandomState(2)
    out = model(rng.randn(90 * 32), rng.randn(90 * 32, 3), fs_ppg=32)
    assert out.confidence.mean() < 0.5 and np.isnan(out.reported(1.01)).all()


def test_wrong_input_is_refused(model):
    x, a = np.zeros(3200), np.zeros((3200, 3))
    with pytest.raises(ValueError, match='shape|expected'):
        model(x, a.T, fs_ppg=32)
    with pytest.raises(ValueError, match='shorter'):
        model(x[:100], a[:100], fs_ppg=32)
    x[5] = np.nan
    with pytest.raises(ValueError, match='NaN'):
        model(x, a, fs_ppg=32)
