"""Tests for curve_inference (simulation-trained inference, proposal 7)."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip('torch')

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'synthetic_data'))

from curve_inference.encoding import GRID, N_CHANNELS, N_GRID, encode, resample  # noqa: E402
from curve_inference.labels import (BAD_FAMILIES, FAMILIES, family_of,  # noqa: E402
                                    from_theta, theta_defined, to_theta)
from curve_inference.model import CurveNet  # noqa: E402


def test_resample_masks_after_run_end():
    t = np.arange(0, 24.01, 0.25)
    y = 0.1 + 0.01 * t
    g, d, dt = resample(t, y)
    assert g.shape == (N_GRID,)
    assert d == pytest.approx(24.0) and dt == pytest.approx(0.25)
    assert np.allclose(g[GRID <= 24], 0.1 + 0.01 * GRID[GRID <= 24], atol=1e-6)
    assert np.all(g[GRID > 24] == 0)


def test_encode_shapes_and_mask_channel():
    t = np.arange(0, 48, 0.5)
    x, s = encode(t, np.linspace(0, 1, len(t)))
    assert x.shape == (1, N_CHANNELS, N_GRID) and s.shape == (1, 2)
    assert x[0, 2].sum() == pytest.approx((GRID <= t[-1] + 1e-6).sum())


def test_resample_drops_nan_and_sorts():
    t = np.array([2.0, 0.0, 1.0, np.nan, 3.0])
    y = np.array([0.2, 0.0, 0.1, 0.5, np.nan])
    g, d, _ = resample(t, y)
    assert d == pytest.approx(2.0)
    assert g[2] == pytest.approx(0.1)


def test_every_bad_scenario_has_a_family():
    from src.curve_scenarios import ALL_SCENARIOS
    for name, cfg in ALL_SCENARIOS.items():
        if cfg.expected_class == 'BAD':
            assert family_of(name, 'BAD', 0.5) in FAMILIES
    members = [s for v in BAD_FAMILIES.values() for s in v]
    assert len(members) == len(set(members))
    assert set(members) <= set(ALL_SCENARIOS)


def test_family_is_per_curve_for_oracle_labels():
    assert family_of('noise_ladder_3', 'GOOD') == 'good'
    assert family_of('noise_ladder_1', 'BAD', 1.0) == 'too_noisy'
    assert family_of('haldane_strong_inhibition', 'BAD', 0.05) == 'no_growth'


def test_theta_round_trip_and_definedness():
    th = to_theta(1.2, 0.2, 4.0)
    assert np.allclose(from_theta(th), [1.2, 0.2, 4.0])
    ok = theta_defined([1.0, 0.001, 1.0, np.nan], [0.1, 0.1, 0.0, 0.1], [2, 2, 2, 2])
    assert ok.tolist() == [True, False, False, False]


def test_model_posterior_is_a_proper_density():
    torch.manual_seed(0)
    m = CurveNet(len(FAMILIES), 64)
    t = np.arange(0, 100, 0.25)
    x, s = encode(t, 1.0 / (1 + np.exp(-(t - 20) / 4)))
    o = m(torch.as_tensor(np.repeat(x, 2, 0)), torch.as_tensor(np.repeat(s, 2, 0)))
    q = m.posterior(o['mdn'])
    z = q.sample((500,))
    assert z.shape == (500, 2, 3)
    assert torch.isfinite(q.log_prob(z)).all()
    assert o['family'].shape == (2, len(FAMILIES)) and o['scenario'].shape == (2, 64)


def test_trained_model_if_present():
    path = ROOT / 'models' / 'curve_inference' / 'curvenet.pt'
    if not path.exists():
        pytest.skip('no trained model')
    from curve_inference.predict import CurveInference
    ci = CurveInference.load(path)
    t = np.arange(0, 100, 0.25)
    A, mu, lam = 1.2, 0.2, 5.0
    y = A * np.exp(-np.exp(mu * np.e / A * (lam - t) + 1))
    out = ci.predict(t, y)
    assert out['p_good'] > 0.5
    assert out['A_q025'] < A < out['A_q975']
    assert out['mu_q025'] < mu < out['mu_q975']
    flat = ci.predict(t, np.full_like(t, 0.01))
    assert flat['p_good'] < 0.5 and flat['family'] == 'no_growth'
