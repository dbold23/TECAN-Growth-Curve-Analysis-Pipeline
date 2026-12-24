"""Model-free phase detection: the shapes a single Gompertz hides."""
import numpy as np
import pytest

from tecan_growth.phases import detect_phases, explainable_class

T = np.arange(0, 100.01, 0.25)


def gompertz(t, A, mu, lam):
    return A * np.exp(-np.exp(mu * np.e / A * (lam - t) + 1))


def noisy(y, sd=0.004, seed=0):
    return y + np.random.default_rng(seed).normal(0, sd, len(y))


def test_flat_well_is_no_growth():
    r = detect_phases(T, noisy(np.zeros_like(T)))
    assert r.shape_class == "no_growth"
    assert r.phases == []


def test_plain_gompertz_is_single():
    r = detect_phases(T, noisy(gompertz(T, 1.2, 0.2, 3)))
    assert r.shape_class == "single"
    assert r.scores["n_growth_phases"] == 1
    assert r.scores["phase1_gain"] == pytest.approx(1.2, rel=0.05)


def test_two_phases_with_larger_second_are_both_found():
    y = gompertz(T, 0.5, 0.15, 3) + gompertz(T, 1.0, 0.12, 20)
    r = detect_phases(T, noisy(y))
    assert r.shape_class == "multiphase"
    assert r.scores["phase2_gain"] > r.scores["phase1_gain"]
    assert 13 < r.scores["phase2_onset_h"] < 22


def test_decline_after_plateau():
    y = gompertz(T, 1.5, 0.25, 3) - 0.4 / (1 + np.exp(-(T - 60) / 2))
    r = detect_phases(T, noisy(y))
    assert r.shape_class == "single_decline"
    assert 50 < r.scores["decline_onset_h"] < 62
    assert r.scores["decline_frac"] == pytest.approx(0.27, abs=0.05)


def test_dip_then_recovery():
    y = (gompertz(T, 1.5, 0.25, 3) - 0.35 / (1 + np.exp(-(T - 25) / 2))
         + 0.3 / (1 + np.exp(-(T - 55) / 6)))
    r = detect_phases(T, noisy(y))
    assert r.shape_class == "dip_recover"


def test_single_spike_is_not_a_phase():
    y = noisy(gompertz(T, 1.2, 0.2, 3))
    y[200] += 0.5
    r = detect_phases(T, y)
    assert r.shape_class == "single"


def test_flags_optics_and_emulsion():
    y = gompertz(T, 0.5, 0.15, 3) + gompertz(T, 1.0, 0.12, 20)
    raw = y + 0.5     # pretend a high blank: the second phase starts above OD 1 raw
    r = detect_phases(T, noisy(y), raw_od=raw, medium="PERMETHRINANDLB")
    second = [p for p in r.phases if p.kind == "growth"][1]
    assert "above_linear_od" in second.flags
    assert "emulsion_medium" in second.flags
    assert explainable_class(r) == "single"
