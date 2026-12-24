import numpy as np
import pandas as pd
import pytest

from tecan_growth import lowbiomass as lb

T = np.arange(0, 96, 0.25)


def settling(t, drop=0.25, tau=6.0, base=0.25):
    return base + drop * np.exp(-t / tau)


def test_antitonic_is_nonincreasing_and_exact_on_monotone_input():
    y = settling(T)
    assert np.allclose(lb.antitonic(y), y)
    z = lb.antitonic(y + np.where(T > 50, 0.2, 0.0))
    assert np.all(np.diff(z) <= 1e-12)


def test_settling_alone_is_not_growth():
    rng = np.random.default_rng(1)
    od = settling(T) + rng.normal(0, 0.003, len(T))
    assert lb.fit_well(T, od).gain < 0.03


def test_known_growth_on_a_settling_emulsion_is_recovered():
    rng = np.random.default_rng(2)
    od = settling(T) + lb.gompertz(T, 0.15, 12.0, 0.01) + rng.normal(0, 0.003, len(T))
    gain = lb.fit_well(T, od).gain
    # The fit never over-reports, and it clearly detects growth, but growth that
    # overlaps the falling baseline is partly absorbed by it (0.15 in, ~0.09 out
    # here). The spike-in calibration in lowbiomass.calibrate_gain exists for this.
    assert 0.06 < gain <= 0.16


def test_gain_is_realised_growth_not_the_asymptote():
    # A slow terminal drift fits a huge far-future Gompertz; the statistic must stay small.
    od = 0.2 + 0.00015 * T
    fit = lb.fit_well(T, od)
    assert fit.gain < 0.04


def test_blank_rise_flags_a_contaminated_blank():
    clean = settling(T)
    bad = clean + lb.gompertz(T, 1.5, 20.0, 0.05)
    assert lb.blank_rise_from_minimum(clean) < lb.CONTAMINATED_BLANK_RISE
    assert lb.blank_rise_from_minimum(bad) > lb.CONTAMINATED_BLANK_RISE


def test_benjamini_hochberg_matches_hand_values():
    q = lb.benjamini_hochberg([0.01, 0.04, 0.03, np.nan])
    assert np.allclose(q[:3], [0.03, 0.04, 0.04]) and np.isnan(q[3])


def _rows(plate, strain, role, media, gains):
    return [dict(plate_id=plate, strain=strain, role=role, media=media, gain=g) for g in gains]


def test_strain_calls_requires_water_control_and_margin():
    pw = pd.DataFrame(
        _rows("P", "A", "pesticide", "X", [0.12, 0.13, 0.11]) + _rows("P", "A", "water", "H2O", [0.01, 0.02, 0.01])
        + _rows("P", "B", "pesticide", "X", [0.12, 0.13, 0.11]) + _rows("P", "B", "water", "H2O", [0.11, 0.10, 0.12])
        + _rows("P", "C", "pesticide", "X", [0.005, 0.004, 0.006]) + _rows("P", "C", "water", "H2O", [0.0, 0.0, 0.0])
        + _rows("Q", "D", "pesticide", "X", [0.2, 0.2, 0.2])  # no water on this plate
    )
    calls = lb.strain_calls(pw, threshold=0.04).set_index("strain")
    assert calls.loc["A", "call"] == "grows"
    assert calls.loc["B", "call"] == "equivocal"      # grows as much in water
    assert calls.loc["C", "call"] == "no growth"
    assert calls.loc["D", "call"] == "equivocal" and calls.loc["D", "water_n"] == 0


def test_detection_limit_reads_first_amplitude_at_target():
    sp = pd.DataFrame({
        "shape": ["s"] * 6, "amplitude_true": [0.05, 0.05, 0.1, 0.1, 0.2, 0.2],
        "gain": [0.01, 0.05, 0.06, 0.07, 0.15, 0.16],
    })
    out = lb.detection_limit(sp, threshold=0.04, target=1.0)
    assert out.loc[0, "lod"] == 0.1
