"""The second-phase yield: extra columns only, never a change to the fit."""
import numpy as np
import pytest

from tecan_growth.second_phase import (COLUMNS, ONE_PHASE, PLATEAU_NOT_REACHED, STILL_RISING,
                                       TWO_PHASES, _gompertz, second_phase)

T = np.arange(0, 100, 0.25)
FIRST = dict(a=1.2, mu=0.3, lam=2.0)


def _noisy(y, seed=0):
    return y + np.random.default_rng(seed).normal(0, 0.005, len(y))


def test_one_phase_curve_keeps_a_as_the_yield():
    od = _noisy(_gompertz(T, **FIRST))
    out = second_phase(T, od, FIRST["a"], FIRST["mu"], FIRST["lam"], cut_time=12.0)
    assert out["yield_status"] == ONE_PHASE
    assert out["second_phase_a"] == 0.0
    assert out["total_yield"] == FIRST["a"]


def test_two_phase_curve_recovers_the_total():
    od = _noisy(_gompertz(T, **FIRST) + _gompertz(T, 0.5, 0.02, 15.0))
    out = second_phase(T, od, FIRST["a"], FIRST["mu"], FIRST["lam"], cut_time=10.0)
    assert out["yield_status"] == TWO_PHASES
    assert out["second_phase_a"] == pytest.approx(0.5, abs=0.03)
    assert out["total_yield"] == pytest.approx(1.7, abs=0.03)
    assert out["total_yield"] == pytest.approx(out["od_reached"], rel=0.03)
    assert out["total_yield_r_squared"] > 0.99


def test_second_phase_still_rising_falls_back_to_the_od_reached():
    # the slow phase is nowhere near its plateau when the run ends
    od = _noisy(_gompertz(T, **FIRST) + _gompertz(T, 2.0, 0.008, 20.0))
    out = second_phase(T, od, FIRST["a"], FIRST["mu"], FIRST["lam"], cut_time=10.0)
    assert out["yield_status"] == STILL_RISING
    assert out["total_yield"] == out["od_reached"]
    assert out["total_yield"] <= od.max()


def test_a_beyond_the_data_is_flagged_not_extended():
    od = _noisy(_gompertz(T, 0.9, 0.008, 30.0))          # still climbing at 100 h
    out = second_phase(T, od, 0.9, 0.008, 30.0, cut_time=99.0)
    assert out["yield_status"] == PLATEAU_NOT_REACHED
    assert out["total_yield"] == out["od_reached"] < 0.9


def test_crash_after_the_peak_is_ignored():
    od = _gompertz(T, **FIRST) + _gompertz(T, 0.4, 0.03, 12.0)
    od = _noisy(np.where(T > 60, od - 0.01 * (T - 60), od))
    out = second_phase(T, od, FIRST["a"], FIRST["mu"], FIRST["lam"], cut_time=10.0)
    assert out["time_of_od_reached"] < 62
    assert out["total_yield"] == pytest.approx(out["od_reached"], rel=0.05)


def test_inputs_are_not_modified_and_missing_fits_return_blanks():
    od = _noisy(_gompertz(T, **FIRST) + _gompertz(T, 0.5, 0.02, 15.0))
    t_before, od_before = T.copy(), od.copy()
    second_phase(T, od, FIRST["a"], FIRST["mu"], FIRST["lam"], cut_time=10.0)
    assert np.array_equal(T, t_before) and np.array_equal(od, od_before)
    blank = second_phase(T, od, float("nan"), 0.3, 2.0, cut_time=10.0)
    assert list(blank) == COLUMNS and all(v is None for v in blank.values())
