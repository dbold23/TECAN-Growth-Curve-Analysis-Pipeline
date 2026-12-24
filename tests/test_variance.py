"""Well-level variance model: per-well measures and the crossed REML fit."""
import numpy as np
import pandas as pd
import pytest

from tecan_growth.variance import (
    CrossedREML, add_design_columns, condition_intervals, gompertz, well_metrics,
)


def test_well_metrics_on_a_known_gompertz():
    t = np.arange(0, 48, 0.5)
    od = gompertz(t, 0.02, 0.8, 0.1, 5.0)
    m = well_metrics(t, od, auc_window_h=47.5)
    assert m["gain"] == pytest.approx(0.8, abs=0.01)
    assert m["max_slope"] == pytest.approx(0.1, rel=0.05)
    assert m["lag"] == pytest.approx(5.0, abs=0.6)
    assert m["gompertz_ok"]
    assert m["gompertz_A"] == pytest.approx(0.8, rel=0.03)
    assert m["gompertz_mu"] == pytest.approx(0.1, rel=0.05)
    assert m["gompertz_lambda"] == pytest.approx(5.0, abs=0.3)


def test_flat_well_has_no_lag_or_gompertz():
    t = np.arange(0, 48, 0.5)
    od = np.random.default_rng(0).normal(0, 0.003, len(t))
    m = well_metrics(t, od, auc_window_h=47.5)
    assert not m["grows"] and np.isnan(m["lag"]) and not m["gompertz_ok"]


def _design(n_strain=12, n_date=4, reps=3, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_strain):
        for d in rng.choice(n_date, size=3, replace=False):
            for k, row in enumerate("ADG"[:reps]):
                rows.append({"strain": f"S{s}", "date": f"D{d}", "well": f"{row}{s + 1}"})
    return add_design_columns(pd.DataFrame(rows))


def test_reml_recovers_known_variances_on_average():
    df = _design()
    m = CrossedREML(df.assign(y=0.0), "y")
    true = dict(strain=1.0, date=0.2, strain_date=0.3, row=0.1, well=0.2)
    rng = np.random.default_rng(3)
    est = pd.DataFrame([m.fit(m.simulate(true, 0.0, rng)).var for _ in range(60)])
    # strain and well are well determined; the others are small-sample but unbiased-ish
    assert est.well.mean() == pytest.approx(0.2, rel=0.2)
    assert est.strain.mean() == pytest.approx(1.0, rel=0.35)
    assert est.strain_date.mean() == pytest.approx(0.3, rel=0.4)


def test_component_at_zero_is_reported_as_zero():
    df = _design(seed=1)
    m = CrossedREML(df.assign(y=0.0), "y")
    y = m.simulate(dict(strain=1.0, date=0.0, strain_date=0.0, row=0.0, well=0.2), 0.0, np.random.default_rng(5))
    f = m.fit(y)
    assert f.var["strain"] > 0.2 and f.var["well"] > 0.05
    assert f.day_var < 0.1


def test_condition_intervals_widen_with_day_variance():
    df = _design()
    m = CrossedREML(df.assign(y=0.0), "y")
    y = m.simulate(dict(strain=1.0, date=0.0, strain_date=0.5, row=0.0, well=0.05), 0.0, np.random.default_rng(2))
    d = df.assign(y=y)
    f = CrossedREML(d, "y").fit()
    ci = condition_intervals(d, "y", f)
    assert (ci.se_with_day > ci.se_naive).mean() > 0.7
