"""Plate-aware QC: per-well features, each check on a constructed plate, and the real faults."""
import warnings

import numpy as np
import pandas as pd
import pytest

from tecan_growth.io import PlateRun
from tecan_growth.plate import PlateKey
from tecan_growth.plateqc import QCSettings, detect_phases, run_plate_qc, well_features

T = np.arange(0, 48, 0.25)


def gompertz(t, A, mu, lam):
    return A * np.exp(-np.exp(mu * np.e / A * (lam - t) + 1))


def make_plate(wells, key_rows, temp=None):
    df = pd.DataFrame(wells)
    df.index = np.arange(1, len(T) + 1)
    run = PlateRun(time_h=T, wells=df, temperature_c=temp)
    key = PlateKey.from_dataframe(pd.DataFrame(key_rows, columns=["Cell", "Media", "Strain"]))
    run.key = key
    return run, key


def noise(seed, sd=0.003):
    return np.random.default_rng(seed).normal(0, sd, len(T))


def base_plate(blank_grows=None, sample_curves=None):
    """3 LB blanks (A1-C1) and one strain in triplicate (A4-C4)."""
    wells, rows = {}, []
    for i, w in enumerate(["A1", "B1", "C1"]):
        b = 0.10 + noise(i)
        if blank_grows and w in blank_grows:
            b = b + gompertz(T, 1.0, 0.1, 10)
        wells[w] = b
        rows.append((w, "LB", "Blank"))
    curves = sample_curves or [gompertz(T, 1.0, 0.15, 4)] * 3
    for i, (w, c) in enumerate(zip(["A4", "B4", "C4"], curves)):
        wells[w] = 0.10 + c + noise(10 + i)
        rows.append((w, "LB", "S1"))
    return make_plate(wells, rows)


def test_well_features_columns():
    run, key = base_plate()
    f = well_features(run, key)
    assert {"well", "row", "col", "is_edge", "role", "baseline", "rise", "end_change", "t_half_h", "auc"} <= set(f.columns)
    assert f.set_index("well").loc["A4", "rise"] == pytest.approx(1.0, abs=0.05)
    assert f.set_index("well").loc["A1", "is_edge"] and not f.set_index("well").loc["B4", "is_edge"]


def test_clean_plate_passes():
    run, key = base_plate()
    r = run_plate_qc(run, key)
    assert r.conditions.qc_status.tolist() == ["pass"]
    assert r.flags_for(severity="warn").empty


def test_one_grown_blank_is_dropped():
    run, key = base_plate(blank_grows={"B1"})
    r = run_plate_qc(run, key)
    assert "blank_growth" in set(r.flags.check)
    assert r.blank_map["LB"] == ["A1", "C1"]
    assert r.conditions.qc_status.iloc[0] == "corrected"
    p = r.corrected_preprocess(run, key)
    _, od = p.curve("LB-S1")
    assert od.max() == pytest.approx(1.0, abs=0.05)


def test_all_blanks_grown_are_rebuilt():
    run, key = base_plate(blank_grows={"A1", "B1", "C1"})
    r = run_plate_qc(run, key)
    assert "LB" in r.blank_vectors and "blank_rebuilt" in set(r.flags.check)
    assert r.blank_vectors["LB"][0] == pytest.approx(0.10, abs=0.01)
    _, od = r.corrected_preprocess(run, key).curve("LB-S1")
    assert od.max() == pytest.approx(1.0, abs=0.05)


def test_dropout_well_is_excluded():
    g = gompertz(T, 1.0, 0.15, 4)
    run, key = base_plate(sample_curves=[g, g * 1.03, np.zeros_like(T)])
    r = run_plate_qc(run, key)
    assert r.exclude_wells == ["C4"]
    assert r.conditions.qc_status.iloc[0] == "corrected"


def test_lone_grower_fails():
    g = gompertz(T, 1.0, 0.15, 4)
    run, key = base_plate(sample_curves=[np.zeros_like(T), g, np.zeros_like(T)])
    r = run_plate_qc(run, key)
    assert r.conditions.qc_status.iloc[0] == "fail"
    assert "replicate_lone_grower" in set(r.flags.check)


def test_late_growth_in_two_wells_fails_rather_than_dropping_the_flat_one():
    late = gompertz(T, 1.0, 0.15, 33)
    run, key = base_plate(sample_curves=[np.zeros_like(T), late, late * 1.05])
    r = run_plate_qc(run, key)
    assert r.conditions.qc_status.iloc[0] == "fail" and not r.exclude_wells
    assert "replicate_late_growth" in set(r.flags.check)


def test_high_start_fails():
    g = gompertz(T, 1.0, 0.15, 4) + 0.2
    run, key = base_plate(sample_curves=[g, g, g])
    r = run_plate_qc(run, key)
    assert r.conditions.qc_status.iloc[0] == "fail"
    assert "high_start" in set(r.flags.check)


def test_temperature_excursion_flagged():
    run, key = base_plate()
    temp = np.full(len(T), 37.0)
    temp[100:120] = 40.0
    run.temperature_c = temp
    r = run_plate_qc(run, key)
    assert "temperature_unstable" in set(r.flags.check)
    assert r.plate["temperature"]["max_c"] == 40.0


def test_settling_mismatch_flagged():
    wells, rows = {}, []
    fall = -0.15 * (1 - np.exp(-T / 10))
    for i, w in enumerate(["A1", "B1", "C1"]):
        wells[w] = 0.45 + fall + noise(i)
        rows.append((w, "PERM", "Blank"))
    for i, w in enumerate(["A4", "B4", "C4"]):
        wells[w] = 0.45 + 0.3 * fall + noise(10 + i)
        rows.append((w, "PERM", "S1"))
    run, key = make_plate(wells, rows)
    r = run_plate_qc(run, key)
    assert "blank_settling_mismatch" in set(r.flags.check)
    assert "blanks_segregated" in set(r.flags.check)


def test_detect_second_phase_larger():
    y = gompertz(T, 0.5, 0.15, 3) + np.where(T > 20, gompertz(T - 20, 1.0, 0.25, 2), 0)
    ph = detect_phases(T, y, QCSettings())
    assert ph["second_larger"] and len(ph["phases"]) == 2
    assert 10 < ph["window_end_h"] < 22


def test_real_faults_are_caught():
    from tecan_growth.catalog import load_catalog
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bundles = {b.plate_id: b for b in load_catalog(groups=["G2", "G4", "G6"])}
    g2 = bundles["G2"]
    r = run_plate_qc(g2.run, g2.key)
    grown = set(r.flags[r.flags.check == "blank_growth"].target)
    assert {"B1", "A1"} <= grown                        # MALATHIONANDLB blank to OD 1.9, late LB blank
    assert r.blank_map["MALATHIONANDLB"] == ["B2", "B3"]
    g6 = bundles["G6-20181206"]
    r6 = run_plate_qc(g6.run, g6.key, blank_map=g6.blank_map)
    assert r6.blank_map["IMIDACLOPRIDANDLB"] == ["H4"]  # A5 and G4 grew
    g4 = bundles["G4"]
    r4 = run_plate_qc(g4.run, g4.key).conditions.set_index("curve_id")
    assert r4.loc["PERMETHRINANDLB-CISPERM1", "qc_status"] == "fail"
    assert r4.loc["PERMETHRINANDLB-CYPERM2", "qc_status"] == "fail"
