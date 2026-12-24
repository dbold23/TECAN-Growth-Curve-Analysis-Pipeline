"""The plate catalog: every committed plate run loads, per run date, with the right blanks."""
import warnings

import numpy as np
import pytest

from tecan_growth.catalog import blank_pesticide, load_catalog, strain_id


@pytest.fixture(scope="module")
def bundles():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {b.plate_id: b for b in load_catalog()}


def test_eleven_runs_828_keyed_wells(bundles):
    assert len(bundles) == 11
    assert sum(b.summary()["n_wells"] for b in bundles.values()) == 828
    assert sorted(k for k in bundles if k.startswith("G5")) == [
        "G5-20220724", "G5-20220727", "G5-20220730", "G5-20220805", "G5-20220808"]
    assert sorted(k for k in bundles if k.startswith("G6")) == ["G6-20181206", "G6-20181214"]


def test_stacked_runs_are_split_and_in_hours(bundles):
    g5 = bundles["G5-20220808"].run
    assert g5.n_cycles == 96 and abs(g5.duration_h - 47.5) < 0.01
    assert g5.temperature_c is not None and 35 < np.nanmean(g5.temperature_c) < 37
    g6 = bundles["G6-20181214"].run
    assert g6.temperature_c is None
    assert abs(g6.duration_h - 95.5) < 0.01          # the trailing all-NaN rows of the shorter run are gone
    assert not g6.wells.isna().all(axis=0).any()


def test_names_and_codes(bundles):
    assert strain_id("Mal 4 ") == "MAL4" and strain_id("Imid 1Y") == "IMID1Y"
    assert strain_id("Blank Mal") is None and strain_id("Mal Blank") is None
    assert blank_pesticide("Diaz Blank") == "DIAZINON" and blank_pesticide("Blank") is True
    t = bundles["G5-20220730"].key.table
    lb = t[(t.media_code == "LB") & ~t.is_blank]
    assert set(lb.media) == {"IMIDACLOPRIDANDLB", "DIAZINONANDLB", "MALATHIONANDLB"}


def test_blank_map(bundles):
    b = bundles["G5-20220730"]
    # one plain 'Blank' in LB serves every pesticide in LB on that date
    assert b.blank_map["MALATHIONANDLB"] == ["A1"] == b.blank_map["DIAZINONANDLB"]
    # diazinon in P has no blank of its own: falls back to the P blanks, with a note
    assert b.blank_map["DIAZINON"] == ["C1", "G1"]
    assert any("DIAZINON" in n for n in b.notes)
    p = b.preprocess()
    assert set(p.conditions.blank_source) == {"mapped"}


def test_repeat_dates_stay_separate(bundles):
    """IMID2 in IMIDACLOPRID appears on several dates; each date keeps its own condition."""
    dates = [pid for pid, b in bundles.items() if pid.startswith("G5")
             and "IMIDACLOPRID-IMID2" in set(b.preprocess().conditions.curve_id)]
    assert len(dates) >= 3


def test_lb_plain_option():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b = load_catalog(groups=["G5"], lb_means="LB")[2]
    assert "LB" in b.key.media_names and b.blank_map["LB"] == ["A1"]
