"""Tests for the model-free paired pesticide-against-LB comparison."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tecan_growth.catalog import load_catalog
from tecan_growth.paired_effects import (
    MEASURES,
    PairedEffect,
    flag_grown_blanks,
    pesticide_display,
    plate_effects,
    well_metrics,
)


def logistic(t, a=1.0, mu=0.3, lag=5.0, start=0.0):
    return start + a / (1.0 + np.exp(-4 * mu / a * (t - lag - a / (2 * mu))))


class TestWellMetrics:
    def test_recovers_rate_lag_and_yield_of_a_clean_curve(self):
        t = np.arange(0, 48, 0.25)
        od = logistic(t, a=1.2, mu=0.25, lag=6.0)
        y, slope, lag, start, grew = well_metrics(t, od)
        assert grew
        assert y == pytest.approx(1.2, rel=0.05)
        assert slope == pytest.approx(0.25, rel=0.1)
        assert lag == pytest.approx(6.0, abs=1.0)
        assert start == pytest.approx(0.0, abs=0.02)

    def test_a_flat_well_is_not_a_grower(self):
        t = np.arange(0, 48, 0.25)
        rng = np.random.default_rng(0)
        od = 0.1 + rng.normal(0, 0.004, t.size)
        y, slope, lag, start, grew = well_metrics(t, od)
        assert not grew
        assert slope is None and lag is None

    def test_a_well_that_starts_high_is_not_credited_for_it(self):
        t = np.arange(0, 48, 0.25)
        low = well_metrics(t, logistic(t, a=1.0, start=0.0))
        high = well_metrics(t, logistic(t, a=1.0, start=0.4))
        assert low[0] == pytest.approx(high[0], rel=0.02)

    def test_slower_growth_gives_a_smaller_slope(self):
        t = np.arange(0, 72, 0.25)
        fast = well_metrics(t, logistic(t, mu=0.30))[1]
        slow = well_metrics(t, logistic(t, mu=0.15))[1]
        assert slow < fast
        assert slow / fast == pytest.approx(0.5, rel=0.15)


class TestPairedEffect:
    def _eff(self, control, treated):
        return PairedEffect("G", "P", "S", "max_slope_od_per_h", control, treated)

    def test_ratio_is_treated_over_control(self):
        assert self._eff([1.0, 1.0, 1.0], [0.5, 0.5, 0.5]).ratio == pytest.approx(0.5)

    def test_overlapping_replicates_are_not_separated(self):
        assert not self._eff([1.0, 0.6, 0.8], [0.9, 0.5, 0.7]).separated
        assert self._eff([1.0, 0.9, 0.95], [0.5, 0.4, 0.45]).separated

    def test_ratio_range_spans_every_pairing(self):
        lo, hi = self._eff([1.0, 2.0], [1.0, 2.0]).ratio_range
        assert (lo, hi) == pytest.approx((0.5, 2.0))


class TestGrownBlanks:
    def test_a_blank_far_above_its_siblings_is_flagged(self):
        blanks = pd.DataFrame(
            {
                "media": ["LB"] * 3,
                "well": ["A1", "A2", "A3"],
                "max_od": [1.9, 0.13, 0.14],
            }
        )
        assert flag_grown_blanks(blanks) == ["A1"]

    def test_blanks_that_track_each_other_are_all_kept(self):
        blanks = pd.DataFrame(
            {"media": ["LB"] * 3, "well": ["A1", "A2", "A3"], "max_od": [0.31, 0.35, 0.33]}
        )
        assert flag_grown_blanks(blanks) == []


def test_pesticide_display_merges_plate_spellings():
    assert pesticide_display("LAMBDACYHALOTHRIN") == pesticide_display("LambdaCyhalothrin")
    assert pesticide_display("Bifenthrin") == "Bifenthrin"


class TestOnTheRealPlates:
    @pytest.fixture(scope="class")
    @classmethod
    def plates(cls):
        return {b.plate_id: b for b in load_catalog()}

    def test_the_contaminated_group_2_blank_is_dropped(self, plates):
        _, _, blanks = plate_effects(plates["G2"])
        b1 = blanks[(blanks.well == "B1") & (blanks.media == "MALATHIONANDLB")].iloc[0]
        assert b1.max_od > 1.5
        assert not b1.used

    def test_every_2025_plate_yields_paired_cells(self, plates):
        for pid in ("G1", "G2", "G3", "G4"):
            _, effects, _ = plate_effects(plates[pid])
            assert set(effects.measure) == set(MEASURES)
            assert len(effects) % len(MEASURES) == 0

    def test_the_2022_and_2018_plates_have_no_lb_control_to_pair_against(self, plates):
        """The design, not a loading failure: those plates carry no plain-LB medium."""
        for pid, b in plates.items():
            if pid.startswith(("G5", "G6")):
                _, effects, _ = plate_effects(b)
                assert effects.empty

    def test_bifenthrin_slows_three_of_four_strains_by_measured_slope(self, plates):
        _, effects, _ = plate_effects(plates["G1"])
        rate = effects[
            (effects.measure == "max_slope_od_per_h") & (effects.pesticide == "Bifenthrin")
        ].set_index("strain")
        assert len(rate) == 4
        slowed = rate[rate.ratio < 1]
        assert set(slowed.index) == {"BIF2", "BIF9", "BiF7"}
        assert rate.loc["BIF6"].ratio > 1
        assert rate.ratio.min() > 0.5

    def test_the_permethrin_outliers_are_marked_as_single_well_events(self, plates):
        _, effects, _ = plate_effects(plates["G4"])
        odd = effects[effects.strain.isin(["CISPERM1", "CYPERM2"])]
        assert not odd.empty
        assert odd.mixed_growth.all()
        assert not odd.is_evidence.any()
