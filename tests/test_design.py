"""Tests for tecan_growth.design: assumptions, nuisance, ladders, layouts, power."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tecan_growth import PlateKey
from tecan_growth.design import (
    DESIGN_ASSUMPTIONS,
    Assumption,
    dose_ladder,
    hill_response,
    measure_blank_nuisance,
    media_class,
    power_day_comparison,
    power_dose_response,
    power_growth_detection,
)
from tecan_growth.design.layout import (
    Condition,
    audit_existing_layouts,
    build_plate,
    dose_series_plate,
)
from tecan_growth.design.nuisance import SettlingBlankModel


# -- assumptions --------------------------------------------------------------

def test_placeholder_must_name_what_replaces_it():
    with pytest.raises(ValueError):
        Assumption(key="x", value=1, units="", status="placeholder", summary="s")


def test_measured_must_name_its_source():
    with pytest.raises(ValueError):
        Assumption(key="x", value=1, units="", status="measured", summary="s")


def test_detection_limit_and_between_day_variance_are_placeholders():
    keys = {a.key for a in DESIGN_ASSUMPTIONS.placeholders()}
    assert {"detection_limit_od", "between_day_mu_cv"} <= keys


def test_replace_promotes_placeholder_to_measured():
    promoted = DESIGN_ASSUMPTIONS.replace("detection_limit_od", 0.05, source="proposal 1")
    assert "detection_limit_od" not in {a.key for a in promoted.placeholders()}
    assert promoted.value("detection_limit_od") == 0.05


# -- nuisance -----------------------------------------------------------------

def test_media_class():
    assert media_class("PERMETHRIN") == "emulsion"
    assert media_class("PermethrinANDLB") == "emulsion_rich"
    assert media_class("MALATHION") == "aqueous"


def test_measured_assumptions_match_raw_plates():
    got = measure_blank_nuisance().as_assumption_values()
    for key, value in got.items():
        assert DESIGN_ASSUMPTIONS.value(key) == value, key


def test_contaminated_blank_is_excluded():
    n = measure_blank_nuisance()
    assert {(e["group"], e["well"]) for e in n.excluded} == {("Group2", "B1")}
    assert not ((n.wells["group"] == "Group2") & (n.wells["well"] == "B1")).any()


def test_calibrated_model_reproduces_measured_net_sd():
    t = np.arange(0, 96.01, 0.25)
    m = SettlingBlankModel.for_media_class("emulsion", duration_h=96.0)
    rng = np.random.default_rng(0)
    sds = []
    for _ in range(300):
        w = m.sample_wells(t, 3, rng)
        sds.append((w[:, -5:].mean(1) - w[:, :5].mean(1)).std(ddof=1))
    assert 0.018 < np.median(sds) < 0.036


def test_pre_settling_shrinks_amplitude():
    m = SettlingBlankModel()
    assert m.after_pre_settling(24).amp_od[1] < m.amp_od[1]


# -- ladders ------------------------------------------------------------------

def test_ladder_has_at_least_five_doses_and_is_geometric():
    lad = dose_ladder("imidacloprid")
    assert lad.n_doses >= 5
    ratios = np.array(lad.multiples[1:]) / np.array(lad.multiples[:-1])
    assert np.allclose(ratios, ratios[0], rtol=1e-2)


def test_pyrethroid_ladder_is_capped_and_says_so():
    lad = dose_ladder("permethrin")
    assert lad.truncated and lad.multiples[-1] <= 4.0 and lad.note
    assert not dose_ladder("malathion").truncated


def test_hill_response_zero_dose_is_baseline_and_halves_at_ic50():
    r = hill_response(np.array([0.0, 0.5]), ic50_multiple=0.5)
    assert r[0] == 1.0 and r[1] == pytest.approx(0.5)


# -- layouts ------------------------------------------------------------------

def test_dose_plate_has_the_controls_the_review_asked_for():
    ps, ladder = dose_series_plate("imidacloprid", ["IMID2"])
    plate = ps.plates[0]
    roles = {c.role for c in plate.conditions}
    assert {"solvent_control", "carbon_control", "water_control", "blank"} <= roles
    assert plate.n_wells_used <= 96
    assert ladder.n_doses >= 5


def test_whole_ladder_is_on_every_plate():
    ps, ladder = dose_series_plate("permethrin", ["PERM4", "PERM7"])
    assert ps.n_plates == 2
    for plate in ps.plates:
        doses = {c.dose_multiple for c in plate.conditions
                 if c.role == "test" and c.dose_multiple}
        assert doses == set(ladder.multiples)


def test_too_many_strains_for_one_plate_raises_with_levers():
    with pytest.raises(ValueError, match="strains_per_plate"):
        dose_series_plate("permethrin", ["A", "B"], strains_per_plate=2)


def test_assignment_is_one_condition_per_well_and_counts_match():
    conds = [Condition("LB", "S1", 3), Condition("LB", "BLANK", 4, role="blank"),
             Condition("H2O", "S1", 3, role="water_control")]
    plate = build_plate("T", conds, seed=1)
    assert plate.n_wells_used == 10 and len(set(plate.assignment)) == 10
    for c in conds:
        assert sum(1 for v in plate.assignment.values() if v is c) == c.n_wells


def test_randomisation_is_seeded_and_seed_changes_layout():
    conds = [Condition("LB", f"S{i}", 3) for i in range(8)]
    a = build_plate("T", conds, seed=5).to_map_frame()
    b = build_plate("T", conds, seed=5).to_map_frame()
    c = build_plate("T", conds, seed=6).to_map_frame()
    pd.testing.assert_frame_equal(a, b)
    assert not a["Strain"].equals(c["Strain"])


def test_replicates_spread_across_rows_when_room():
    conds = [Condition("LB", f"S{i}", 3) for i in range(10)]
    plate = build_plate("T", conds, seed=3)
    assert plate.constraint_report["conditions_fully_spread"] >= 8


def test_overfull_plate_raises():
    with pytest.raises(ValueError):
        build_plate("T", [Condition("LB", "S", 97)])


def test_key_round_trips_through_platekey(tmp_path):
    ps, _ = dose_series_plate("malathion", ["MAL10"])
    paths = ps.write(tmp_path)
    key = PlateKey.from_csv(paths["key"][0])
    assert len(key.wells) == ps.plates[0].n_wells_used
    assert key.blank_wells()


def test_audit_finds_no_solvent_or_glucose_control_on_any_existing_plate():
    a = audit_existing_layouts()
    assert len(a) == 4
    assert not a["solvent_control"].any() and not a["glucose_alone"].any()


# -- power --------------------------------------------------------------------

def test_growth_detection_null_arm_stays_near_nominal():
    r = power_growth_detection(0.15, n_wells=3, n_blanks=6, n_sims=120, seed=1)
    assert r.false_positive_rate <= 0.12


def test_pre_settling_helps_on_emulsions():
    base = power_growth_detection(0.15, n_wells=3, n_blanks=6, n_sims=200, seed=2)
    held = power_growth_detection(0.15, n_wells=3, n_blanks=6, pre_settle_h=48,
                                  n_sims=200, seed=2)
    assert held.power > base.power


def test_ladder_split_across_plates_inflates_false_positives():
    lad = dose_ladder("imidacloprid")
    one = power_dose_response(lad, max_inhibition=0.35, n_sims=120, seed=4)
    split = power_dose_response(lad, max_inhibition=0.35, plate_effect_cv=0.35,
                                n_sims=120, seed=4)
    assert split.false_positive_rate > one.false_positive_rate + 0.05


def test_one_day_per_arm_cannot_detect_anything():
    r = power_day_comparison(n_days_per_arm=1, true_arm_ratio=3.0, n_sims=50)
    assert r.power == 0.0


def test_results_carry_their_placeholders():
    r = power_growth_detection(0.15, n_sims=20)
    assert "detection_limit_od" in r.placeholders_used


# -- blanks interleaved, not confined to columns 1-3 --------------------------

def test_blanks_are_interleaved_with_samples_not_kept_in_their_own_columns():
    ps, _ = dose_series_plate("permethrin", ["PERM4", "PERM7"])
    for plate in ps.plates:
        rep = plate.constraint_report
        assert rep["blank_columns_used"] >= 9
        # 3 of 12 columns would be 0.25 under random placement; the existing
        # layouts put all of every blank in columns 1-3 (1.0).
        assert rep["blank_fraction_in_cols_1_3"] < 0.45


def test_split_fit_limit_is_measured_and_blank_paired_limit_stays_a_placeholder():
    assert DESIGN_ASSUMPTIONS["detection_limit_split_fit_od"].status == "measured"
    assert DESIGN_ASSUMPTIONS["detection_limit_od"].is_placeholder


# -- near-clone design --------------------------------------------------------

def test_near_clone_plate_carries_all_eight_strains_on_one_plate():
    from tecan_growth.design.layout import near_clone_plate
    plate = near_clone_plate([f"MAL{i}" for i in range(1, 9)])
    strains = {c.strain for c in plate.conditions if c.role != "blank"}
    assert strains == {f"MAL{i}" for i in range(1, 9)}
    assert plate.n_wells_used <= 96
    assert plate.constraint_report["blank_columns_used"] >= 9


def test_near_clone_overfull_plate_raises():
    from tecan_growth.design.layout import near_clone_plate
    with pytest.raises(ValueError):
        near_clone_plate([f"S{i}" for i in range(12)])


def test_more_dates_raise_near_clone_power_and_null_stays_controlled():
    from tecan_growth.design import power_strain_difference
    few = power_strain_difference(n_days=3, true_ratio=1.5, n_sims=300, seed=1)
    many = power_strain_difference(n_days=5, true_ratio=1.5, n_sims=300, seed=1)
    assert many.power > few.power
    assert many.false_positive_rate <= 0.10


def test_one_clone_search_is_harder_than_a_named_outlier():
    from tecan_growth.design import power_strain_difference
    named = power_strain_difference(n_days=4, true_ratio=1.5, target="outlier_lineage",
                                    n_sims=300, seed=2)
    blind = power_strain_difference(n_days=4, true_ratio=1.5, target="one_clone",
                                    n_sims=300, seed=2)
    assert blind.power < named.power
