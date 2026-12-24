#!/usr/bin/env python3
"""Design the next round of plates: sweeps, plate maps, and a report.

    python scripts/16_design_next_round.py --output results/next_round_design
    python scripts/16_design_next_round.py --quick          # fewer simulations
    python scripts/16_design_next_round.py --remeasure      # re-derive the measured bands

Everything here is simulation and plate arithmetic over the repository's own
noise models and the blank wells of the four 2025 plates.  The report states, in
a block of its own, which inputs are placeholders and which sibling analysis
replaces each.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tecan_growth.design import (  # noqa: E402
    DESIGN_ASSUMPTIONS,
    days_needed_for_day_comparison,
    dose_ladder,
    format_assumption_table,
    measure_blank_nuisance,
    power_dose_response,
    power_growth_detection,
    power_strain_difference,
)
from tecan_growth.design.layout import audit_existing_layouts, dose_series_plate, near_clone_plate  # noqa: E402

#: Strains worth putting on each pesticide's plate, named from the existing keys
#: and the review findings.  Edit freely; the lab knows its isolates best.
DEFAULT_STRAINS: Dict[str, List[str]] = {
    "permethrin": ["PERM4", "PERM7", "CISPERM1"],          # two growers, one non-grower
    "bifenthrin": ["BIF6", "BIF1"],
    "lambda_cyhalothrin": ["LCY01", "LCY2"],
    "imidacloprid": ["IMID2", "IMID8"],
    "malathion": ["MAL10", "MAL1"],
}


def sweep_dose_response(n_sims: int) -> pd.DataFrame:
    """Detection and IC50 recovery against doses, replicates and the centring guess.

    Three scenarios.  A strong effect (growth can be shut down) is the easy case
    and most designs pass it.  A partial effect (35 % at most, the size
    bifenthrin shows in LB) is the realistic one.  The same partial effect with
    the rungs on different plates shows what splitting a ladder across plates
    costs.
    """
    between_plate = float(DESIGN_ASSUMPTIONS.value("between_day_mu_cv"))
    scenarios = [
        ("strong effect, ladder on one plate", 1.0, 0.0),
        ("partial effect (35%), ladder on one plate", 0.35, 0.0),
        ("partial effect (35%), rungs on separate plates", 0.35, between_plate),
    ]
    rows = []
    for label, max_inh, plate_cv in scenarios:
        for true_ic50 in (0.5, 0.1, 3.0):      # guess right, 5x too low, 6x too high
            for n_doses in (4, 5, 7):
                for n_wells in (2, 3, 4):
                    ladder = dose_ladder("imidacloprid", n_doses=n_doses)
                    r = power_dose_response(ladder, n_wells=n_wells, ic50_multiple=true_ic50,
                                            max_inhibition=max_inh, plate_effect_cv=plate_cv,
                                            n_sims=n_sims, seed=n_doses * 10 + n_wells)
                    rec = r.extra["ic50_recovery"]
                    rows.append({
                        "scenario": label,
                        "true_ic50_x_current": true_ic50,
                        "n_doses": n_doses, "wells_per_dose": n_wells,
                        "detects_inhibition": r.power,
                        "false_positive_rate": r.false_positive_rate,
                        "ic50_within_2x": rec.get("within_2x_of_truth", np.nan),
                        "ic50_inside_ladder": rec.get("inside_ladder"),
                    })
    return pd.DataFrame(rows)


def sweep_growth_detection(n_sims: int) -> pd.DataFrame:
    rows = []
    for media_cls in ("emulsion", "aqueous"):
        for pre in (0, 24, 48):
            for n_wells in (3, 6):
                r = power_growth_detection(0.15, n_wells=n_wells, n_blanks=6,
                                           media_class_name=media_cls,
                                           pre_settle_h=pre, n_sims=n_sims,
                                           seed=100 + pre + n_wells)
                rows.append({"media": media_cls, "pre_settle_h": pre,
                             "wells": n_wells, "blanks": 6, "true_rise_od": 0.15,
                             "power": r.power, "false_positive_rate": r.false_positive_rate})
    return pd.DataFrame(rows)


def sweep_days(n_sims: int) -> pd.DataFrame:
    """Repeat days needed, at the measured day-to-day spread and at the conservative one.

    0.15 is the PR #9 point estimate on 2022 LB, 0.35 the top of its interval
    and this module's default; 0.25 sits between.
    """
    rows = []
    for day_cv in (0.15, 0.25, 0.35):
        aset = DESIGN_ASSUMPTIONS.replace("between_day_mu_cv", day_cv,
                                          source="sensitivity sweep, not a measurement")
        for ratio in (1.5, 2.0, 3.0):
            res = days_needed_for_day_comparison(ratio, n_sims=n_sims, assumptions=aset)
            rows.append({"between_day_cv": day_cv, "true_ratio": ratio,
                         "days_per_arm_needed": res["n_days_per_arm"],
                         "reached_within_10": res["reached"]})
    return pd.DataFrame(rows)


def sweep_near_clones(n_sims: int) -> pd.DataFrame:
    """Power of the one-plate near-clone design, by dates, at 2025-like and 2022-like noise."""
    rows = []
    noise = (("2025-like plate (well CV 0.10)", None, 0.0),
             ("2022-like plate (well CV 0.38, row 0.23)", 0.38, 0.23))
    for label, wcv, rcv in noise:
        for target in ("outlier_lineage", "one_clone"):
            for ratio in (1.25, 1.5, 2.0):
                for n_days in (3, 4, 5, 6):
                    r = power_strain_difference(n_days=n_days, true_ratio=ratio, target=target,
                                                well_cv=wcv, row_cv=rcv, n_sims=n_sims,
                                                seed=31 + n_days)
                    rows.append({"noise": label, "tests": target, "true_ratio": ratio,
                                 "dates": n_days, "power": r.power,
                                 "false_positive_rate": r.false_positive_rate})
    return pd.DataFrame(rows)


def sweep_near_clone_sensitivity(n_sims: int) -> pd.DataFrame:
    """Near-clone power as the strain-by-day spread runs from the point estimate to the interval top."""
    rows = []
    for sbd in (0.0, 0.15, 0.25, 0.33):
        aset = DESIGN_ASSUMPTIONS.replace("strain_by_day_mu_cv", sbd,
                                          source="sensitivity sweep, not a measurement")
        for target in ("outlier_lineage", "one_clone"):
            for n_days in (3, 4, 5, 6):
                r = power_strain_difference(n_days=n_days, true_ratio=1.5, target=target,
                                            n_sims=n_sims, assumptions=aset, seed=51 + n_days)
                rows.append({"strain_by_day_cv": sbd, "tests": target, "dates": n_days,
                             "power": r.power, "false_positive_rate": r.false_positive_rate})
    return pd.DataFrame(rows)


def md(df: pd.DataFrame) -> str:
    out = df.copy()
    for c in out.columns:
        if out[c].dtype.kind == "f":
            out[c] = out[c].map(lambda v: f"{v:.2f}")
    head = "| " + " | ".join(out.columns) + " |"
    sep = "|" + "|".join("---" for _ in out.columns) + "|"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in out.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output", type=Path, default=ROOT / "results" / "next_round_design")
    ap.add_argument("--quick", action="store_true", help="fewer simulations (a minute, noisier)")
    ap.add_argument("--remeasure", action="store_true",
                    help="re-derive the measured blank bands from data/raw and check them")
    args = ap.parse_args()
    n_sims = 60 if args.quick else 250
    out = args.output
    (out / "plates").mkdir(parents=True, exist_ok=True)

    if args.remeasure:
        got = measure_blank_nuisance().as_assumption_values()
        bad = [k for k, v in got.items() if DESIGN_ASSUMPTIONS.value(k) != v]
        for k, v in got.items():
            print(f"{k:34s} measured {v}   recorded {DESIGN_ASSUMPTIONS.value(k)}")
        if bad:
            print("MISMATCH:", bad)
            return 1
        print("recorded measured assumptions match data/raw")

    audit = audit_existing_layouts()
    dose = sweep_dose_response(n_sims)
    growth = sweep_growth_detection(n_sims)
    days = sweep_days(n_sims)
    clones = sweep_near_clones(n_sims)
    clone_sens = sweep_near_clone_sensitivity(n_sims)
    nc_plate = near_clone_plate([f"MAL{i}" for i in range(1, 9)])
    nc_plate.write(out / "plates")
    print(f"{nc_plate.name}: {nc_plate.n_wells_used} wells")

    plan_rows = []
    for pest, strains in DEFAULT_STRAINS.items():
        ps, ladder = dose_series_plate(pest, strains, n_doses=5, n_wells=3, n_blanks=6)
        ps.write(out / "plates")
        for p in ps.plates:
            print(f"{p.name}: {p.n_wells_used} wells, {p.constraint_report['conditions_fully_spread']}"
                  f"/{len(p.conditions)} conditions fully spread")
        plan_rows.append({"pesticide": pest, "plates": ps.n_plates, "wells": ps.n_wells_used,
                          "doses_x_current": " ".join(f"{m:g}" for m in ladder.multiples),
                          "ladder_capped": ladder.truncated})
    plan = pd.DataFrame(plan_rows)

    for name, df in (("existing_layout_audit", audit), ("dose_response_sweep", dose),
                     ("growth_detection_sweep", growth), ("repeat_days", days), ("near_clone_power", clones), ("near_clone_sensitivity", clone_sens),
                     ("plate_plan", plan)):
        df.to_csv(out / f"{name}.csv", index=False)

    lines = [
        "# Next-round plate design",
        "",
        "Simulation and plate arithmetic only. Generated by `scripts/16_design_next_round.py`.",
        f"Monte Carlo size: {n_sims} simulated experiments per cell.",
        "",
        "## Placeholders: read this first",
        "",
        "The figures below are conditional on inputs nobody has measured yet. "
        "Each is replaced by a named piece of work.",
        "",
        format_assumption_table(),
        "## What the current layouts are missing",
        "",
        md(audit),
        "",
        "No plate has a solvent-only control, none has a glucose-alone control, and every "
        "medium sits in a block of 2-3 rows, so a row gradient moves a medium and its blank together.",
        "",
        "## Plates to run",
        "",
        md(plan),
        "",
        "Plate maps and `Cell,Media,Strain` keys are in `plates/`.",
        "",
        "## Dose response: doses and replicates",
        "",
        "True IC50 of 0.1x and 3.0x the current dose show what happens when the centring guess "
        "is wrong; `ic50_inside_ladder` False means the ladder does not bracket it.",
        "",
        md(dose),
        "",
        "## Detecting growth on pesticide alone (0.15 OD true rise)",
        "",
        md(growth),
        "",
        "## Repeat days for a reproducibility comparison",
        "",
        md(days),
        "",
        "## Near-clone comparison: Mal1 to Mal8 on one plate, repeated on several dates",
        "",
        "`NEXT_MALATHION_NEARCLONES` in `plates/`. Mal2 is a different lineage; the other seven "
        "are near-identical. Power rests on the stated assumption `strain_by_day_mu_cv`.",
        "",
        md(clones),
        "",
        "Sensitivity to the strain-by-day spread (1.5x difference, 2025-like plate). PR #9's point "
        "estimate is 0.15 with an interval of 0-0.32, and with three dates the data cannot "
        "separate it from zero:",
        "",
        md(clone_sens),
        "",
    ]
    (out / "REPORT.md").write_text("\n".join(lines))
    print(f"wrote {out / 'REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
