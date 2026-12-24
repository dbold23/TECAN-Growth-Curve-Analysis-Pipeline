#!/usr/bin/env python3
"""
Validate plate-aware QC on the synthetic benchmark and on the real plates.

Synthetic part
--------------
The v2 benchmark scores five scenarios at 0 correct out of 122 because the
evidence is in wells the per-curve pipeline never sees. This script
regenerates exactly those curves (same generator, seed 42, same per-curve
seeds, so ``true_A`` matches ``ground_truth.csv``) and writes each one onto a
plate the way a lab plate arrives: raw sample wells (one per replicate the
generator made) on top of a blank level, plus blank wells.

* ``contaminated_blank``: the generator's replicate wells are the clean
  wells; the contamination lives in the blank, which rises by the scenario's
  ``|drift_od_per_h|`` per hour. Two layouts: ``single`` (the media's only
  blank grew, the hard case) and ``triplicate`` (one of three blanks grew).
* ``replicate_dropout``, ``replicate_outlier_high``: the generator's three
  wells, as written.
* ``contamination_offset``, ``diauxic_second_larger``: one well (the
  generator makes no replicates for them).

Control scenarios (expected GOOD and BAD, with and without replicates) go
through the same path, so false alarms are counted too.

Each plate is analysed twice: the plain pipeline on the same plate (what the
benchmark measured) and :func:`tecan_growth.plateqc.analyze_plate_qc`.

Real part
---------
All eleven plates from :func:`tecan_growth.catalog.load_catalog`, with and
without QC; every verdict QC changes is listed.

Usage::

    python scripts/10_validate_plate_qc.py                 # both parts
    python scripts/10_validate_plate_qc.py --synthetic-only
    python scripts/10_validate_plate_qc.py --real-only
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "synthetic_data" / "src"))
sys.path.insert(0, str(REPO / "synthetic_data"))

from tecan_growth.io import PlateRun  # noqa: E402
from tecan_growth.plate import PlateKey  # noqa: E402
from tecan_growth.plateqc import analyze_plate_qc  # noqa: E402
from tecan_growth.settings import AnalysisSettings  # noqa: E402

#: First-peak window, as the published v2 benchmark and the lab interface use it.
SETTINGS = AnalysisSettings.interactive_defaults()

TARGETS = ["contaminated_blank", "contamination_offset", "replicate_dropout",
           "replicate_outlier_high", "diauxic_second_larger"]
#: controls: (scenario, n) - GOOD and BAD, single-well and replicate scenarios
CONTROLS = [("standard", 15), ("fast_growth", 15), ("slow_growth", 15), ("pesticide_lb_typical", 15),
            ("high_baseline_good", 10), ("truncation_challenge", 15), ("slow_secondary_drift", 15),
            ("death_phase_moderate", 15), ("dip_and_recover", 10), ("high_noise", 15),
            ("flat_no_growth", 15), ("minimal_growth", 15), ("contamination", 15),
            ("evaporation_drift", 20), ("edge_well_evaporation", 24)]

BLANK_LEVEL = 0.10
BLANK_NOISE = 0.002
OUT_SYN = REPO / "synthetic_data" / "benchmark" / "plate_qc"
OUT_REAL = REPO / "results" / "tables" / "plate_qc"


def _well_names(n):
    return [f"{r}{c}" for c in range(1, 13) for r in "ABCDEFGH"][:n]


def plate_for_curve(curve, scenario, layout, rng, drift):
    """Raw PlateRun + PlateKey for one generated curve."""
    t = np.asarray(curve.time, float)
    n = len(t)
    if curve.replicates is not None and scenario != "contamination_offset":
        samples = [np.asarray(r, float) for r in curve.replicates]
    else:
        samples = [np.asarray(curve.od600, float)]
    if layout == "offset_restored":
        # The generator subtracts a blank that already contains initial_od
        # (data_generator.py, blank_sub = ... + initial_od + blank_offset), so
        # the offset this scenario exists for is removed from od600 before
        # anyone sees it. Put it back where the scenario describes it.
        samples = [x + float(curve.truth.get("initial_od") or 0.0) for x in samples]
    n_blanks = 1 if layout == "single" else 3
    blanks = [BLANK_LEVEL + rng.normal(0, BLANK_NOISE, n) for _ in range(n_blanks)]
    if scenario == "contaminated_blank":
        # the first blank carries the contamination the generator subtracted
        blanks[0] = blanks[0] + abs(drift) * (t - t[0])
    names = _well_names(n_blanks + len(samples))
    wells = {}
    rows = []
    for w, b in zip(names[:n_blanks], blanks):
        wells[w] = b
        rows.append({"Cell": w, "Media": "SYN", "Strain": "BLANK"})
    for w, s in zip(names[n_blanks:], samples):
        wells[w] = s + BLANK_LEVEL
        rows.append({"Cell": w, "Media": "SYN", "Strain": "CURVE"})
    df = pd.DataFrame(wells)
    df.index = np.arange(1, n + 1)
    run = PlateRun(time_h=t, wells=df, temperature_c=None)
    key = PlateKey.from_dataframe(pd.DataFrame(rows))
    run.key = key
    return run, key, [names[n_blanks + i] for i in range(len(samples))]


def run_synthetic(seed=42):
    from curve_scenarios import get_scenario
    from data_generator import SyntheticGrowthCurveGenerator

    gen = SyntheticGrowthCurveGenerator(seed=seed)
    gt = pd.read_csv(REPO / "synthetic_data" / "output" / "comprehensive_test" / "test_data" / "ground_truth.csv")
    jobs = [(s, get_scenario(s).n_default, True) for s in TARGETS] + [(s, n, False) for s, n in CONTROLS]
    rows = []
    rng = np.random.default_rng(seed)
    for scen, n, is_target in jobs:
        try:
            curves = gen.generate_from_scenario(scen, n_curves=n, seed=seed)
        except Exception as e:  # noqa: BLE001
            print(f"  {scen}: cannot generate ({e}); skipped")
            continue
        curves = [c for c in curves if not c.metadata.get("is_twin")]
        g_rows = gt[gt.scenario == scen]
        layouts = {"contaminated_blank": ["single", "triplicate"],
                   "contamination_offset": ["as_generated", "offset_restored"]}.get(scen, ["as_generated"])
        for layout in layouts:
            t0 = time.time()
            for i, c in enumerate(curves):
                drift = float(c.truth.get("drift_od_per_h") or 0.0)
                run, key, sample_wells = plate_for_curve(c, scen, layout, rng, drift)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res, rep = analyze_plate_qc(run, key, SETTINGS, plate_id=f"{scen}-{i}")
                r = res.table.iloc[0]
                exp = str(c.truth.get("expected_class") or get_scenario(scen).expected_class)
                rows.append({
                    "scenario": scen, "target": is_target, "layout": layout, "index": i,
                    "expected": exp, "n_sample_wells": len(sample_wells),
                    "true_A": c.truth.get("true_A"), "true_mu": c.truth.get("true_mu"),
                    "gt_true_A": float(g_rows.iloc[i].true_A) if i < len(g_rows) else np.nan,
                    "before": "GOOD" if r.is_good_before_qc else "BAD",
                    "after": "GOOD" if r.is_good else "BAD",
                    "qc_status": r.qc_status, "qc_reason": r.qc_reason,
                    "flags": ";".join(sorted(set(rep.flags[rep.flags.severity != "info"].check))),
                    "fit_A": r.gompertz_a, "fit_mu": r.gompertz_mu, "reason": r.classification_reason,
                })
            print(f"  {scen:28s} {layout:10s} {len(curves):3d} curves  {time.time() - t0:5.1f}s")
    return pd.DataFrame(rows)


def outcome_ok(r):
    """Did plate QC do the right thing with this curve?

    For a fault QC can repair, the right thing is to repair it, not to call
    the curve BAD: a contaminated blank is right when it was replaced and the
    fitted A is within 10 % of the truth (the clean wells' A); a dropout is
    right when the dead well was left out. Everything else is scored on the
    GOOD/BAD label as the benchmark does.
    """
    if r.scenario == "contaminated_blank":
        return bool(r.qc_status == "corrected" and pd.notna(r.fit_A) and abs(r.fit_A / r.true_A - 1) <= 0.10)
    if r.scenario == "replicate_dropout":
        return bool(r.qc_status == "corrected" and "replicate_dropout" in str(r["flags"]))
    return bool(r.after == r.expected)


def summarise(df):
    df = df.assign(ok=df.apply(outcome_ok, axis=1))
    out = []
    for (scen, layout), g in df.groupby(["scenario", "layout"], sort=False):
        exp = g.expected
        detected = (g.qc_status != "pass").mean()
        out.append({
            "scenario": scen, "layout": layout, "target": bool(g.target.iloc[0]), "n": len(g),
            "expected": "/".join(sorted(set(exp))),
            "correct_before": int((g.before == exp).sum()), "label_after": int((g.after == exp).sum()),
            "qc_outcome_ok": int(g.ok.sum()),
            "qc_flagged": int((g.qc_status != "pass").sum()), "qc_fail": int((g.qc_status == "fail").sum()),
            "qc_corrected": int((g.qc_status == "corrected").sum()), "flag_rate": round(float(detected), 3),
        })
    return pd.DataFrame(out)


def run_real():
    from tecan_growth.catalog import load_catalog
    rows = []
    for b in load_catalog():
        t0 = time.time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res, rep = analyze_plate_qc(b.run, b.key, SETTINGS, blank_map=b.blank_map, plate_id=b.plate_id)
        t = res.table.copy()
        t.insert(0, "plate_id", b.plate_id)
        rows.append(t)
        OUT_REAL.mkdir(parents=True, exist_ok=True)
        (OUT_REAL / f"{b.plate_id}_report.md").write_text(rep.to_markdown())
        rep.flags.assign(plate_id=b.plate_id).to_csv(OUT_REAL / f"{b.plate_id}_flags.csv", index=False)
        print(f"  {b.plate_id:12s} GOOD {int(t.is_good_before_qc.sum()):2d} -> {int(t.is_good.sum()):2d} "
              f"of {len(t):2d}   QC {rep.status:4s}  {time.time() - t0:5.1f}s")
    return pd.concat(rows, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic-only", action="store_true")
    ap.add_argument("--real-only", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--adaptive", action="store_true",
                    help="cross-validated window rule (config.yaml batch default; ~100x slower)")
    a = ap.parse_args()
    global SETTINGS
    if a.adaptive:
        SETTINGS = AnalysisSettings.from_config(use_adaptive=True)
    if not a.real_only:
        print("Synthetic scenarios on plates:")
        df = run_synthetic(a.seed)
        OUT_SYN.mkdir(parents=True, exist_ok=True)
        df.to_csv(OUT_SYN / "per_curve.csv", index=False)
        summ = summarise(df)
        summ.to_csv(OUT_SYN / "per_scenario.csv", index=False)
        tgt = summ[summ.target & ~summ.layout.isin(["triplicate", "as_generated"])
                   | (summ.target & summ.scenario.isin(["replicate_dropout", "replicate_outlier_high",
                                                        "diauxic_second_larger"]))]
        ctl = summ[~summ.target]
        headline = {"seed": a.seed, "window_rule": "adaptive" if a.adaptive else "first_peak",
                    "target_layouts": dict(zip(tgt.scenario, tgt.layout)),
                    "target_curves": int(tgt.n.sum()),
                    "target_correct_before": int(tgt.correct_before.sum()),
                    "target_qc_outcome_ok": int(tgt.qc_outcome_ok.sum()),
                    "control_curves": int(ctl.n.sum()),
                    "control_correct_before": int(ctl.correct_before.sum()),
                    "control_correct_after": int(ctl.label_after.sum()),
                    "control_flagged_warn_or_fail": int(ctl.qc_flagged.sum())}
        (OUT_SYN / "HEADLINE.json").write_text(json.dumps(headline, indent=2) + "\n")
        print(summ.to_string(index=False))
        print(json.dumps(headline, indent=2))
    if not a.synthetic_only:
        print("Real plates:")
        real = run_real()
        real.to_csv(OUT_REAL / "all_plates_results.csv", index=False)
        changed = real[real.is_good != real.is_good_before_qc]
        cols = ["plate_id", "curve_id", "is_good_before_qc", "is_good", "qc_status", "qc_reason"]
        changed[cols].to_csv(OUT_REAL / "verdict_changes.csv", index=False)
        print(changed[cols].to_string(index=False))


if __name__ == "__main__":
    main()
