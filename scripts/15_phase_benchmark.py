#!/usr/bin/env python3
"""
Score the model-free phase detector on the committed synthetic suite.

Every synthetic curve has a known shape. This script runs
:func:`tecan_growth.phases.detect_phases` on all of them and asks four
questions:

* Two-phase curves (``truncation_challenge``, ``diauxic_second_larger``):
  are both phases found, where does the second one start, and is the first
  phase's OD gain close to the true first-phase amplitude?
* Decline curves (death, lysis, crash, dip-and-recover): is the decline
  found, and when does it start?
* Slow secondary creep (``slow_secondary_drift``): is the creep found?
* Plain single-phase growers: how often does the detector invent a second
  phase or a decline (false positives)?

Usage::

    python scripts/15_phase_benchmark.py [--out results/phase_atlas/benchmark]

    # held-out check on a fresh suite (the detector was tuned on seed 42)
    python synthetic_data/scripts/generate_comprehensive.py -o /tmp/heldout --seed 2027
    python scripts/15_phase_benchmark.py --suite /tmp/heldout/test_data --out results/phase_atlas/benchmark_seed2027
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tecan_growth.phases import PhaseSettings, detect_phases  # noqa: E402

SUITE = ROOT / "synthetic_data" / "output" / "comprehensive_test" / "test_data"

TWO_PHASE = {"truncation_challenge", "diauxic_second_larger"}
DECLINE = {"death_phase_moderate", "death_phase_severe", "death_phase_extreme",
           "partial_lysis", "sudden_crash", "dip_and_recover"}
CREEP = {"slow_secondary_drift"}
NO_GROWTH = {"all_zero", "flat_no_growth", "haldane_total_inhibition"}
#: Single-phase growers with no second phase, decline or drift by construction.
SINGLE = {"standard", "very_clean", "fast_growth", "slow_growth", "short_lag", "long_lag",
          "high_A", "low_A", "logistic_generated", "baranyi_generated", "richards_asymmetric",
          "high_noise", "noise_ladder_1", "noise_ladder_2", "dense_data", "sparse_data",
          "borderline_r2_good", "borderline_r2_bad", "borderline_noise", "borderline_delta_od",
          "high_autocorr_good", "high_baseline_good", "long_experiment", "short_experiment",
          "run_24h_plateaued", "run_ends_at_plateau_edge", "pesticide_lb_typical",
          "haldane_mild_inhibition", "haldane_strong_inhibition", "bubble_spike",
          "outlier_contaminated"}


def load_suite(suite: Path = SUITE):
    truth = pd.read_csv(suite / "ground_truth.csv")
    curves = {}
    for f in sorted((suite / "DATA").glob("*_DATA.csv")):
        df = pd.read_csv(f)
        t = df["TIME[H]"].to_numpy()
        for c in df.columns:
            m = re.search(r"(CURVE\d+)_blanked$", c)
            if m:
                curves[m.group(1)] = (t, df[c].to_numpy())
    return truth, curves


def run(settings: PhaseSettings, truth: pd.DataFrame, curves) -> pd.DataFrame:
    rows = []
    for _, g in truth.iterrows():
        if g.strain_name not in curves:
            continue
        t, y = curves[g.strain_name]
        res = detect_phases(t, y, settings=settings)
        s = res.scores
        rows.append({
            "curve": g.strain_name, "scenario": g.scenario, "class": res.shape_class,
            "tags": ";".join(res.tags), "true_A": g.true_A,
            "t_second_start": g.t_second_start, "t_death": g.t_death,
            "phase1_gain": s.get("phase1_gain", np.nan),
            "phase2_onset_h": s.get("phase2_onset_h", np.nan),
            "phase2_gain": s.get("phase2_gain", np.nan),
            "decline_onset_h": s.get("decline_onset_h", np.nan),
            "decline_frac": s.get("decline_frac", np.nan),
            "n_growth_phases": s.get("n_growth_phases", 0),
        })
    return pd.DataFrame(rows)


def score(per: pd.DataFrame) -> dict:
    tagged = lambda df, tag: df.tags.str.contains(tag)
    out = {}
    tp = per[per.scenario.isin(TWO_PHASE)]
    out["two_phase_found"] = f"{int(tagged(tp, 'multiphase').sum())}/{len(tp)}"
    for sc in sorted(TWO_PHASE):
        d = tp[tp.scenario == sc]
        hit = d[tagged(d, "multiphase")]
        out[f"{sc}_found"] = f"{len(hit)}/{len(d)}"
        out[f"{sc}_onset_abs_err_h_median"] = round(float((hit.phase2_onset_h - hit.t_second_start).abs().median()), 2) if len(hit) else None
        out[f"{sc}_phase1_gain_relerr_median"] = round(float(((hit.phase1_gain - hit.true_A) / hit.true_A).abs().median()), 3) if len(hit) else None
    dc = per[per.scenario.isin(DECLINE)]
    out["decline_found"] = f"{int(tagged(dc, 'decline').sum())}/{len(dc)}"
    for sc in sorted(DECLINE):
        d = dc[dc.scenario == sc]
        hit = d[tagged(d, "decline")]
        out[f"{sc}_found"] = f"{len(hit)}/{len(d)}"
        out[f"{sc}_onset_err_h_median"] = round(float((hit.decline_onset_h - hit.t_death).median()), 2) if len(hit) else None
    d = per[per.scenario == "dip_and_recover"]
    out["dip_and_recover_class_right"] = f"{int((d['class'] == 'dip_recover').sum())}/{len(d)}"
    cr = per[per.scenario.isin(CREEP)]
    out["creep_found"] = f"{int((tagged(cr, 'creep') | tagged(cr, 'multiphase')).sum())}/{len(cr)}"
    ng = per[per.scenario.isin(NO_GROWTH)]
    out["no_growth_right"] = f"{int((ng['class'] == 'no_growth').sum())}/{len(ng)}"
    si = per[per.scenario.isin(SINGLE)]
    out["single_n"] = len(si)
    out["single_false_multiphase"] = int(tagged(si, "multiphase").sum())
    out["single_false_decline"] = int(tagged(si, "decline").sum())
    out["single_false_creep"] = int(tagged(si, "creep").sum())
    out["single_any_false_event"] = int((tagged(si, "multiphase") | tagged(si, "decline") | tagged(si, "creep")).sum())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "results" / "phase_atlas" / "benchmark"))
    ap.add_argument("--suite", default=str(SUITE),
                    help="test_data directory of a generated suite (default: the committed seed-42 suite). "
                         "The detector was tuned on the committed suite; score a suite generated with "
                         "another seed for a held-out number.")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    truth, curves = load_suite(Path(args.suite))
    per = run(PhaseSettings(), truth, curves)
    rep = score(per)
    per.to_csv(out / "per_curve.csv", index=False)
    by = per.groupby("scenario")["class"].value_counts().unstack(fill_value=0)
    by.to_csv(out / "class_by_scenario.csv")
    (out / "summary.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
