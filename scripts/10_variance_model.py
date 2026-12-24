#!/usr/bin/env python
"""
Well-level variance model: how much of each growth number is strain, run date,
plate position and well?

Steps (all outputs go to results/variance/):

1. Per-well measures for every sample well of the 2022 (Group 5, five run
   dates) and 2018 (Group 6, two run dates) plates, plus the 2025 plates for
   within-plate context.                                       -> wells.csv
2. Simulation checks before any real fit:
   a. interval coverage of the REML + parametric bootstrap on the exact
      2022 designs, at several true variance mixes          -> sim_coverage.csv
   b. the whole chain: simulated Gompertz wells on the 2022 LB layout ->
      per-well measures -> model; recovered vs true fractions -> sim_curves.csv
3. Crossed random-effects fits per medium and measure, with bootstrap
   intervals                                                -> components.csv
4. Per-strain intervals that carry day-to-day variance      -> condition_intervals.csv
5. Sensitivity: leave out wells the replicate check flags   -> sensitivity.csv
6. Figure                                                    -> variance_fractions.png/.svg

Usage:  python scripts/10_variance_model.py [--quick]
``--quick`` cuts simulation and bootstrap sizes for a smoke run.
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Small dense matrices: threaded BLAS only adds overhead, and fights the worker pool.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tecan_growth.catalog import load_catalog  # noqa: E402
from tecan_growth.variance import (  # noqa: E402
    CrossedREML, add_design_columns, bootstrap, condition_intervals, coverage_rows,
    gompertz, summarize_coverage, well_metrics, well_table,
)

OUT = ROOT / "results" / "variance"

#: Known bad wells left out everywhere (memory of earlier checks, kept explicit).
EXCLUDE = {"G2": ["B1"]}   # Group 2 MALATHIONANDLB blank grows to OD 1.9

#: (medium code, scale, measures). LB grows well, so multiplicative measures go
#: on a log scale (SDs read as roughly CVs). Glucose wells barely grow and many
#: sit near zero, so they stay in OD units; pesticide-alone wells do not grow at
#: all and are fitted only to show the noise floor.
ANALYSES = [
    ("LB", "log", ["gain", "max_slope", "auc", "gompertz_A", "gompertz_mu"]),
    ("LB", "raw", ["lag", "gompertz_lambda"]),
    ("G", "raw", ["gain", "max_slope", "auc"]),
    ("P", "raw", ["gain", "auc"]),
]
LOG_MEASURES = {"gain", "max_slope", "auc", "gompertz_A", "gompertz_mu"}


def prepare(df: pd.DataFrame, measure: str, scale: str) -> pd.DataFrame:
    d = df.copy()
    if scale == "log":
        d = d[d[measure] > 0]
        d[measure] = np.log(d[measure])
    return d.dropna(subset=[measure])


# ----------------------------------------------------------------------------- simulation checks

def _cov_job(args):
    df, measure, var, n_sim, n_boot, seed = args
    m = CrossedREML(df, measure)
    return coverage_rows(m, var, n_sim, n_boot, seed)


def sim_coverage(wells: pd.DataFrame, n_sim: int, n_boot: int, workers: int) -> pd.DataFrame:
    """Coverage on the real 2022 LB and G layouts, at three true variance mixes."""
    mixes = {
        "as_estimated_LB": dict(strain=0.60, date=0.0, strain_date=0.05, row=0.10, well=0.25),
        "day_equals_well": dict(strain=0.40, date=0.10, strain_date=0.10, row=0.10, well=0.20),
        "day_dominates": dict(strain=0.30, date=0.15, strain_date=0.30, row=0.05, well=0.10),
    }
    jobs, labels = [], []
    seed = 100
    for code in ("LB", "G"):
        # the glucose layout has twice the wells, so each fit costs ~10x; fewer draws there
        ns, nb = (n_sim, n_boot) if code == "LB" else (max(4, n_sim // 2), max(10, (n_boot * 3) // 5))
        d = wells[(wells.group == "G5") & (wells.media_code == code)].copy()
        d["y"] = 0.0
        for name, var in mixes.items():
            chunks = max(1, workers)
            per = int(np.ceil(ns / chunks))
            for c in range(chunks):
                seed += 1
                jobs.append((d, "y", var, per, nb, seed))
                labels.append((code, name))
    with ProcessPoolExecutor(workers) as ex:
        results = list(ex.map(_cov_job, jobs))
    out = []
    for (code, name), r in zip(labels, results):
        out.append(r.assign(design=f"G5 {code}", mix=name))
    rows = pd.concat(out)
    summ = rows.groupby(["design", "mix"]).apply(summarize_coverage, include_groups=False).reset_index()
    return summ


def sim_curves(wells: pd.DataFrame, n_rep: int, seed: int = 7) -> pd.DataFrame:
    """
    Whole-chain check on the 2022 LB layout: draw log A, log mu and lambda with
    known variance components, make 30-min Gompertz curves with read noise, run
    the per-well measures and the model, and compare recovered fractions.
    """
    rng = np.random.default_rng(seed)
    d = wells[(wells.group == "G5") & (wells.media_code == "LB")].copy()
    t = np.arange(0, 47.5 + 1e-9, 0.5)
    true_sd = dict(strain=0.45, date=0.15, strain_date=0.15, row=0.12, well=0.15)
    tot = sum(v ** 2 for v in true_sd.values())
    truth = {k: v ** 2 / tot for k, v in true_sd.items()}
    levels = {f: pd.factorize(d[f])[0] for f in ("strain", "date", "strain_date", "row")}
    rows = []
    for r in range(n_rep):
        eff = {f: rng.normal(0, true_sd[f], codes.max() + 1)[codes] for f, codes in levels.items()}
        logA = np.log(0.6) + sum(eff.values()) + rng.normal(0, true_sd["well"], len(d))
        A = np.exp(logA)
        # mu follows A (same components) plus its own well noise; lambda 2-6 h
        mu = A / 12.0 * np.exp(rng.normal(0, 0.1, len(d)))
        lam = rng.uniform(2, 6, len(d))
        sims = []
        for i in range(len(d)):
            od = gompertz(t, 0.0, A[i], mu[i], lam[i]) + rng.normal(0, 0.004, len(t))
            sims.append(well_metrics(t, od, auc_window_h=47.5, fit_gompertz=False))
        sm = pd.concat([d.reset_index(drop=True)[["strain", "date", "strain_date", "row"]],
                        pd.DataFrame(sims)], axis=1)
        for measure in ("logA_true", "gain", "max_slope", "auc"):
            y = logA if measure == "logA_true" else np.log(np.maximum(sm[measure].to_numpy(), 1e-6))
            f = CrossedREML(sm.assign(y=y), "y").fit()
            fr = f.fractions()
            rows.append({"rep": r, "measure": measure, **{f"frac_{k}": fr[k] for k in fr},
                         "frac_day": fr["date"] + fr["strain_date"]})
    res = pd.DataFrame(rows)
    summ = res.groupby("measure").agg(["mean", "std"]).drop(columns="rep")
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    truth_row = {f"frac_{k}_mean": v for k, v in truth.items()}
    truth_row["frac_day_mean"] = truth["date"] + truth["strain_date"]
    summ.loc["TRUTH"] = pd.Series(truth_row)
    return summ.reset_index()


# ----------------------------------------------------------------------------- real fits

def fit_all(wells: pd.DataFrame, group: str, n_boot: int, tag: str = "") -> tuple[pd.DataFrame, dict]:
    rows, fits = [], {}
    for code, scale, measures in ANALYSES:
        base = wells[(wells.group == group) & (wells.media_code == code)]
        if base.empty:
            continue
        for measure in measures:
            d = prepare(base, measure, scale)
            if len(d) < 10 or d.date.nunique() < 2:
                continue
            m = CrossedREML(d, measure)
            f = m.fit()
            ci = bootstrap(m, f, n_boot=n_boot, seed=11)
            fits[(group, code, measure)] = (m, f, d)
            for q, r in ci.iterrows():
                rows.append({"group": group, "media_code": code, "measure": measure, "scale": scale,
                             "n_wells": m.n, "n_strains": d.strain.nunique(), "n_dates": d.date.nunique(),
                             "quantity": q, "estimate": r.estimate, "lo": r.lo, "hi": r.hi,
                             "mean": f.mean, "converged": f.converged, "variant": tag})
    return pd.DataFrame(rows), fits


def within_plate_2025(w25: pd.DataFrame) -> pd.DataFrame:
    """Pooled within-condition SD of log gain on the 2025 plates (one date each)."""
    g = w25[w25.grows].copy()
    g["lg"] = np.log(g.gain)
    g["lslope"] = np.log(g.max_slope.clip(lower=1e-6))
    out = []
    for (plate, code), d in g.groupby(["plate_id", g.media.str.contains("ANDLB").map({True: "pesticide+LB", False: "other"})
                                         .where(g.media != "LB", "LB")]):
        for col in ("lg", "lslope"):
            dev = d[col] - d.groupby("condition")[col].transform("mean")
            k = d.groupby("condition")[col].transform("size")
            dfree = (d.groupby("condition").size() - 1).clip(lower=0).sum()
            if dfree < 2:
                continue
            out.append({"plate_id": plate, "media": code, "measure": {"lg": "log gain", "lslope": "log max_slope"}[col],
                        "pooled_well_sd": float(np.sqrt((dev[k > 1] ** 2).sum() / dfree)), "df": int(dfree)})
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------- figure

def figure(components: pd.DataFrame, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    comp_order = ["strain", "date", "strain_date", "row", "well"]
    labels = {"strain": "strain", "date": "run date (whole plate)", "strain_date": "strain x run date",
              "row": "plate row", "well": "well (residual)"}
    colors = {"strain": "#4C72B0", "date": "#DD8452", "strain_date": "#F2B880", "row": "#8C8C8C", "well": "#C9C9C9"}
    c = components[(components.group == "G5") & (components.variant == "")]
    c = c[c.quantity.str.startswith("frac_") & ~c.quantity.isin(["frac_day"])]
    keys = list(dict.fromkeys(zip(c.media_code, c.measure)))
    fig, ax = plt.subplots(figsize=(8.5, 0.45 * len(keys) + 1.6))
    for i, (code, measure) in enumerate(keys):
        sub = c[(c.media_code == code) & (c.measure == measure)].set_index("quantity")
        left = 0.0
        for comp in comp_order:
            v = float(sub.estimate.get(f"frac_{comp}", 0.0))
            ax.barh(i, v, left=left, color=colors[comp], edgecolor="white", linewidth=0.6,
                    label=labels[comp] if i == 0 else None)
            left += v
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([f"{code}: {m}" for code, m in keys])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of variance (point estimate; intervals in components.csv)")
    ax.set_title("2022 plates: where the variation in each growth measure comes from")
    ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18 if len(keys) < 6 else -0.1), frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=200)
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    n_boot = 40 if a.quick else 400
    cov_sim, cov_boot = (8, 20) if a.quick else (120, 100)
    curve_reps = 3 if a.quick else 40
    OUT.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore")

    print("1. per-well measures")
    wells = add_design_columns(well_table(load_catalog(groups=["G5", "G6"]), auc_window_h=47.5))
    w25 = add_design_columns(well_table(load_catalog(groups=["G1", "G2", "G3", "G4"]), auc_window_h=23.75,
                                        exclude=EXCLUDE, fit_gompertz=False))
    pd.concat([wells, w25]).to_csv(OUT / "wells.csv", index=False)

    print("2a. interval coverage on the real designs")
    cov = sim_coverage(wells, cov_sim, cov_boot, a.workers)
    cov.to_csv(OUT / "sim_coverage.csv", index=False)
    print("2b. whole-chain curve simulation")
    sc = sim_curves(wells, curve_reps)
    sc.to_csv(OUT / "sim_curves.csv", index=False)

    print("3. real fits")
    comp22, fits22 = fit_all(wells, "G5", n_boot)
    comp18, _ = fit_all(wells, "G6", n_boot)
    comps = pd.concat([comp22, comp18])

    print("5. sensitivity: drop wells the replicate check flags")
    flagged = {}
    for b in load_catalog(groups=["G5"]):
        p = b.preprocess(clip_negative=False)
        flagged[b.plate_id] = sorted({q.split("well ")[1].split(" ")[0] for q in p.qc if "deviates from its replicates" in q})
    wells_f = wells[~wells.apply(lambda r: r.well in flagged.get(r.plate_id, []), axis=1)]
    comp_s, _ = fit_all(wells_f, "G5", max(40, n_boot // 4), tag="replicate_flags_dropped")
    comp_s["n_flagged_wells"] = sum(len(v) for v in flagged.values())
    comp_s.to_csv(OUT / "sensitivity.csv", index=False)
    pd.Series({k: ",".join(v) for k, v in flagged.items()}).to_csv(OUT / "flagged_wells.csv", header=["wells"])
    comps.to_csv(OUT / "components.csv", index=False)

    print("4. per-strain intervals")
    ci_rows = []
    for (group, code, measure), (m, f, d) in fits22.items():
        if measure not in ("gain", "max_slope", "auc", "lag"):
            continue
        ci = condition_intervals(d, measure, f)
        ci.insert(0, "measure", measure); ci.insert(0, "media_code", code); ci.insert(0, "group", group)
        ci["scale"] = "log" if (code == "LB" and measure in LOG_MEASURES) else "raw"
        ci_rows.append(ci)
    cis = pd.concat(ci_rows)
    cis["width_ratio"] = (cis.se_with_day / cis.se_naive.where(cis.se_naive > 0)).round(3)
    cis.to_csv(OUT / "condition_intervals.csv", index=False)

    within_plate_2025(w25).to_csv(OUT / "within_plate_2025.csv", index=False)
    figure(comps, OUT / "variance_fractions")
    print("done ->", OUT)


if __name__ == "__main__":
    main()
