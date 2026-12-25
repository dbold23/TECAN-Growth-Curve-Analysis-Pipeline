#!/usr/bin/env python3
"""
The multi-phase curve atlas: every sample well on every plate, run through the
model-free phase detector, then catalogued by strain and medium.

Outputs (``results/phase_atlas/`` by default)

* ``wells.csv``      one row per sample well: plate, medium, strain, shape
  class, the class left after optics- and emulsion-flagged events are removed
  (``class_conservative``), and the shape scores.
* ``phases.csv``     one row per detected phase per well, with its flags.
* ``catalog.csv``    one row per plate x medium x strain: the replicate wells'
  classes, the consensus class (shared by at least two thirds of the wells),
  median traits, and how many replicates agree.
* ``class_counts.csv`` shape classes by treatment type, before and after
  removing flagged events.
* ``blank_drift.csv`` how far each medium's blank moved over the run.
* figures: ``class_gallery.png`` (one example per class, OD and growth rate),
  ``catalog_heatmap.png`` (consensus class per strain and medium, per plate).

Wells are blank-subtracted per medium with the plate's own blank map, without
clipping at zero. Contaminated blanks are left out (see ``EXCLUDE``): Group 2
well B1, and LB blanks A5 and G4 on the 2018 plate of 6 December. Each run date of the 2022 and 2018 groups is
its own plate; nothing is averaged across dates.

Usage::

    python scripts/16_phase_atlas.py [--out results/phase_atlas]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tecan_growth.catalog import load_catalog  # noqa: E402
from tecan_growth.media import classify_media  # noqa: E402
from tecan_growth.phases import (SHAPE_CLASSES, PhaseSettings, detect_phases,  # noqa: E402
                                 explainable_class)

#: Blank wells known to be contaminated, left out of every blank.
#: G2 B1 (MALATHIONANDLB) grows to OD 1.9 (verified Nov 2026). On the 2018
#: plate of 6 Dec, LB blanks A5 and G4 grow to OD 1.04 and 1.46 while H4 stays
#: at 0.11 (found by this atlas, Dec 2026).
EXCLUDE = {"G2": ["B1"], "G6-20181206": ["A5", "G4"]}

SCORE_COLS = ["baseline_od", "peak_od", "total_gain", "t_peak_od", "max_raw_od", "noise_sd",
              "n_growth_phases", "n_creep_phases", "n_decline_phases",
              "phase1_rate", "phase1_specific_rate", "phase1_gain", "phase1_end_h",
              "phase2_onset_h", "phase2_rate", "phase2_specific_rate", "phase2_gain", "phase2_rate_ratio",
              "later_gain_share", "valley_depth", "decline_onset_h", "decline_rate", "decline_loss",
              "decline_frac", "end_rate", "end_rate_frac", "events_above_linear_od"]


def treatment(media: str) -> str:
    m = media.upper()
    if m.endswith("ANDG"):
        return "Pesticide+glucose"
    return classify_media(media)["treatment_type"]


def analyse(settings: PhaseSettings):
    well_rows, phase_rows, drift_rows, curves = [], [], [], {}
    for b in load_catalog():
        pp = b.preprocess(clip_negative=False, exclude_wells=EXCLUDE.get(b.plate_id))
        for media, bl in pp.blanks.groupby("media"):
            v = bl.blank_mean.to_numpy()
            drift_rows.append({"plate": b.plate_id, "media": media, "blank_start": v[:3].mean(),
                               "blank_end": v[-3:].mean(), "blank_min": v.min(), "blank_max": v.max(),
                               "blank_source": bl.blank_source.iloc[0], "n_blank_wells": bl.n_blank_wells.iloc[0]})
        for (well, media, strain), w in pp.replicates.groupby(["well", "media", "strain"], sort=False):
            w = w.sort_values("time_h")
            t = w.time_h.to_numpy()
            res = detect_phases(t, w.od_blanked.to_numpy(), w.od_raw.to_numpy(), medium=media, settings=settings)
            row = {"plate": b.plate_id, "group": b.group, "year": b.year, "date": b.date, "well": well,
                   "media": media, "treatment": treatment(media), "strain": strain,
                   "duration_h": float(t[-1] - t[0]), "interval_min": float(np.median(np.diff(t)) * 60),
                   "shape_class": res.shape_class, "class_conservative": explainable_class(res),
                   "tags": ";".join(res.tags),
                   "flags": ";".join(sorted({f for p in res.phases for f in p.flags}))}
            row.update({k: res.scores.get(k, np.nan) for k in SCORE_COLS})
            well_rows.append(row)
            pt = res.phase_table()
            if len(pt):
                pt.insert(0, "strain", strain)
                pt.insert(0, "media", media)
                pt.insert(0, "well", well)
                pt.insert(0, "plate", b.plate_id)
                phase_rows.append(pt)
            curves[(b.plate_id, well)] = (res, w.od_blanked.to_numpy(), media, strain)
    wells = pd.DataFrame(well_rows)
    phases = pd.concat(phase_rows, ignore_index=True) if phase_rows else pd.DataFrame()
    return wells, phases, pd.DataFrame(drift_rows), curves


def consensus(classes) -> str:
    c = Counter(classes)
    cls, n = c.most_common(1)[0]
    return cls if n * 3 >= 2 * len(classes) else "mixed"


def build_catalog(wells: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (plate, media, strain), g in wells.groupby(["plate", "media", "strain"], sort=False):
        cls = list(g.shape_class)
        cons = consensus(cls)
        rows.append({
            "plate": plate, "year": g.year.iloc[0], "media": media, "treatment": g.treatment.iloc[0],
            "strain": strain, "n_wells": len(g), "wells": ",".join(g.well),
            "classes": ",".join(cls), "consensus": cons,
            "n_agree": max(Counter(cls).values()),
            "consensus_conservative": consensus(list(g.class_conservative)),
            "median_total_gain": g.total_gain.median(), "median_max_raw_od": g.max_raw_od.median(),
            "median_phase1_rate": g.phase1_rate.median(), "median_phase1_gain": g.phase1_gain.median(),
            "median_phase2_onset_h": g.phase2_onset_h.median(), "median_phase2_rate": g.phase2_rate.median(),
            "median_phase2_rate_ratio": g.phase2_rate_ratio.median(),
            "median_later_gain_share": g.later_gain_share.median(),
            "median_decline_onset_h": g.decline_onset_h.median(), "median_decline_rate": g.decline_rate.median(),
            "median_decline_frac": g.decline_frac.median(),
            "flags": ";".join(sorted({f for fl in g["flags"] for f in str(fl).split(";") if f and f != "nan"})),
        })
    return pd.DataFrame(rows)


def class_counts(wells: pd.DataFrame) -> pd.DataFrame:
    a = wells.groupby(["treatment", "shape_class"]).size().rename("wells")
    b = wells.groupby(["treatment", "class_conservative"]).size().rename("wells_conservative")
    b.index = b.index.set_names(["treatment", "shape_class"])
    out = pd.concat([a, b], axis=1).fillna(0).astype(int).reset_index()
    order = {c: i for i, c in enumerate(SHAPE_CLASSES)}
    return out.sort_values(["treatment", "shape_class"], key=lambda s: s.map(order) if s.name == "shape_class" else s)


# =============================================================================
# Figures
# =============================================================================

CLASS_COLORS = {"no_growth": "#bdbdbd", "single": "#4c78a8", "single_incomplete": "#9ecae9",
                "single_creep": "#72b7b2", "single_decline": "#e45756", "multiphase": "#f58518",
                "multiphase_decline": "#b279a2", "dip_recover": "#54a24b", "mixed": "#ffffff"}
KIND_COLORS = {"growth": "#54a24b", "creep": "#eeca3b", "decline": "#e45756"}


def gallery(wells, curves, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    classes = [c for c in SHAPE_CLASSES if c != "no_growth" and (wells.shape_class == c).any()]
    fig, axes = plt.subplots(len(classes), 2, figsize=(10, 2.1 * len(classes)), squeeze=False)
    for k, cls in enumerate(classes):
        g = wells[wells.shape_class == cls]
        # the clearest example: largest total gain among unflagged wells if any
        clean = g[~g["flags"].fillna("").str.contains("emulsion")]
        pick = (clean if len(clean) else g).sort_values("total_gain", ascending=False).iloc[0]
        res, od, media, strain = curves[(pick.plate, pick.well)]
        a0, a1 = axes[k]
        a0.plot(res.t, od, ".", ms=2, color="#999999")
        a0.plot(res.t, res.od_smooth, color="black", lw=1.2)
        a0.set_ylabel("blanked OD", fontsize=8)
        a0.set_title(f"{cls}  ({(wells.shape_class == cls).sum()} wells)   e.g. {pick.plate} {pick.well} {strain} in {media}",
                     fontsize=8, loc="left")
        a1.plot(res.t, res.rate, color="black", lw=1)
        a1.axhline(0, color="#cccccc", lw=0.8)
        for p in res.phases:
            for ax in (a0, a1):
                ax.axvspan(p.t_start, p.t_end, color=KIND_COLORS[p.kind], alpha=0.18, lw=0)
        a1.set_ylabel("dOD/dt (1/h)", fontsize=8)
        for ax in (a0, a1):
            ax.tick_params(labelsize=7)
            ax.spines[["top", "right"]].set_visible(False)
    axes[-1, 0].set_xlabel("time (h)", fontsize=8)
    axes[-1, 1].set_xlabel("time (h)", fontsize=8)
    fig.text(0.99, 0.002, "shading: green growth, yellow creep, red decline", ha="right", fontsize=7, color="#555555")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def heatmap(catalog, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plates = list(dict.fromkeys(catalog.plate))
    n_media = [catalog[catalog.plate == p].media.nunique() for p in plates]
    n_rows = max(catalog[catalog.plate == p].strain.nunique() for p in plates)
    fig, axes = plt.subplots(1, len(plates), figsize=(0.32 * sum(n_media) + 0.9 * len(plates) + 1, 0.2 * n_rows + 2.6),
                             squeeze=False, gridspec_kw={"width_ratios": n_media})
    for ax, plate in zip(axes[0], plates):
        c = catalog[catalog.plate == plate]
        strains = sorted(c.strain.unique())
        medias = list(dict.fromkeys(sorted(c.media.unique(), key=lambda m: (treatment(m), m))))
        for i, s in enumerate(strains):
            for j, m in enumerate(medias):
                r = c[(c.strain == s) & (c.media == m)]
                if r.empty:
                    continue
                r = r.iloc[0]
                ax.add_patch(plt.Rectangle((j, i), 0.95, 0.95, color=CLASS_COLORS.get(r.consensus, "#fff"),
                                           ec="#888888" if r.consensus == "mixed" else None, lw=0.5))
                if r.consensus != r.consensus_conservative:
                    ax.text(j + 0.47, i + 0.5, "*", ha="center", va="center", fontsize=8)
        ax.set_xlim(0, len(medias))
        ax.set_ylim(n_rows, 0)
        ax.set_xticks(np.arange(len(medias)) + 0.47)
        ax.set_xticklabels([m.replace("AND", "+") for m in medias], rotation=90, fontsize=6)
        ax.set_yticks(np.arange(len(strains)) + 0.47)
        ax.set_yticklabels(strains, fontsize=6)
        ax.set_title(plate, fontsize=8)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    handles = [Patch(color=v, label=k) for k, v in CLASS_COLORS.items() if k != "mixed"]
    handles.append(Patch(facecolor="white", edgecolor="#888888", label="mixed (replicates disagree)"))
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=7, frameon=False)
    fig.text(0.01, 0.005, "* class changes when optics- or emulsion-flagged events are removed", fontsize=7, color="#555555")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "results" / "phase_atlas"))
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    settings = PhaseSettings()
    wells, phases, drift, curves = analyse(settings)
    catalog = build_catalog(wells)
    counts = class_counts(wells)
    wells.to_csv(out / "wells.csv", index=False, float_format="%.5g")
    phases.to_csv(out / "phases.csv", index=False, float_format="%.5g")
    catalog.to_csv(out / "catalog.csv", index=False, float_format="%.5g")
    counts.to_csv(out / "class_counts.csv", index=False)
    drift.to_csv(out / "blank_drift.csv", index=False, float_format="%.4g")
    (out / "settings.json").write_text(json.dumps(settings.__dict__, indent=2))
    if not args.no_figures:
        gallery(wells, curves, out / "class_gallery.png")
        heatmap(catalog, out / "catalog_heatmap.png")
    print(f"{len(wells)} wells, {len(catalog)} strain x medium x plate conditions")
    print(wells.shape_class.value_counts().to_string())
    print(pd.crosstab(wells.treatment, wells.shape_class).to_string())


if __name__ == "__main__":
    main()
