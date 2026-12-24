#!/usr/bin/env python3
"""
The pesticide-by-nutrient map: does adding a pesticide to rich medium change
how a strain grows?

For every strain that has both ``LB`` and ``{PESTICIDE}ANDLB`` wells on the same
plate, each well is measured on its own (steepest 2 h slope, tangent-intercept
lag, highest blank-corrected OD) and the pesticide wells are compared against
that strain's own LB wells on that plate. Nothing is fitted and no replicate is
averaged before it is measured.

Outputs, under ``results/tables/Pesticide_Nutrient_Map/``:

* ``wells.csv``          one row a well, the three measures and the blank used
* ``effects.csv``        one row a strain x pesticide x measure, ratio and spread
* ``blanks.csv``         every blank well, its drift, and whether it was used
* ``method_check.csv``   per-well max slope against the committed Gompertz mu
* ``effect_map.(png|svg)`` the map

Usage::

    python3 scripts/15_pesticide_nutrient_map.py [--out DIR] [--no-figure]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from tecan_growth.catalog import load_catalog  # noqa: E402
from tecan_growth.paired_effects import MEASURES, plate_effects  # noqa: E402

DEFAULT_OUT = REPO_ROOT / "results" / "tables" / "Pesticide_Nutrient_Map"
COMMITTED_FITS = REPO_ROOT / "results" / "tables" / "all_groups_results.csv"

MEASURE_LABEL = {
    "max_slope_od_per_h": "Growth rate\n(steepest 2 h slope)",
    "lag_h": "Lag\n(tangent intercept)",
    "yield_od": "Final yield\n(highest OD reached)",
}


def collect(bundles) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    wells, effects, blanks, notes = [], [], [], []
    for b in bundles:
        w, e, bl = plate_effects(b)
        if not w.empty:
            w.insert(0, "year", b.year)
            wells.append(w)
        if not e.empty:
            e.insert(0, "year", b.year)
            effects.append(e)
        if not bl.empty:
            blanks.append(bl)
        notes.extend(f"{b.plate_id}: {n}" for n in b.notes)
    cat = lambda fs: pd.concat(fs, ignore_index=True) if fs else pd.DataFrame()
    return cat(wells), cat(effects), cat(blanks), notes


def method_check(effects: pd.DataFrame) -> pd.DataFrame:
    """
    The same rate question answered two ways: the per-well steepest slope here,
    and the Gompertz ``mu`` in the committed results table, which is fitted to
    the replicate-averaged, truncated curve.

    The two do not have to agree, and where they do not the direction of the
    effect is a property of the method, not of the strain. Gompertz ``A`` is left
    out on purpose: on these plates the fit window often closes before the
    plateau, so ``A`` is the window's asymptote and not the yield reached.
    """
    rate = effects[effects.measure == "max_slope_od_per_h"].copy()
    if not COMMITTED_FITS.exists():
        return pd.DataFrame()
    fits = pd.read_csv(COMMITTED_FITS)
    fits["media"] = fits.strain.str.rsplit("-", n=1).str[0]
    fits["strain_only"] = fits.strain.str.rsplit("-", n=1).str[1]
    key = fits.set_index([fits.media.str.upper(), fits.strain_only.str.upper()])

    rows = []
    for _, r in rate.iterrows():
        treated_media = f"{r.pesticide}ANDLB".upper()
        try:
            t = key.loc[(treated_media, str(r.strain).upper())]
            c = key.loc[("LB", str(r.strain).upper())]
        except KeyError:
            continue
        t = t.iloc[0] if isinstance(t, pd.DataFrame) else t
        c = c.iloc[0] if isinstance(c, pd.DataFrame) else c
        g_ratio = t.gompertz_mu / c.gompertz_mu if c.gompertz_mu else np.nan
        rows.append(
            {
                "group": r.group,
                "pesticide": r.pesticide,
                "strain": r.strain,
                "per_well_slope_ratio": r.ratio,
                "gompertz_mu_ratio": g_ratio,
                "gompertz_mu_control": c.gompertz_mu,
                "gompertz_mu_treated": t.gompertz_mu,
                "gompertz_control_is_good": bool(c.is_good),
                "gompertz_treated_is_good": bool(t.is_good),
                "observed_max_od_control": c.max_od,
                "gompertz_a_control": c.gompertz_a,
                "agree_on_direction": bool(
                    np.isfinite(g_ratio)
                    and np.isfinite(r.ratio)
                    and (r.ratio - 1) * (g_ratio - 1) > 0
                ),
            }
        )
    return pd.DataFrame(rows)


def draw_map(effects: pd.DataFrame, out_base: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    rows = (
        effects[["group", "pesticide", "strain"]]
        .drop_duplicates()
        .sort_values(["pesticide", "strain"])
        .reset_index(drop=True)
    )
    labels = [f"{r.strain}  ({r.pesticide.lower()}, {r.group})" for r in rows.itertuples()]

    fig, axes = plt.subplots(
        1, 3, figsize=(13.5, 0.42 * len(rows) + 2.6), sharey=True,
        gridspec_kw={"wspace": 0.08},
    )
    LIM = 2.6
    norm = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
    cmap = plt.get_cmap("RdBu_r")

    for ax, measure in zip(axes, MEASURES):
        sub = effects[effects.measure == measure].set_index(["pesticide", "strain"])
        for i, r in rows.iterrows():
            try:
                e = sub.loc[(r.pesticide, r.strain)]
            except KeyError:
                continue
            e = e.iloc[0] if isinstance(e, pd.DataFrame) else e
            ratio = e.ratio
            if not np.isfinite(ratio) or ratio <= 0:
                ax.text(0.04, i, "the strain did not grow in LB", ha="left",
                        va="center", fontsize=7.2, color="0.45",
                        transform=ax.get_yaxis_transform())
                continue
            log2 = float(np.log2(ratio))
            shown = float(np.clip(log2, -LIM + 0.45, LIM - 0.45))
            # Only a cell whose replicates agree and do not overlap the control
            # is filled with colour; everything else is drawn hatched.
            face = cmap(norm(np.clip(log2, -1, 1))) if e.is_evidence else "white"
            ax.barh(i, shown, height=0.68, color=face,
                    edgecolor="0.25" if e.is_evidence else "0.55",
                    linewidth=0.8, hatch=None if e.is_evidence else "////")
            label = f"{ratio:.2f}" + (" \u25b6" if shown != log2 else "")
            ax.text(shown + (0.06 if shown >= 0 else -0.06), i, label,
                    va="center", ha="left" if shown >= 0 else "right", fontsize=7.5)
        ax.axvline(0, color="0.2", linewidth=1.0)
        ax.set_title(MEASURE_LABEL[measure], fontsize=9.5)
        ax.set_xlabel("log2(pesticide + LB / LB)", fontsize=8.5)
        ax.set_xlim(-LIM, LIM)
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels(labels, fontsize=8)
    axes[0].invert_yaxis()
    fig.suptitle(
        "Each pesticide against the same strain's LB wells on the same plate",
        fontsize=11.5, y=0.995,
    )
    fig.text(
        0.5, 0.012,
        "Filled bars: the three pesticide wells agree with each other and do not overlap the three LB wells. "
        "Hatched: the replicates overlap or disagree, so the cell is not evidence of an effect.\n"
        "Doses are unrecorded and each pesticide sits on its own plate, so columns "
        "may be compared within a row but pesticides may not be ranked against each other.",
        ha="center", fontsize=7.8, color="0.3",
    )
    fig.tight_layout(rect=(0, 0.045, 1, 0.985))

    written = []
    for ext in ("png", "svg"):
        p = out_base.with_suffix(f".{ext}")
        fig.savefig(p, dpi=200 if ext == "png" else None, bbox_inches="tight")
        written.append(p)
    plt.close(fig)
    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    bundles = load_catalog()
    wells, effects, blanks, notes = collect(bundles)

    # Which plates could contribute a pair at all.
    pairable = sorted(effects.group.unique()) if not effects.empty else []
    skipped = [b.plate_id for b in bundles if b.plate_id not in pairable]

    wells.to_csv(args.out / "wells.csv", index=False)
    effects.to_csv(args.out / "effects.csv", index=False)
    blanks.to_csv(args.out / "blanks.csv", index=False)
    mc = method_check(effects)
    if not mc.empty:
        mc.to_csv(args.out / "method_check.csv", index=False)

    print(f"plates loaded      : {len(bundles)}")
    print(f"plates with a pair : {', '.join(pairable)}")
    print(f"plates with no pair: {', '.join(skipped)}")
    print(f"wells measured     : {len(wells)}")
    print(f"cells in the map   : {len(effects) // len(MEASURES) if len(effects) else 0}")
    dropped = blanks[~blanks.used] if "used" in blanks else pd.DataFrame()
    if not dropped.empty:
        print("blank wells dropped as grown:")
        for _, r in dropped.iterrows():
            print(f"  {r.plate_id} {r.well} ({r.media}): peaks at {r.max_od:.3f}")
    if not mc.empty:
        n_dis = int((~mc.agree_on_direction).sum())
        print(f"rate direction differs between methods in {n_dis} of {len(mc)} cells")
    for n in notes:
        print(f"note: {n}")

    if not args.no_figure and not effects.empty:
        for p in draw_map(effects, args.out / "effect_map"):
            print(f"wrote {p.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
