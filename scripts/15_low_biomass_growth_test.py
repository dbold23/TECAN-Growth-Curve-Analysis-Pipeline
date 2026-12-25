#!/usr/bin/env python3
"""
Low-biomass growth test: does a strain grow with the pesticide as its only food?

Runs tecan_growth.lowbiomass over every plate in the catalog and writes

    results/low_biomass/per_well.csv         every keyed well, fitted
    results/low_biomass/blank_screen.csv     every blank, with the contamination flag
    results/low_biomass/spike_in.csv         known growth added to real blanks
    results/low_biomass/detection_limit.csv  detection rate by spiked amplitude
    results/low_biomass/strain_calls.csv     one row per plate x pesticide x strain
    results/low_biomass/fig_*.png            traces of the called strains, detection curve

A call of "grows" means reproducible growth above the blank null and above the
same strain in water. It does not mean the pesticide was degraded: see the
module docstring and docs/low_biomass_growth_test.md.

Usage:  python scripts/15_low_biomass_growth_test.py [--skip-spike] [--out DIR]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tecan_growth import lowbiomass as lb          # noqa: E402
from tecan_growth.catalog import load_catalog      # noqa: E402

EMULSIONS = {"PERMETHRIN", "BIFENTHRIN", "LAMBDACYHALOTHRIN"}


def detection_table(spikes: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Detection rate by amplitude, for spikes that finish growing inside the run."""
    done = spikes[spikes.realised_true >= 0.9 * spikes.amplitude_true].copy()
    done["detected"] = done.gain > threshold
    done["medium_type"] = np.where(done.media.str.upper().isin(EMULSIONS),
                                   "pyrethroid emulsion alone", "other media")
    tab = (done.groupby(["medium_type", "shape", "amplitude_true"])
               .agg(n=("detected", "size"), detection_rate=("detected", "mean"),
                    median_gain=("gain", "median"))
               .reset_index())
    return tab


def plot_calls(bundles, per_well, calls, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_id = {b.plate_id: b for b in bundles}
    show = calls[(calls.water_n > 0) & (calls.call != "no growth")]
    if show.empty:
        return
    n = len(show)
    fig, axes = plt.subplots(n, 2, figsize=(9, 2.4 * n), sharex="row", squeeze=False)
    for i, rec in enumerate(show.itertuples()):
        b = by_id[rec.plate_id]
        t = b.run.time_h
        for j, role in enumerate(["pesticide", "water"]):
            ax = axes[i][j]
            sub = per_well[(per_well.plate_id == rec.plate_id) & (per_well.strain == rec.strain)
                           & (per_well.role == role)
                           & ((per_well.media == rec.media) if role == "pesticide" else True)]
            for w in sub.well:
                od = b.run.wells[w].to_numpy(dtype=float)
                fit = lb.fit_well(t, od, keep_curves=True)
                ax.plot(t, od, color="#2a78b5", lw=1)
                ax.plot(t, fit.baseline, color="#8a8a8a", lw=1, ls="--")
            title = f"{rec.strain} in {rec.media if role == 'pesticide' else 'water'} ({rec.plate_id})"
            ax.set_title(title, fontsize=9, loc="left")
            ax.set_ylabel("raw OD")
            if i == n - 1:
                ax.set_xlabel("hours")
    fig.suptitle("Raw wells (blue) and fitted falling baseline (grey dashes); call: "
                 "see strain_calls.csv", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "fig_called_strains.png", dpi=150)
    plt.close(fig)


def plot_detection(det: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    types = list(det.medium_type.unique())
    fig, axes = plt.subplots(1, len(types), figsize=(4.6 * len(types), 3.4), sharey=True, squeeze=False)
    colors = {"early": "#2a78b5", "mid": "#d1701f", "late": "#3d9a50"}
    for ax, mt in zip(axes[0], types):
        for shape, sub in det[det.medium_type == mt].groupby("shape"):
            ax.plot(sub.amplitude_true, 100 * sub.detection_rate, marker="o", ms=4,
                    color=colors.get(shape, "k"), label=f"{shape} growth")
        ax.axhline(95, color="#8a8a8a", lw=0.8, ls=":")
        ax.set_title(mt, fontsize=10, loc="left")
        ax.set_xlabel("growth added to a real blank well (OD)")
    axes[0][0].set_ylabel("wells detected (%)")
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_detection_limit.png", dpi=150)
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "results" / "low_biomass"))
    ap.add_argument("--skip-spike", action="store_true",
                    help="reuse spike_in.csv from a previous run (the spike-in takes a few minutes)")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    bundles = load_catalog()
    print(f"Fitting {len(bundles)} plates ...")
    per_well = pd.concat([lb.fit_plate(b) for b in bundles], ignore_index=True)
    per_well.to_csv(out / "per_well.csv", index=False)

    screen = pd.concat([lb.screen_blanks(b) for b in bundles], ignore_index=True)
    screen.to_csv(out / "blank_screen.csv", index=False)
    bad = screen[screen.contaminated]
    print(f"Blanks: {len(screen)} wells, {len(bad)} contaminated: "
          + ", ".join(f"{r.plate_id} {r.well} ({r.media})" for r in bad.itertuples()))

    null = lb.blank_null(per_well)
    threshold = null["max"]
    print(f"Blank null: n={null['n']}, median gain {null['median']:.4f}, "
          f"95th percentile {null['q']:.4f}, max {null['max']:.4f} (used as the per-well threshold)")

    spike_path = out / "spike_in.csv"
    if args.skip_spike and spike_path.exists():
        spikes = pd.read_csv(spike_path)
    else:
        print("Spiking known growth into clean blank wells ...")
        spikes = lb.spike_in_curve(bundles)
        spikes.to_csv(spike_path, index=False)
    det = detection_table(spikes, threshold)
    det.to_csv(out / "detection_limit.csv", index=False)

    calls = lb.strain_calls(per_well, threshold=threshold)
    calls.to_csv(out / "strain_calls.csv", index=False)
    with_water = calls[calls.water_n > 0]
    print(f"\n{len(with_water)} strain x pesticide conditions have a water control (2025 plates):")
    cols = ["plate_id", "media", "strain", "n_above_null", "gain_median", "water_gain_median",
            "excess_over_water", "p_vs_water", "q_vs_water", "call"]
    print(with_water[cols].round(3).to_string(index=False))
    no_water = calls[calls.water_n == 0]
    print(f"\n{len(no_water)} conditions on 2022/2018 plates have no water control and cannot be called; "
          f"{int(no_water.above_null.sum())} of them clear the blank null.")

    plot_calls(bundles, per_well, calls, out)
    plot_detection(det, out)
    print(f"\nWrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
