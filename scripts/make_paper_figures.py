#!/usr/bin/env python3
"""Draft paper figures 1-5, drawn from the raw plate exports.

Usage: python scripts/make_paper_figures.py [output_dir]

Curves are raw OD600 (no blank subtraction). Speed is the steepest slope of a
2 h window in each well; yield is the largest rise above the running minimum.
Group 2 well B1 is a contaminated blank and is never used.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PLATES = {
    1: ("Group1/GrowthRate_ Group1_Values.csv", "Group1/GROUP1_KEY_V2.csv"),
    2: ("Group 2/GrowthRate_GROUP2_DATA.csv", "Group 2/GrowthRate_GROUP2_KEY.csv"),
    3: ("Group 3/GROUP3_VALUES.csv", "Group 3/GROUP3_KEY.csv"),
    4: ("Group 4/G4_VALUES.csv", "Group 4/G4_KEY.csv"),
}
EXCLUDED = {(2, "B1")}
PESTICIDES = {
    "BIFENTHRIN": "Bifenthrin", "PERMETHRIN": "Permethrin",
    "LAMBDACYHALOTHRIN": "Lambda-cyhalothrin", "MALATHION": "Malathion",
    "IMIDACLOPRID": "Imidacloprid", "FLUPYRADIFURONE": "Flupyradifurone",
}
COLORS = {"LB": "#257de0", "Pesticide + LB": "#f47230",
          "Pesticide only": "#00b894", "Water": "#9a9a9a"}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
#: strains whose LB control did not grow, so a ratio to LB means nothing
NO_LB_GROWTH = 0.3
#: a fitted A under this share of the observed maximum OD counts as short of it
A_SHORT_OF_MAX = 0.9
SLOPE_POINTS = 9

plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 8, "text.color": INK,
    "axes.edgecolor": "#c2c2c2", "axes.linewidth": 0.8, "axes.labelcolor": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 9,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 0,
    "ytick.major.size": 0, "pdf.fonttype": 42, "svg.fonttype": "none",
})


def condition(media):
    media = media.upper()
    if media == "LB":
        return "LB", None
    if media == "H2O":
        return "Water", None
    if media.endswith("ANDLB"):
        return "Pesticide + LB", PESTICIDES[media[:-5]]
    return "Pesticide only", PESTICIDES[media]


def load():
    rows, traces = [], {}
    for plate, (values, key) in PLATES.items():
        data = pd.read_csv(RAW / values)
        t = data["Time [s]"].to_numpy() / 3600
        key = pd.read_csv(RAW / key).dropna()
        key["Strain"] = key.Strain.str.upper()
        tested = {s: condition(m)[1] for m, s in zip(key.Media, key.Strain) if condition(m)[1]}
        for well, media, strain in zip(key.Cell, key.Media, key.Strain):
            if (plate, well) in EXCLUDED:
                continue
            cond, pest = condition(media)
            # a skipped reading is filled from its neighbours
            y = data[well].astype(float).interpolate(limit_direction="both").to_numpy()
            smooth = pd.Series(y).rolling(5, center=True, min_periods=3).mean().to_numpy()
            slopes = [np.polyfit(t[i:i + SLOPE_POINTS], y[i:i + SLOPE_POINTS], 1)[0]
                      for i in range(len(y) - SLOPE_POINTS + 1)]
            rows.append(dict(plate=plate, well=well, strain=strain, cond=cond,
                             pest=pest or tested.get(strain, ""), blank=strain == "BLANK",
                             speed=max(slopes),
                             rise=float(np.max(smooth - np.minimum.accumulate(smooth)))))
            traces[plate, well] = (t, y)
    return pd.DataFrame(rows), traces


def save(fig, out, name):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def legend(fig, conds, y):
    fig.legend([plt.Line2D([], [], color=COLORS[c], lw=2) for c in conds], conds,
               loc="upper center", bbox_to_anchor=(0.5, y), ncol=len(conds),
               frameon=False, handlelength=1.4, columnspacing=2)


def figure1(wells, traces, out):
    """Plate, one condition's wells, and the fitted parameters."""
    fit = pd.read_csv(ROOT / "results/tables/all_groups_results.csv").set_index("strain")
    f = fit.loc["LAMBDACYHALOTHRINANDLB-LCY01"]
    A, mu, lam = f.gompertz_a, f.gompertz_mu, f.gompertz_lambda
    p3 = wells[wells.plate == 3]
    mine = p3[(p3.strain == "LCY01") & (p3.cond == "Pesticide + LB")]
    blanks = p3[p3.blank & (p3.cond == "Pesticide + LB") & (p3.pest == "Lambda-cyhalothrin")]
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.55), gridspec_kw={"width_ratios": [1.45, 1, 1.1]})
    fig.subplots_adjust(left=0.04, right=0.97, top=0.84, bottom=0.17, wspace=0.28)
    cmap = LinearSegmentedColormap.from_list("b", ["#eaf3fe", "#84b9f3", "#257de0", "#0e3d7e"])
    grid = {(r, c): None for r in range(8) for c in range(12)}
    for w in p3.itertuples():
        grid["ABCDEFGH".index(w.well[0]), int(w.well[1:]) - 1] = w
    for (r, c), w in grid.items():
        picked = w is not None and w.well in set(mine.well)
        ax[0].scatter(c, r, s=92, color="white" if w is None else cmap(min(w.rise / 1.9, 1)),
                      edgecolor=INK if picked else "#d5d5d5", linewidth=1.6 if picked else 0.5)
    ax[0].set(xlim=(-0.7, 11.7), ylim=(7.7, -0.7), xticks=range(12), xticklabels=range(1, 13),
              yticks=range(8), yticklabels=list("ABCDEFGH"), aspect="equal")
    ax[0].spines[:].set_visible(False)
    ax[0].xaxis.tick_top()
    ax[0].tick_params(labelsize=6.5, pad=1)
    ax[0].set_xlabel("Darker = more growth", labelpad=4)
    for w in mine.well:
        ax[1].plot(*traces[3, w], color=COLORS["Pesticide + LB"], lw=1.3)
    for w in blanks.well:
        ax[1].plot(*traces[3, w], color="#9a9a9a", lw=1)
    ax[1].text(98, 1.6, "3 wells", ha="right", color=INK)
    ax[1].text(98, 0.2, "Blanks", ha="right", color=INK)
    ax[1].set(xlim=(0, 100), ylim=(0, 2.15), xticks=[0, 50, 100], yticks=[0, 1, 2],
              xlabel="Hours", ylabel="OD600")
    t = traces[3, mine.well.iloc[0]][0]
    od = np.mean([traces[3, w][1] for w in mine.well], 0) - np.mean([traces[3, w][1] for w in blanks.well], 0)
    keep = t <= f.truncation_time
    ax[2].scatter(t[keep][::2], od[keep][::2], s=9, color="#c2c2c2", lw=0)
    x = np.linspace(0, f.truncation_time, 300)
    ax[2].plot(x, A * np.exp(-np.exp(mu * np.e / A * (lam - x) + 1)), color=COLORS["Pesticide + LB"], lw=2)
    ax[2].axhline(A, color=MUTED, lw=1, ls=(0, (5, 3)))
    ax[2].plot([lam, lam + 1.25 / mu], [0, 1.25], color=INK, lw=1)
    ax[2].text(0.4, A + 0.05, "A  final yield")
    ax[2].text(lam + 0.72 / mu - 0.7, 0.8, "μ  speed", ha="right")
    ax[2].text(lam + 1.9, 0.07, "λ  lag")
    ax[2].set(xlim=(0, 23), ylim=(0, 2.15), xticks=[0, 10, 20], yticks=[0, 1, 2],
              xlabel="Hours", ylabel="OD600 minus blank")
    for a, letter, title, x0 in zip(ax, "abc", ["Read the plate", "Follow one condition", "Fit the curve"], (0.04, 0.455, 0.725)):
        fig.text(x0, 0.955, letter, weight="bold", size=10, va="center")
        fig.text(x0 + 0.022, 0.955, title, size=9, va="center")
    save(fig, out, "figure1_method")


def figure2(wells, traces, out):
    """Every strain, four conditions, mean of the replicate wells."""
    use = wells[~wells.blank]
    strains = [(p, s) for p in PESTICIDES.values()
               for s in sorted(use[use.pest == p].strain.unique(), key=lambda s: (s.rstrip("0123456789"), int("0" + s[len(s.rstrip("0123456789")):]), s))]
    fig, axes = plt.subplots(4, 6, figsize=(7.1, 5.3), sharey=True)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.875, bottom=0.075, hspace=0.62, wspace=0.16)
    for a, (pest, strain) in zip(axes.flat, strains):
        d = use[use.strain == strain]
        for c in ("Water", "Pesticide only", "LB", "Pesticide + LB"):
            ws = d[d.cond == c]
            t = traces[ws.plate.iloc[0], ws.well.iloc[0]][0]
            a.plot(t, np.mean([traces[p, w][1] for p, w in zip(ws.plate, ws.well)], 0), color=COLORS[c], lw=1.4)
        end = 24 if d.plate.iloc[0] == 1 else 100
        a.set(xlim=(0, end), ylim=(0, 2.15), xticks=[0, end], yticks=[0, 1, 2])
        a.set_title(strain, loc="left", size=8, pad=10, weight="medium")
        a.text(0, 1.035, pest, transform=a.transAxes, size=6.5, color=MUTED)
        a.tick_params(labelsize=6.5)
    for a in list(axes.flat)[len(strains):]:
        a.axis("off")
    fig.text(0.012, 0.47, "OD600", rotation=90, va="center", color=MUTED)
    fig.text(0.52, 0.012, "Hours", ha="center", color=MUTED)
    legend(fig, list(COLORS), 0.995)
    save(fig, out, "figure2_all_strains")


def figure3(wells, out):
    """Speed and yield against LB, and the fitted A against the OD actually reached."""
    m = wells[~wells.blank].groupby(["pest", "strain", "cond"])[["speed", "rise"]].mean().unstack("cond")
    skipped = m.index[m["rise", "LB"] < NO_LB_GROWTH].get_level_values("strain").tolist()
    m = m[m["rise", "LB"] >= NO_LB_GROWTH]
    ratios = pd.DataFrame({k: m[k, "Pesticide + LB"] / m[k, "LB"] for k in ("speed", "rise")})
    fig, ax = plt.subplots(1, 3, figsize=(7.1, 3.0),
                           gridspec_kw={"width_ratios": [1, 1, 1.05]})
    fig.subplots_adjust(left=0.158, right=0.985, top=0.83, bottom=0.17, wspace=0.14)
    ax[1].sharey(ax[0])
    names = list(PESTICIDES.values())
    for a, col, title in zip(ax[:2], ("speed", "rise"), ("Speed", "Final yield")):
        a.axvline(1, color=MUTED, lw=1.2, ls=(0, (5, 3)), zorder=1)
        for y, p in enumerate(names):
            v = ratios.loc[p, col].sort_values().to_numpy()
            off = np.linspace(-0.3, 0.3, len(v)) if len(v) > 1 else [0]
            a.scatter(v, y + np.asarray(off), s=44, color=COLORS["Pesticide + LB"], edgecolor="white", lw=1, zorder=3)
        a.set_xscale("log")
        a.set(xlim=(0.45, 3.3), ylim=(5.6, -0.6), xticks=[0.5, 1, 2, 3], yticks=range(6), yticklabels=names)
        a.set_xticklabels(["½×", "same", "2×", "3×"])
        a.minorticks_off()
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_axisbelow(True)
        a.spines["left"].set_visible(False)
        a.set_title(title, loc="left", pad=8)
    ax[1].tick_params(labelleft=False)
    ax[0].tick_params(axis="y", labelsize=7.5, labelcolor=INK)
    fig.text(0.40, 0.025, "Each dot is one strain: with pesticide, relative to LB alone",
             ha="center", color=MUTED)

    # c: yield against the highest OD reached, from A alone and with the second phase
    fit = pd.read_csv(ROOT / "results/tables/second_phase_yield.csv")
    fit = fit[fit.is_good & fit.total_yield.notna() & (fit.max_od > 0)]
    short = fit[fit.gompertz_a / fit.max_od < A_SHORT_OF_MAX]
    still_short = fit[fit.total_yield / fit.max_od < A_SHORT_OF_MAX]
    c = ax[2]
    c.plot([0, 2.1], [0, 2.1], color=MUTED, lw=1.2, ls=(0, (5, 3)), zorder=1)
    c.vlines(fit.max_od, fit.gompertz_a, fit.total_yield, color="#c2c2c2", lw=0.8, zorder=2)
    c.scatter(fit.max_od, fit.gompertz_a, s=20, facecolor="white", edgecolor=COLORS["Water"],
              lw=1, zorder=3, label="A alone")
    c.scatter(fit.max_od, fit.total_yield, s=30, color=COLORS["LB"], edgecolor="white",
              lw=0.8, zorder=4, label="With second phase")
    c.set(xlim=(0, 2.2), ylim=(0, 2.2), xticks=[0, 1, 2], yticks=[0, 1, 2],
          xlabel="Highest OD reached", ylabel="Yield from the fit (OD)", aspect="equal")
    c.set_title("Yield, with the second phase", loc="left", pad=8)
    c.legend(loc="upper left", frameon=False, fontsize=6.5, handletextpad=0.2,
             borderaxespad=0.1, labelspacing=0.3)
    c.text(2.15, 0.1, f"Below {A_SHORT_OF_MAX:.0%} of the OD reached:\n"
                      f"{len(short)} of {len(fit)} before, {len(still_short)} after",
           ha="right", size=7, color=INK)
    save(fig, out, "figure3_speed_vs_yield")
    print(f"Panel c: A below {A_SHORT_OF_MAX:.0%} of the observed max in {len(short)} of "
          f"{len(fit)} accepted fits; with the second phase, {len(still_short)}")
    print("Figure 3 leaves out (no growth in LB):", skipped)
    print(ratios.round(2).to_string())


def figure4(wells, traces, out):
    """Growth on permethrin alone, against the water control of the same strain."""
    g4 = wells[wells.plate == 4]
    strains = ["PERM4", "PERM7", "CISPERM1", "CYPERM2"]
    blanks = g4[g4.blank & (g4.cond == "Pesticide only") & (g4.pest == "Permethrin")]
    fig, axes = plt.subplots(1, 5, figsize=(7.1, 2.35),
                             gridspec_kw={"width_ratios": [1, 1, 1, 1, 1.3]})
    fig.subplots_adjust(left=0.062, right=0.985, top=0.75, bottom=0.2, wspace=0.3)
    for a, strain in zip(axes, strains):
        d = g4[g4.strain == strain]
        for cond in ("Water", "Pesticide only"):
            for w in d[d.cond == cond].well:
                a.plot(*traces[4, w], color=COLORS[cond], lw=1.2)
        for w in blanks.well:
            a.plot(*traces[4, w], color="#c2c2c2", lw=1, ls=(0, (4, 2)))
        a.set(xlim=(0, 95), ylim=(0, 0.62), xticks=[0, 95], yticks=[0, 0.3, 0.6])
        a.set_title(strain, loc="left", size=8, weight="medium", pad=6)
        a.tick_params(labelsize=6.5)
    axes[0].set_ylabel("OD600")
    axes[1].text(90, 0.5, "Blank", ha="right", size=6.5, color=MUTED)
    a = axes[4]
    for y, strain in enumerate(strains):
        d = g4[g4.strain == strain]
        for cond, dx in (("Water", -0.17), ("Pesticide only", 0.17)):
            v = d[d.cond == cond].rise.to_numpy()
            a.scatter(v, np.full(len(v), y + dx), s=34, color=COLORS[cond],
                      edgecolor="white", lw=0.8, zorder=3)
    a.set(xlim=(-0.012, 0.207), ylim=(3.6, -0.6), xticks=[0, 0.1, 0.2], yticks=range(4),
          yticklabels=[])
    for y, strain in enumerate(strains):
        a.text(0.206, y, strain, size=7, color=INK, va="center", ha="right")
    a.grid(axis="y", color=GRID, lw=0.8)
    a.set_axisbelow(True)
    a.spines["left"].set_visible(False)
    a.tick_params(labelsize=6.5)
    a.set_title("Rise per well (OD)", loc="left", size=8, pad=6)
    fig.text(0.42, 0.025, "Hours", ha="center", color=MUTED)
    legend(fig, ["Pesticide only", "Water"], 0.995)
    save(fig, out, "figure4_pesticide_alone")
    print(g4[~g4.blank & g4.cond.isin(["Water", "Pesticide only"])]
          .groupby(["strain", "cond"]).rise.agg(["min", "max"]).round(3).to_string())


def figure5(out):
    """What the pipeline scores on synthetic curves, and where it fails."""
    import json
    bench = ROOT / "synthetic_data/benchmark/v2"
    report = json.loads((bench / "HEADLINE.json").read_text())
    flat, core = report["flat_all_curves"], report["classification_core32"]
    head = report["classification_headline"]
    bars = [("Every curve in the suite, one flat rule", flat["accuracy"], flat["n"]),
            ("The curves the present gates can decide fairly", head["accuracy"], head["n"]),
            ("The 32 scenarios the older suite held", core["accuracy"], core["n"])]
    scen = pd.read_csv(bench / "per_scenario.csv").sort_values("accuracy")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.1, 3.4), gridspec_kw={"width_ratios": [1, 0.92]})
    fig.subplots_adjust(left=0.035, right=0.985, top=0.82, bottom=0.08, wspace=0.42)
    for y, (label, acc, n) in enumerate(bars):
        a.barh(y, acc * 100, height=0.42, color=COLORS["LB"], zorder=3)
        a.text(acc * 100 - 1.5, y, f"{acc * 100:.1f}%", ha="right", va="center",
               color="white", size=8.5, weight="medium")
        a.text(0, y - 0.42, label, va="bottom", size=8)
        a.text(acc * 100 + 1.5, y, f"{n} curves", va="center", size=7.5, color=MUTED)
    a.set(xlim=(0, 122), ylim=(3.0, -0.9), yticks=[], xticks=[])
    a.spines[:].set_visible(False)
    a.set_title("Three numbers, three different sets of curves\n ", loc="left", pad=8)
    worst = scen[scen.accuracy < 1]
    b.scatter(worst.accuracy * 100, np.arange(len(worst)), s=30,
              color=COLORS["Pesticide + LB"], zorder=3)
    b.set(xlim=(-3, 103), ylim=(len(worst) - 0.4, -1.2), xticks=[0, 50, 100],
          xticklabels=["0%", "50%", "100%"], yticks=np.arange(len(worst)),
          yticklabels=[f"{s.replace('_', ' ')}  ({n})" for s, n in zip(worst.scenario, worst.n)])
    b.tick_params(axis="y", labelsize=7, labelcolor=INK, pad=1)
    b.spines["left"].set_visible(False)
    b.grid(axis="y", color=GRID, lw=0.8)
    b.set_axisbelow(True)
    b.set_title(f"The {len(worst)} scenarios with a wrong call\n"
                f"(the other {len(scen) - len(worst)} are fully right)", loc="left", pad=8)
    save(fig, out, "figure5_pipeline_score")
    print(worst[["scenario", "n", "expected_class", "accuracy"]].to_string(index=False))


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "figures" / "paper"
    out.mkdir(parents=True, exist_ok=True)
    wells, traces = load()
    figure1(wells, traces, out)
    figure2(wells, traces, out)
    figure3(wells, out)
    figure4(wells, traces, out)
    figure5(out)


if __name__ == "__main__":
    main()
