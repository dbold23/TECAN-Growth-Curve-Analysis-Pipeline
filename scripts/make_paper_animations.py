#!/usr/bin/env python3
"""Two short animations for talks and the paper's supplement.

Usage: python scripts/make_paper_animations.py [output_dir]

1. plate_growing.mp4  - one plate filling in over its 100 h run.
2. window_and_fit.mp4 - the growth window sliding, the Gompertz fit redone
   at every cut, ending on the cut the pipeline chooses.

Both are drawn from the raw export. No frame shows a number the fit at that
frame did not produce.
"""
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_paper_figures import (COLORS, GRID, INK, MUTED, PLATES, RAW, ROOT,  # noqa: E402
                                condition, load, plt as _plt)

FPS = 20
#: the plate animation's plate
PLATE = 3
#: the fit animation's curve: PERM4 in LB falls away after its peak, so the
#: cut changes the answer -- which is the point the animation makes
FIT_PLATE, STRAIN, MEDIA = 4, "PERM4", "LB"
CONDITION = "PERM4 in LB"


def write(fig, frames, out, name):
    """Pipe RGB frames straight to ffmpeg."""
    w, h = (int(v) for v in fig.canvas.get_width_height())
    p = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-crf", "20", str(out / f"{name}.mp4")],
        stdin=subprocess.PIPE)
    for draw in frames:
        draw()
        fig.canvas.draw()
        p.stdin.write(np.asarray(fig.canvas.buffer_rgba())[..., :3].tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError("ffmpeg failed")
    plt.close(fig)
    print("wrote", out / f"{name}.mp4")


def plate_growing(out, every=4):
    data = pd.read_csv(RAW / PLATES[PLATE][0])
    t = data["Time [s]"].to_numpy() / 3600
    key = pd.read_csv(RAW / PLATES[PLATE][1]).dropna()
    wells = [w for w in key.Cell]
    od = data[wells].astype(float).interpolate(limit_direction="both").to_numpy()
    rise = od - od[:5].mean(0)
    cmap = _plt.matplotlib.colors.LinearSegmentedColormap.from_list(
        "b", ["#f2f6fa", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
    pos = np.array([["ABCDEFGH".index(w[0]), int(w[1:]) - 1] for w in wells])

    fig, (ax, bx) = plt.subplots(2, 1, figsize=(5.0, 4.3),
                                 gridspec_kw={"height_ratios": [2.6, 1]})
    fig.subplots_adjust(left=0.1, right=0.97, top=0.9, bottom=0.13, hspace=0.45)
    dots = ax.scatter(pos[:, 1], pos[:, 0], s=170, c=np.zeros(len(wells)),
                      cmap=cmap, vmin=0, vmax=1.9, edgecolor="#d5d5d5", linewidth=0.5)
    ax.set(xlim=(-0.8, 11.8), ylim=(7.8, -0.8), xticks=range(12), xticklabels=range(1, 13),
           yticks=range(8), yticklabels=list("ABCDEFGH"), aspect="equal")
    ax.spines[:].set_visible(False)
    ax.xaxis.tick_top()
    ax.tick_params(labelsize=7, pad=1)
    clock = fig.text(0.97, 0.955, "", ha="right", size=13, color=INK)
    fig.text(0.1, 0.955, "One plate, 100 hours", size=10, color=INK)
    mean = rise.mean(1)
    bx.plot(t, mean, color=COLORS["LB"], lw=1.6)
    head, = bx.plot([], [], "o", color=COLORS["LB"], ms=6)
    bx.set(xlim=(0, t[-1]), ylim=(-0.02, mean.max() * 1.15), xticks=[0, 50, 100],
           yticks=[0, round(mean.max(), 1)], xlabel="Hours",
           ylabel="Mean rise (OD)")
    bx.grid(axis="y", color=GRID, lw=0.8)
    bx.set_axisbelow(True)
    shade = bx.axvspan(0, t[-1], color="white", alpha=0.82, lw=0)

    def frame(i):
        def draw():
            dots.set_array(rise[i])
            head.set_data([t[i]], [mean[i]])
            shade.set_x(t[i])
            shade.set_width(t[-1] - t[i])
            clock.set_text(f"{t[i]:5.1f} h")
        return draw

    write(fig, [frame(i) for i in range(0, len(t), every)] + [frame(len(t) - 1)] * FPS,
          out, "plate_growing")


def gompertz(t, a, mu, lam):
    return a * np.exp(-np.exp(mu * np.e / a * (lam - t) + 1))


def window_and_fit(out):
    data = pd.read_csv(RAW / PLATES[FIT_PLATE][0])
    t = data["Time [s]"].to_numpy() / 3600
    key = pd.read_csv(RAW / PLATES[FIT_PLATE][1]).dropna()
    key["Strain"] = key.Strain.str.upper()
    pick = key[(key.Media == MEDIA) & (key.Strain == STRAIN)].Cell
    blank = key[(key.Media == MEDIA) & (key.Strain == "BLANK")].Cell
    od = (data[list(pick)].astype(float).mean(1) - data[list(blank)].astype(float).mean(1)).to_numpy()
    od = np.clip(od, 0, None)
    chosen = float(pd.read_csv(ROOT / "results/tables/all_groups_results.csv")
                   .set_index("strain").loc[f"{MEDIA}-{STRAIN}"].truncation_time)

    cuts = np.linspace(len(t) - 1, np.searchsorted(t, chosen), 90).round().astype(int)
    fits = []
    for c in cuts:
        x, y = t[:c + 1], od[:c + 1]
        try:
            pars, _ = curve_fit(gompertz, x, y, p0=[max(y.max(), 1e-3), 0.1, 1.0],
                                bounds=([1e-6, 1e-6, 0], [10, 10, x[-1]]), maxfev=4000)
            r2 = 1 - np.sum((y - gompertz(x, *pars)) ** 2) / np.sum((y - y.mean()) ** 2)
        except RuntimeError:
            pars, r2 = (np.nan,) * 3, np.nan
        fits.append((pars, r2))

    fig, ax = plt.subplots(figsize=(5.0, 3.6))
    fig.subplots_adjust(left=0.13, right=0.97, top=0.85, bottom=0.15)
    ax.scatter(t[::2], od[::2], s=7, color="#d5d5d5", lw=0, zorder=1)
    kept = ax.scatter([], [], s=7, color="#8f8f8f", lw=0, zorder=2)
    line, = ax.plot([], [], color=COLORS["Pesticide + LB"], lw=2.2, zorder=4)
    rule = ax.axvline(t[-1], color=INK, lw=1.2, zorder=5)
    asym = ax.axhline(np.nan, color=MUTED, lw=1, ls=(0, (5, 3)), zorder=3)
    ax.set(xlim=(0, t[-1]), ylim=(-0.05, 2.3), xticks=[0, 50, 100], yticks=[0, 1, 2],
           xlabel="Hours", ylabel="OD600 minus blank")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    fig.text(0.13, 0.955, f"Where to cut the curve  ·  {CONDITION}", size=10, color=INK)
    read = ax.text(0.985, 0.06, "", transform=ax.transAxes, ha="right", size=9.5,
                   color=INK, family=["Inter", "DejaVu Sans"])
    note = ax.text(0.985, 0.145, "", transform=ax.transAxes, size=9.5,
                   color=COLORS["Pesticide + LB"], ha="right")

    def frame(i, settled=False):
        def draw():
            c = cuts[i]
            (a, mu, lam), r2 = fits[i]
            x = np.linspace(0, t[c], 300)
            kept.set_offsets(np.c_[t[:c + 1:2], od[:c + 1:2]])
            line.set_data(x, gompertz(x, a, mu, lam))
            rule.set_xdata([t[c], t[c]])
            asym.set_ydata([a, a])
            read.set_text(f"cut {t[c]:>5.1f} h     A {a:.2f}     μ {mu:.3f} OD/h     R² {r2:.3f}")
            note.set_text("the cut the pipeline chooses" if settled else "")
        return draw

    frames = ([frame(0)] * (FPS // 2) + [frame(i) for i in range(len(cuts))]
              + [frame(len(cuts) - 1, True)] * (FPS * 2))
    write(fig, frames, out, "window_and_fit")
    print(f"first cut {t[cuts[0]]:.1f} h R² {fits[0][1]:.3f} -> chosen {t[cuts[-1]]:.1f} h R² {fits[-1][1]:.3f}")


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "figures" / "paper"
    out.mkdir(parents=True, exist_ok=True)
    plate_growing(out)
    window_and_fit(out)


if __name__ == "__main__":
    main()
