"""
Does a strain grow when the pesticide is its only food?

The pipeline's GOOD/BAD gate asks for 0.15 OD of growth, which is more than
20-100 mg/L of pesticide can yield, so real low-biomass growth is filed as BAD.
This module answers the question a different way: per well, against that well's
own falling baseline, with a detection limit measured on real blank wells.

The problem the method has to solve
-----------------------------------
A pyrethroid-alone well does not start flat. The emulsion scatters light and
then settles: permethrin and bifenthrin blanks fall from about 0.50 OD to 0.25
over the first ten hours, lambda-cyhalothrin drifts down slowly for the whole
run. Subtracting a blank well does not fix this, because the settling amplitude
varies 1.6-fold between neighbouring blank wells, and because every blank on
these plates sits in columns 1-3 while every sample well sits in columns 4-12.
A blank-subtracted trace therefore carries the *difference* of two settling
curves, which is why a flat non-grower can look like it gained 0.07 OD.

What this module fits instead
-----------------------------
Each well is decomposed, on its own, into

    OD(t) = baseline(t) + growth(t)

* ``baseline`` is the best **non-increasing** fit (pool-adjacent-violators).
  It is free-form, so it absorbs any settling or evaporation shape without a
  blank well and without a parametric decay law; because it can only fall, it
  can never manufacture a rise.
* ``growth`` is a Gompertz curve with amplitude, lag and rate, which can only
  rise, so it cannot absorb the settling.

The two are fitted by alternating least squares. The reported statistic is
:attr:`GrowthFit.gain`, the growth component *actually realised by the end of
the run*, ``growth(t_end)`` -- not the Gompertz asymptote. A slow terminal
drift can always be fitted by a Gompertz with a huge asymptote and a lag past
the end of the run; using the realised value instead cut the blank null's upper
limit from 0.34 to 0.04 OD on the 2025 plates.

How a well is called
--------------------
Three things have to agree, and each is measured, not assumed:

1. ``gain`` above the **blank null**: the same fit run on every uncontaminated
   blank well, which bounds what the method returns when nothing is growing.
2. ``gain`` above the **detection limit**: known Gompertz growth of amplitude A
   is added to real blank wells and the fit re-run, giving both the detection
   rate as a function of A and the calibration from ``gain`` back to A. The
   fit attenuates growth that happens while the baseline is still falling, so
   this step is what makes ``gain`` interpretable.
3. ``gain`` above the **same strain in water** on the same plate, which is the
   only control for nutrients carried over from the starter culture.

What a positive call can and cannot claim
-----------------------------------------
OD measures cloudiness, not cells. There is no colony count and no measurement
of pesticide loss, and these plates have no solvent-only well, so growth on the
pesticide cannot be separated from growth on its carrier solvent. A positive
call means **reproducible growth above the water control**, never degradation
of the pesticide.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

__all__ = [
    "antitonic", "gompertz", "GrowthFit", "fit_well",
    "CONTAMINATED_BLANK_RISE", "blank_rise_from_minimum", "screen_blanks",
    "fit_plate", "blank_null", "spike_in_curve", "detection_limit",
    "calibrate_gain", "strain_calls", "benjamini_hochberg",
]

#: A blank that rises this far above its own running minimum is treated as
#: contaminated. The 2025 plates separate cleanly: three blanks rise 0.20-1.88
#: OD (Group 1 H2O B1, Group 2 LB A1, Group 2 MALATHIONANDLB B1) and the other
#: 75 rise at most 0.063.
CONTAMINATED_BLANK_RISE = 0.10


# =============================================================================
# Baseline and growth shapes
# =============================================================================

def antitonic(y: Sequence[float]) -> np.ndarray:
    """
    Best non-increasing least-squares fit to ``y`` (pool adjacent violators).

    This is the settling model: free-form in shape, but monotone, so it can
    represent any decay -- fast emulsion settling, a slow linear drift, or a
    flat trace -- while never producing a rise that could be mistaken for
    growth.
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n == 0:
        return y.copy()
    val = np.empty(n)
    wt = np.empty(n)
    k = 0
    for i in range(n):
        val[k] = y[i]
        wt[k] = 1.0
        k += 1
        while k > 1 and val[k - 2] < val[k - 1]:
            tw = wt[k - 2] + wt[k - 1]
            val[k - 2] = (val[k - 2] * wt[k - 2] + val[k - 1] * wt[k - 1]) / tw
            wt[k - 2] = tw
            k -= 1
    out = np.empty(n)
    pos = 0
    for j in range(k):
        m = int(round(wt[j]))
        out[pos:pos + m] = val[j]
        pos += m
    return out


def gompertz(t: Sequence[float], amplitude: float, lag: float, rate: float) -> np.ndarray:
    """
    Gompertz growth in the Zwietering parameterisation, clipped for stability.

    ``amplitude`` is the asymptote in OD, ``lag`` the lag time in hours and
    ``rate`` the maximum slope in OD/h.
    """
    t = np.asarray(t, dtype=float)
    a = max(float(amplitude), 1e-9)
    inner = rate * np.e / a * (lag - t) + 1.0
    return a * np.exp(-np.exp(np.clip(inner, -50.0, 50.0)))


# =============================================================================
# Per-well fit
# =============================================================================

@dataclass
class GrowthFit:
    """One well decomposed into a non-increasing baseline and Gompertz growth."""
    gain: float                 # growth realised by the end of the run, OD
    amplitude: float            # Gompertz asymptote, OD (can sit past the run)
    lag_h: float
    rate_od_per_h: float
    baseline_drop: float        # baseline(0) - baseline(end), OD
    rmse: float
    n_iter: int
    converged: bool
    baseline: Optional[np.ndarray] = field(default=None, repr=False)
    growth: Optional[np.ndarray] = field(default=None, repr=False)

    def as_row(self) -> Dict[str, float]:
        return {
            "gain": self.gain, "amplitude": self.amplitude, "lag_h": self.lag_h,
            "rate_od_per_h": self.rate_od_per_h, "baseline_drop": self.baseline_drop,
            "rmse": self.rmse, "n_iter": self.n_iter, "converged": self.converged,
        }


def fit_well(time_h: Sequence[float], od: Sequence[float], *, max_iter: int = 25,
             tol: float = 1e-5, max_lag_frac: float = 1.0,
             keep_curves: bool = False) -> GrowthFit:
    """
    Decompose one well into a non-increasing baseline plus Gompertz growth.

    ``max_lag_frac`` bounds the fitted lag as a fraction of the run length; the
    statistic is the growth realised by the end of the run either way, so this
    only keeps the optimiser away from degenerate far-future fits.
    """
    from scipy.optimize import least_squares

    t = np.asarray(time_h, dtype=float)
    y = np.asarray(od, dtype=float)
    if len(t) < 4:
        raise ValueError("a well needs at least 4 reads to be fitted")
    span = float(np.nanmax(y) - np.nanmin(y))
    t_end = float(t[-1])

    amp = max(0.02, 0.3 * span)
    lag = 0.15 * t_end
    rate = max(1e-4, amp / max(0.25 * t_end, 1e-6))
    growth = np.zeros_like(y)
    converged = False
    used = 0

    hi_lag = max(1e-6, max_lag_frac * t_end)
    bounds = ([0.0, 0.0, 1e-5], [max(1.0, 2.0 * span + 0.05), hi_lag, 10.0])
    for used in range(1, max_iter + 1):
        base = antitonic(y - growth)
        target = y - base

        def residual(p):
            return gompertz(t, p[0], p[1], p[2]) - target

        start = [amp, min(lag, hi_lag), rate]
        try:
            sol = least_squares(residual, start, bounds=bounds, max_nfev=200)
        except Exception:
            break
        amp, lag, rate = (float(v) for v in sol.x)
        new = gompertz(t, amp, lag, rate)
        if np.max(np.abs(new - growth)) < tol:
            growth = new
            converged = True
            break
        growth = new

    base = antitonic(y - growth)
    resid = y - base - growth
    return GrowthFit(
        gain=float(growth[-1]),
        amplitude=amp, lag_h=lag, rate_od_per_h=rate,
        baseline_drop=float(base[0] - base[-1]),
        rmse=float(np.sqrt(np.mean(resid ** 2))),
        n_iter=used, converged=converged,
        baseline=base if keep_curves else None,
        growth=growth if keep_curves else None,
    )


# =============================================================================
# Blank screening
# =============================================================================

def blank_rise_from_minimum(od: Sequence[float]) -> float:
    """Largest rise above the running minimum: how much a blank grew back up."""
    y = np.asarray(od, dtype=float)
    return float(np.max(y - np.minimum.accumulate(y)))


def screen_blanks(bundle, *, threshold: float = CONTAMINATED_BLANK_RISE) -> pd.DataFrame:
    """
    One row per blank well: how far it rose, and whether it is usable.

    Rising blanks are the known failure mode on these plates (the Group 2
    MALATHIONANDLB blank reaches OD 2.0 and fakes a post-peak decline in every
    malathion curve blanked against it).
    """
    key = bundle.key.table
    rows = []
    for _, rec in key[key.in_use & key.is_blank].iterrows():
        well = rec.well
        if well not in bundle.run.wells.columns:
            continue
        od = bundle.run.wells[well].to_numpy(dtype=float)
        rise = blank_rise_from_minimum(od)
        rows.append({
            "plate_id": bundle.plate_id, "media": rec.media, "well": well,
            "od_start": float(od[0]), "od_max": float(od.max()), "od_end": float(od[-1]),
            "rise_from_min": rise, "contaminated": bool(rise > threshold),
        })
    return pd.DataFrame(rows)


def clean_blank_wells(bundle, media: Optional[str] = None,
                      *, threshold: float = CONTAMINATED_BLANK_RISE) -> List[str]:
    """Blank wells of ``media`` (or of the whole plate) that the screen keeps."""
    scr = screen_blanks(bundle, threshold=threshold)
    if media is not None:
        scr = scr[scr.media.str.upper() == str(media).upper()]
    return list(scr.loc[~scr.contaminated, "well"])


# =============================================================================
# Whole-plate fitting
# =============================================================================

def media_role(media: str) -> str:
    """``pesticide``, ``pesticide+LB``, ``pesticide+glucose``, ``LB`` or ``water``."""
    m = str(media).upper().replace(" ", "")
    if m in ("LB", "LBONLY"):
        return "LB"
    if m in ("H2O", "WATER"):
        return "water"
    if m.endswith("ANDLB"):
        return "pesticide+LB"
    if m.endswith("ANDG"):
        return "pesticide+glucose"
    return "pesticide"


def fit_plate(bundle, *, blank_threshold: float = CONTAMINATED_BLANK_RISE,
              include_blanks: bool = True, **fit_kwargs) -> pd.DataFrame:
    """
    Fit every keyed well of one plate. One row per well.

    Blank wells are fitted too, with ``role='blank'``; the uncontaminated ones
    are the null distribution the calls are measured against.
    """
    key = bundle.key.table
    t = bundle.run.time_h
    scr = screen_blanks(bundle, threshold=blank_threshold).set_index("well")
    rows = []
    for _, rec in key[key.in_use].iterrows():
        well = rec.well
        if well not in bundle.run.wells.columns:
            continue
        if rec.is_blank and not include_blanks:
            continue
        od = bundle.run.wells[well].to_numpy(dtype=float)
        fit = fit_well(t, od, **fit_kwargs)
        row = {
            "plate_id": bundle.plate_id, "group": bundle.group, "year": bundle.year,
            "date": bundle.date, "operator": bundle.operator,
            "well": well, "media": rec.media, "strain": rec.strain,
            "role": "blank" if rec.is_blank else media_role(rec.media),
            "row": well[0], "column": int(well[1:]),
            "od_start": float(od[0]), "od_end": float(od[-1]), "od_max": float(od.max()),
            "duration_h": float(t[-1]),
        }
        row.update(fit.as_row())
        if rec.is_blank:
            row["rise_from_min"] = float(scr.loc[well, "rise_from_min"]) if well in scr.index else np.nan
            row["contaminated_blank"] = bool(scr.loc[well, "contaminated"]) if well in scr.index else False
        else:
            row["rise_from_min"] = np.nan
            row["contaminated_blank"] = False
        rows.append(row)
    return pd.DataFrame(rows)


def blank_null(per_well: pd.DataFrame, *, quantile: float = 0.95) -> Dict[str, float]:
    """Summary of the uncontaminated blank wells' ``gain``: what "no growth" returns."""
    nul = per_well[(per_well.role == "blank") & (~per_well.contaminated_blank)]
    if nul.empty:
        return {"n": 0, "median": np.nan, "q": np.nan, "max": np.nan, "quantile": quantile}
    return {
        "n": int(len(nul)),
        "median": float(nul.gain.median()),
        "q": float(nul.gain.quantile(quantile)),
        "max": float(nul.gain.max()),
        "quantile": quantile,
    }


# =============================================================================
# Detection limit by spike-in
# =============================================================================

#: Growth shapes added to real blanks. Lag in hours, maximum slope in OD/h,
#: chosen to bracket what the real curves on these plates look like.
SPIKE_SHAPES: Tuple[Tuple[str, float, float], ...] = (
    ("early", 6.0, 0.012),
    ("mid", 18.0, 0.006),
    ("late", 36.0, 0.003),
)

DEFAULT_AMPLITUDES: Tuple[float, ...] = (0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30)


def spike_in_curve(bundles: Iterable, *, amplitudes: Sequence[float] = DEFAULT_AMPLITUDES,
                   shapes: Sequence[Tuple[str, float, float]] = SPIKE_SHAPES,
                   blank_threshold: float = CONTAMINATED_BLANK_RISE,
                   **fit_kwargs) -> pd.DataFrame:
    """
    Add known growth to real blank wells and re-run the fit.

    One row per (blank well, shape, amplitude) with the recovered ``gain``.
    Spiking real blanks rather than simulated traces keeps the real noise, the
    real settling and the real read schedule, which is what sets the limit.
    """
    rows = []
    for b in bundles:
        t = b.run.time_h
        t_end = float(t[-1])
        scr = screen_blanks(b, threshold=blank_threshold)
        for _, rec in scr[~scr.contaminated].iterrows():
            od = b.run.wells[rec.well].to_numpy(dtype=float)
            for name, lag, rate in shapes:
                if lag > 0.8 * t_end:
                    continue
                for amp in amplitudes:
                    spike = gompertz(t, amp, lag, min(rate, 0.6 * amp))
                    fit = fit_well(t, od + spike, **fit_kwargs)
                    rows.append({
                        "plate_id": b.plate_id, "group": b.group, "media": rec.media,
                        "well": rec.well, "role": media_role(rec.media),
                        "shape": name, "lag_h": lag,
                        "amplitude_true": float(amp),
                        "realised_true": float(spike[-1]),
                        "gain": fit.gain,
                        "duration_h": t_end,
                    })
    return pd.DataFrame(rows)


def detection_limit(spikes: pd.DataFrame, threshold: float, *,
                    by: Sequence[str] = ("shape",), target: float = 0.95) -> pd.DataFrame:
    """
    Smallest spiked amplitude detected at ``target`` rate, per group of spikes.

    ``threshold`` is the gain a well has to clear to count as detected (the
    blank null's upper limit). The returned ``lod`` is the first amplitude on
    the grid whose detection rate reaches ``target``; NaN means the grid never
    got there.
    """
    out = []
    spikes = spikes.assign(detected=spikes.gain > threshold)
    for keys, sub in spikes.groupby(list(by), dropna=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        rate = sub.groupby("amplitude_true").detected.mean().sort_index()
        hit = rate[rate >= target]
        rec = dict(zip(by, keys))
        rec.update({
            "n_spikes": int(len(sub)),
            "lod": float(hit.index[0]) if len(hit) else np.nan,
            "detect_at_0.05": float(rate.get(0.05, np.nan)),
            "detect_at_0.10": float(rate.get(0.10, np.nan)),
            "detect_at_0.20": float(rate.get(0.20, np.nan)),
        })
        out.append(rec)
    return pd.DataFrame(out)


def calibrate_gain(spikes: pd.DataFrame, gain: float, *, shape: Optional[str] = None) -> float:
    """
    Read a measured ``gain`` back to a spiked amplitude, by interpolation.

    The fit attenuates growth that happens while the baseline is still falling,
    so a gain of 0.12 OD does not mean 0.12 OD of biomass. This inverts the
    spike-in curve to say what amplitude typically produces that gain.
    """
    sub = spikes if shape is None else spikes[spikes.shape == shape]
    if sub.empty:
        return float("nan")
    curve = sub.groupby("amplitude_true").gain.median().sort_index()
    xs = curve.to_numpy()
    ys = curve.index.to_numpy(dtype=float)
    if gain <= xs[0]:
        return float(ys[0] * gain / xs[0]) if xs[0] > 0 else float("nan")
    if gain >= xs[-1]:
        return float(ys[-1])
    return float(np.interp(gain, xs, ys))


# =============================================================================
# Strain-level calls
# =============================================================================

def _exact_one_sided_p(a: Sequence[float], b: Sequence[float]) -> float:
    """
    One-sided permutation p for median(a) > median(b), all splits enumerated.

    With three wells a side there are 20 splits, so the smallest p the design
    can produce is 0.05. That floor is a property of the plate layout, not of
    the test.
    """
    a = list(map(float, a))
    b = list(map(float, b))
    pool = a + b
    n = len(a)
    obs = np.median(a) - np.median(b)
    ge = 0
    total = 0
    for idx in combinations(range(len(pool)), n):
        left = [pool[i] for i in idx]
        right = [pool[i] for i in range(len(pool)) if i not in idx]
        total += 1
        if (np.median(left) - np.median(right)) >= obs - 1e-12:
            ge += 1
    return ge / total if total else float("nan")


def benjamini_hochberg(p: Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values; NaNs pass through."""
    p = np.asarray(p, dtype=float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    vals = p[ok]
    if vals.size == 0:
        return out
    order = np.argsort(vals)
    ranked = vals[order]
    n = len(ranked)
    adj = ranked * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    res = np.empty(n)
    res[order] = np.clip(adj, 0, 1)
    out[ok] = res
    return out


def strain_calls(per_well: pd.DataFrame, *, threshold: float,
                 lod: Optional[float] = None, min_wells: int = 2) -> pd.DataFrame:
    """
    One row per (plate, pesticide medium, strain): does it grow on the pesticide?

    A strain is called a grower when all three hold:

    * at least ``min_wells`` of its pesticide wells have ``gain`` above
      ``threshold`` (the blank null's upper limit),
    * the median pesticide ``gain`` is above ``lod`` when a detection limit is
      supplied,
    * every pesticide well is above every water well of the same strain on
      the same plate, and the median excess over water is itself larger than
      ``threshold``, so a difference no bigger than blank noise does not count.

    Plates with no water medium (2022, 2018) get ``water_n = 0`` and
    ``above_water = False``: the carryover control does not exist there, so
    nothing on those plates can be called.
    """
    pest = per_well[per_well.role == "pesticide"]
    water = per_well[per_well.role == "water"]
    rows = []
    for (plate, media, strain), sub in pest.groupby(["plate_id", "media", "strain"]):
        w = water[(water.plate_id == plate) & (water.strain == strain)]
        gains = sub.gain.to_numpy(dtype=float)
        wg = w.gain.to_numpy(dtype=float)
        n_above = int((gains > threshold).sum())
        med = float(np.median(gains))
        water_med = float(np.median(wg)) if len(wg) else np.nan
        p = _exact_one_sided_p(gains, wg) if len(wg) >= 2 and len(gains) >= 2 else np.nan
        above_water = bool(len(wg) and float(gains.min()) > float(np.max(wg))
                           and (med - water_med) > threshold)
        rows.append({
            "plate_id": plate, "media": media, "strain": strain,
            "n_wells": int(len(gains)), "n_above_null": n_above,
            "gain_min": float(gains.min()), "gain_median": med, "gain_max": float(gains.max()),
            "water_n": int(len(wg)), "water_gain_median": water_med,
            "water_gain_max": float(np.max(wg)) if len(wg) else np.nan,
            "excess_over_water": med - water_med if len(wg) else np.nan,
            "p_vs_water": p,
            "above_null": n_above >= min_wells,
            "above_lod": bool(med > lod) if lod is not None and not np.isnan(lod) else None,
            "above_water": above_water,
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["q_vs_water"] = benjamini_hochberg(out.p_vs_water.to_numpy())
    checks = out.above_null & out.above_water
    if lod is not None and not np.isnan(lod):
        checks = checks & out.above_lod.fillna(False)
    out["call"] = np.where(checks, "grows", np.where(out.above_null, "equivocal", "no growth"))
    return out.sort_values("gain_median", ascending=False).reset_index(drop=True)
