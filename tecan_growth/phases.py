"""
Model-free growth phases: a smooth growth-rate trace per well, automatic phase
boundaries, and a handful of shape scores.

A single Gompertz curve assumes one lag, one exponential burst and one
plateau. LB is a mixed food source, so real wells also show a second burst
after a pause (diauxie), a slow creep long after the plateau, a decline after
the peak (lysis, a crash) and a dip followed by recovery. This module finds
those behaviours without assuming a curve family.

Method
------
1. **Despike** the blanked OD with a Hampel filter (7-point rolling median,
   4 robust SDs), so a bubble cannot become a "phase".
2. **Smooth** with a local quadratic regression under a Gaussian kernel of
   bandwidth ``bandwidth_h`` (widened to ``min_points_per_bandwidth`` reads on
   coarse time grids). The local fit gives the level *and* the slope at every
   read, so the growth-rate trace r(t) = dOD/dt comes straight from the
   smoother, with its own standard error from the kernel weights and a
   residual noise estimate.
3. **Growth phases** are peaks of r(t) above a noise threshold. Neighbouring
   peaks stay separate phases only if the rate between them falls below
   ``valley_frac`` of the smaller peak (a real pause) and each side adds at
   least ``min_phase_gain`` OD and ``min_phase_gain_rel`` of the total gain.
   Otherwise they are merged, weakest pair first.
4. **Decline phases** are stretches where r(t) is below minus the threshold
   and the smoothed OD falls by at least ``min_decline`` OD and
   ``min_decline_rel`` of the peak gain.
5. A secondary growth phase whose peak rate is below ``creep_rate_frac`` of
   the main phase and that lasts at least ``creep_min_h`` hours is a
   **creep**, not a second exponential phase.

Each well then gets a primary shape class and continuous scores (second-phase
gain share and rate, valley depth, decline fraction and rate, end-of-run rate).

What it cannot tell apart
-------------------------
OD is turbidity. Above roughly OD 1 (raw, blank included) a plate reader's
response bends, and these plates carry no dilution calibration, so a bend,
a "second phase" or a decline high on the curve may be optics. In pyrethroid
media the emulsion settles (blanks fall about 0.45 to 0.25 OD), so phases
there may be settling that blank subtraction did not cancel. Every phase
carries flags for both, and the catalog reports how many of its calls survive
without them.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

#: Pesticides delivered as oily emulsions that settle in the well.
EMULSION_PESTICIDES = ("BIFENTHRIN", "PERMETHRIN", "CISPERMETHRIN", "CYPERMETHRIN",
                       "LAMBDACYHALOTHRIN", "CYHALOTHRIN", "DELTAMETHRIN")

#: Primary shape classes, in the order the catalog lists them.
SHAPE_CLASSES = ("no_growth", "single", "single_incomplete", "single_creep",
                 "single_decline", "multiphase", "multiphase_decline", "dip_recover")


@dataclass
class PhaseSettings:
    bandwidth_h: float = 1.0
    min_points_per_bandwidth: float = 2.5
    hampel_window: int = 7
    hampel_k: float = 4.0
    rate_sd_k: float = 4.0            # threshold = rate_sd_k x SE of the slope
    min_rate: float = 0.002           # OD/h floor on the threshold
    min_growth: float = 0.05          # total OD gain below this = no growth
    min_phase_gain: float = 0.03      # OD a phase must add
    min_phase_gain_rel: float = 0.08  # ... and as a share of the total gain
    valley_frac: float = 0.5          # rate between phases must fall below this x smaller peak
    min_decline: float = 0.03         # OD a decline must lose
    min_decline_rel: float = 0.05     # ... and as a share of the peak gain
    decline_merge_gap_h: float = 2.0
    creep_rate_frac: float = 0.15
    creep_min_h: float = 10.0
    incomplete_end_frac: float = 0.3  # end rate >= this x last phase peak = still rising
    noise_ref: float = 0.01           # noise SD (OD) above which the kernel widens
    max_bandwidth_h: float = 4.0
    decline_noise_k: float = 2.0      # a decline must also lose this x the noise SD
    edge_bandwidths: float = 1.0      # events confined to this many bandwidths of either end are ignored
    ceiling_od: float = 1.0           # raw OD above which a bend may be optical
    low_signal_gain: float = 0.10     # phases adding less than this are flagged low signal


@dataclass
class Phase:
    kind: str                 # 'growth', 'creep', 'decline'
    index: int                # 1-based order among all phases
    t_start: float
    t_peak_rate: float
    t_end: float
    peak_rate: float          # OD/h (negative for a decline)
    specific_rate: float      # 1/h at the peak-rate time (dlnOD/dt), NaN at very low OD
    delta_od: float           # OD added (or lost, negative) over the phase
    od_start: float           # smoothed blanked OD
    od_end: float
    raw_od_at_event: float    # raw OD at the phase onset (for the optics flag)
    flags: List[str] = field(default_factory=list)


@dataclass
class PhaseResult:
    shape_class: str
    tags: List[str]
    phases: List[Phase]
    scores: Dict[str, float]
    t: np.ndarray
    od_smooth: np.ndarray
    rate: np.ndarray
    rate_se: np.ndarray
    threshold: float

    def phase_table(self) -> pd.DataFrame:
        rows = []
        for p in self.phases:
            d = asdict(p)
            d["flags"] = ";".join(p.flags)
            rows.append(d)
        return pd.DataFrame(rows)


# =============================================================================
# Smoothing
# =============================================================================

def hampel(y: np.ndarray, window: int = 7, k: float = 4.0) -> np.ndarray:
    """Replace points more than ``k`` robust SDs from their rolling median."""
    y = np.asarray(y, dtype=float)
    if len(y) < window:
        return y.copy()
    s = pd.Series(y)
    med = s.rolling(window, center=True, min_periods=1).median()
    mad = (s - med).abs().rolling(window, center=True, min_periods=1).median() * 1.4826
    floor = max(np.nanmedian(mad.to_numpy()), 1e-4)
    bad = (s - med).abs() > k * np.maximum(mad, floor)
    out = y.copy()
    out[bad.to_numpy()] = med.to_numpy()[bad.to_numpy()]
    return out


def local_quadratic(t: np.ndarray, y: np.ndarray, bandwidth_h: float):
    """
    Gaussian-kernel local quadratic fit at every read.

    Returns (level, slope, slope_weight_norm): ``slope_weight_norm[i]`` is the
    L2 norm of the linear weights that produce ``slope[i]``, so the slope's
    standard error is ``sigma * slope_weight_norm`` for white noise of SD sigma.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(t)
    level = np.empty(n)
    slope = np.empty(n)
    wnorm = np.empty(n)
    reach = 3.5 * bandwidth_h
    lo = np.searchsorted(t, t - reach, side="left")
    hi = np.searchsorted(t, t + reach, side="right")
    for i in range(n):
        sl = slice(lo[i], hi[i])
        d = t[sl] - t[i]
        w = np.exp(-0.5 * (d / bandwidth_h) ** 2)
        X = np.column_stack([np.ones_like(d), d, d * d])
        if len(d) < 4:
            X = X[:, :2]
        XtW = X.T * w
        A = XtW @ X
        try:
            L = np.linalg.solve(A, XtW)      # rows = weights for each coefficient
        except np.linalg.LinAlgError:
            L = np.linalg.pinv(A) @ XtW
        level[i] = L[0] @ y[sl]
        slope[i] = L[1] @ y[sl]
        wnorm[i] = np.sqrt(np.sum(L[1] ** 2))
    return level, slope, wnorm


def noise_sd(y: np.ndarray, smooth: np.ndarray) -> float:
    """Robust SD of the residuals, floored by the first-difference estimate."""
    r = y - smooth
    s1 = 1.4826 * np.median(np.abs(r - np.median(r)))
    d = np.diff(y)
    s2 = 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2) if len(d) else 0.0
    return float(max(s1, s2, 1e-4))


# =============================================================================
# Phase detection
# =============================================================================

def _runs(mask: np.ndarray) -> List[tuple]:
    """(start, end) index pairs, inclusive, of True runs."""
    out = []
    i, n = 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def _gain(rate: np.ndarray, dt: np.ndarray, a: int, b: int) -> float:
    """Net OD added by the rate between reads a and b (noise cancels; clipping would not)."""
    if b <= a:
        return 0.0
    r = rate[a:b + 1]
    return float(np.sum(0.5 * (r[1:] + r[:-1]) * dt[a:b]))


def _growth_segments(rate, dt, thr, total_gain, sigma, s: PhaseSettings):
    """Peaks of the rate, merged until every split is a real pause between real phases."""
    n = len(rate)
    peaks = [int(i) for i in find_peaks(rate, height=thr, prominence=thr)[0]]
    if not peaks:
        return []
    min_gain = max(s.min_phase_gain, s.min_phase_gain_rel * total_gain, s.decline_noise_k * sigma)

    def bounds(pk):
        cuts = [0]
        for p, q in zip(pk[:-1], pk[1:]):
            cuts.append(p + int(np.argmin(rate[p:q + 1])))
        cuts.append(n - 1)
        return cuts

    while len(peaks) > 1:
        cuts = bounds(peaks)
        gains = [_gain(rate, dt, cuts[i], cuts[i + 1]) for i in range(len(peaks))]
        worst, worst_score = None, None
        for i in range(len(peaks) - 1):
            v = rate[cuts[i + 1]]
            smaller = min(rate[peaks[i]], rate[peaks[i + 1]])
            depth_ok = v < s.valley_frac * smaller
            gain_ok = gains[i] >= min_gain and gains[i + 1] >= min_gain
            if not (depth_ok and gain_ok):
                score = min(gains[i], gains[i + 1]) / max(min_gain, 1e-9) + (v < s.valley_frac * smaller)
                if worst is None or score < worst_score:
                    worst, worst_score = i, score
        if worst is None:
            break
        keep = worst if rate[peaks[worst]] >= rate[peaks[worst + 1]] else worst + 1
        drop = worst + 1 if keep == worst else worst
        peaks.pop(drop)
    cuts = bounds(peaks)
    segs = []
    for i, pk in enumerate(peaks):
        g = _gain(rate, dt, cuts[i], cuts[i + 1])
        if g < min_gain and len(peaks) > 1:
            continue
        segs.append((cuts[i], pk, cuts[i + 1], g))
    return segs


def detect_phases(t: Sequence[float], od: Sequence[float], raw_od: Optional[Sequence[float]] = None,
                  medium: str = "", settings: Optional[PhaseSettings] = None) -> PhaseResult:
    """
    Find growth, creep and decline phases in one blanked OD trace.

    ``od`` is blank-subtracted OD (negative values allowed). ``raw_od`` is the
    well's raw OD, used only for the optical-range flag; without it the
    blanked OD stands in. ``medium`` sets the emulsion flag.
    """
    s = settings or PhaseSettings()
    t = np.asarray(t, dtype=float)
    y = np.asarray(od, dtype=float)
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    raw = np.asarray(raw_od, dtype=float)[ok] if raw_od is not None else y
    n = len(t)
    if n < 8:
        raise ValueError("need at least 8 reads")
    dt_med = float(np.median(np.diff(t)))
    bw = max(s.bandwidth_h, s.min_points_per_bandwidth * dt_med)
    yd = hampel(y, s.hampel_window, s.hampel_k)
    level, rate, wn = local_quadratic(t, yd, bw)
    sigma = noise_sd(yd, level)
    # Noisy wells get a wider kernel: the bandwidth grows with the noise SD
    # (one extra base bandwidth per noise_ref OD), up to max_bandwidth_h.
    if sigma > s.noise_ref:
        bw2 = min(s.max_bandwidth_h, bw * sigma / s.noise_ref)
        if bw2 > bw * 1.05:
            bw = bw2
            level, rate, wn = local_quadratic(t, yd, bw)
            sigma = noise_sd(yd, level)
    rate_se = sigma * wn
    thr = max(s.rate_sd_k * float(np.median(rate_se)), s.min_rate)
    dt = np.diff(t)

    n0 = max(3, n // 20)
    baseline = float(np.median(level[:n0]))
    i_peak = int(np.argmax(level))
    peak_od = float(level[i_peak])
    total_gain = peak_od - baseline
    emulsion = any(p in medium.upper() for p in EMULSION_PESTICIDES)

    scores: Dict[str, float] = {
        "baseline_od": baseline, "peak_od": peak_od, "total_gain": total_gain,
        "t_peak_od": float(t[i_peak]), "max_raw_od": float(np.nanmax(raw)),
        "noise_sd": sigma, "rate_threshold": thr, "bandwidth_h": bw,
        "max_rate": float(np.max(rate)),
    }
    if total_gain < s.min_growth:
        scores.update(n_growth_phases=0, n_decline_phases=0)
        return PhaseResult("no_growth", ["no_growth"], [], scores, t, level, rate, rate_se, thr)

    # ---- growth / creep -------------------------------------------------
    min_gain = max(s.min_phase_gain, s.min_phase_gain_rel * total_gain, s.decline_noise_k * sigma)
    edge = s.edge_bandwidths * bw
    segs = _growth_segments(rate, dt, thr, total_gain, sigma, s)
    main = max(segs, key=lambda g: g[3]) if segs else None
    # a secondary rate peak in the last bandwidth is the smoother's edge, not a phase
    segs = [g for g in segs if g is main or t[g[1]] < t[-1] - edge]
    phases: List[Phase] = []

    def flags_for(i_onset, gain_abs):
        f = []
        if raw[i_onset] >= s.ceiling_od:
            f.append("above_linear_od")
        if emulsion:
            f.append("emulsion_medium")
        if abs(gain_abs) < s.low_signal_gain:
            f.append("low_signal")
        return f

    def spec(i):
        return float(rate[i] / level[i]) if level[i] > 0.05 else float("nan")

    for a, pk, b, g in segs:
        pr = rate[pk]
        # onset/end: where the rate crosses 10 % of the phase peak, inside the segment
        lvl = 0.1 * pr
        on = a + int(np.argmax(rate[a:pk + 1] >= lvl)) if pk > a else a
        tail = rate[pk:b + 1] < lvl
        end = pk + int(np.argmax(tail)) if tail.any() else b
        dur = t[end] - t[on]
        kind = "growth"
        if main is not None and (a, pk, b, g) != main and pr < s.creep_rate_frac * rate[main[1]] and dur >= s.creep_min_h:
            kind = "creep"
        phases.append(Phase(kind, 0, float(t[on]), float(t[pk]), float(t[end]), float(pr), spec(pk),
                            float(g), float(level[on]), float(level[end]), float(raw[on]), flags_for(on, g)))

    # ---- decline --------------------------------------------------------
    min_loss = max(s.min_decline, s.min_decline_rel * total_gain, s.decline_noise_k * sigma)
    runs = _runs(rate < -thr)
    merged: List[list] = []
    for a, b in runs:
        if merged and t[a] - t[merged[-1][1]] <= s.decline_merge_gap_h:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    t_first_growth = min((p.t_peak_rate for p in phases), default=np.inf)
    seen = set()
    for a, b in merged:
        if t[b] <= t_first_growth:
            continue          # a fall before growth starts is settling or an edge effect, not a decline
        # extend to where the rate crosses zero on each side
        while a > 0 and rate[a - 1] < 0:
            a -= 1
        while b < n - 1 and rate[b + 1] < 0:
            b += 1
        if (a, b) in seen:
            continue          # two runs inside one stretch of falling OD
        seen.add((a, b))
        loss = float(level[a] - level[b])
        if loss < min_loss or t[a] >= t[-1] - edge:
            continue
        pk = a + int(np.argmin(rate[a:b + 1]))
        # report onset/end where the fall reaches 10 % of its steepest rate,
        # as for growth; the zero-crossing extent above only sizes the loss
        lvl = 0.1 * rate[pk]
        on = a + int(np.argmax(rate[a:pk + 1] <= lvl))
        tail = rate[pk:b + 1] > lvl
        b_rep = pk + int(np.argmax(tail)) if tail.any() else b
        a = on
        loss_rep = float(level[a] - level[b_rep])
        b = b_rep
        loss = max(loss_rep, 0.0) if loss_rep > 0 else loss
        phases.append(Phase("decline", 0, float(t[a]), float(t[pk]), float(t[b]), float(rate[pk]), spec(pk),
                            -loss, float(level[a]), float(level[b]), float(raw[a]), flags_for(a, loss)))

    # ---- slow rise after the last event ---------------------------------
    # A creep or a recovery can be too flat to make a rate peak. If the
    # smoothed OD rises by a phase's worth after the last growth phase or
    # decline has ended, record that rise as a phase of its own.
    if phases:
        t_last = max(p.t_end for p in phases)
        j0 = int(np.searchsorted(t, t_last))
        # start where the rate has actually reached the noise floor, so the
        # slow tail of the phase before is not counted as a new rise
        flat = np.nonzero(rate[j0:] < thr)[0]
        j0 = j0 + int(flat[0]) if len(flat) else len(t) - 1
        j_end = int(np.searchsorted(t, t[-1] - edge))
        if j_end - j0 > 3:
            seg = level[j0:j_end + 1]
            j1 = j0 + int(np.argmax(seg))
            j_lo = j0 + int(np.argmin(level[j0:j1 + 1]))
            rise = float(level[j1] - level[j_lo])
            if rise >= max(min_gain, s.min_growth) and t[j1] - t[j_lo] >= 2 * bw:
                pk = j_lo + int(np.argmax(rate[j_lo:j1 + 1]))
                main_rate = max((p.peak_rate for p in phases if p.kind == "growth"), default=np.inf)
                dur = t[j1] - t[j_lo]
                kind = "creep" if (rate[pk] < s.creep_rate_frac * main_rate and dur >= s.creep_min_h) else "growth"
                phases.append(Phase(kind, 0, float(t[j_lo]), float(t[pk]), float(t[j1]), float(rate[pk]), spec(pk),
                                    rise, float(level[j_lo]), float(level[j1]), float(raw[j_lo]), flags_for(j_lo, rise)))

    phases.sort(key=lambda p: p.t_start)
    for i, p in enumerate(phases, 1):
        p.index = i

    # ---- classes and scores ---------------------------------------------
    growth = [p for p in phases if p.kind == "growth"]
    creep = [p for p in phases if p.kind == "creep"]
    decl = [p for p in phases if p.kind == "decline"]
    tags: List[str] = []
    if len(growth) >= 2:
        tags.append("multiphase")
    if creep:
        tags.append("creep")
    if decl:
        tags.append("decline")
        first_decl = decl[0].t_start
        if any(p.t_start > first_decl for p in growth + creep):
            tags.append("recovery")
    last = max(growth + creep, key=lambda p: p.t_start) if (growth or creep) else None
    end_rate = float(np.median(rate[-max(3, n // 40):]))
    if last is not None and end_rate >= max(thr, s.incomplete_end_frac * last.peak_rate) and not decl:
        tags.append("incomplete")

    if "recovery" in tags:
        cls = "dip_recover"
    elif "multiphase" in tags:
        cls = "multiphase_decline" if "decline" in tags else "multiphase"
    elif "decline" in tags:
        cls = "single_decline"
    elif "creep" in tags:
        cls = "single_creep"
    elif "incomplete" in tags:
        cls = "single_incomplete"
    else:
        cls = "single"

    gp = sorted(growth + creep, key=lambda p: p.t_start)
    first = gp[0] if gp else None
    later = gp[1:]
    later_gain = sum(p.delta_od for p in later)
    grown = sum(p.delta_od for p in gp)
    post = level[i_peak:]
    max_loss = float(peak_od - np.min(post)) if len(post) else 0.0
    scores.update({
        "n_growth_phases": len(growth),
        "n_creep_phases": len(creep),
        "n_decline_phases": len(decl),
        "phase1_rate": first.peak_rate if first else np.nan,
        "phase1_specific_rate": first.specific_rate if first else np.nan,
        "phase1_gain": first.delta_od if first else np.nan,
        "phase1_end_h": first.t_end if first else np.nan,
        "phase2_onset_h": later[0].t_start if later else np.nan,
        "phase2_rate": later[0].peak_rate if later else np.nan,
        "phase2_specific_rate": later[0].specific_rate if later else np.nan,
        "phase2_gain": later[0].delta_od if later else np.nan,
        "phase2_rate_ratio": (later[0].peak_rate / first.peak_rate) if later and first else np.nan,
        "later_gain_share": (later_gain / grown) if grown > 0 else np.nan,
        "valley_depth": _valley_depth(rate, t, gp),
        "decline_onset_h": decl[0].t_start if decl else np.nan,
        "decline_rate": min(p.peak_rate for p in decl) if decl else np.nan,
        "decline_loss": sum(-p.delta_od for p in decl) if decl else 0.0,
        "decline_frac": max_loss / total_gain if total_gain > 0 else np.nan,
        "end_rate": end_rate,
        "end_rate_frac": end_rate / last.peak_rate if last is not None and last.peak_rate > 0 else np.nan,
        "events_above_linear_od": sum("above_linear_od" in p.flags for p in phases[1:]),
    })
    return PhaseResult(cls, tags, phases, scores, t, level, rate, rate_se, thr)


def _valley_depth(rate, t, gp) -> float:
    """1 - (lowest rate between the first two phases / smaller of their peak rates)."""
    if len(gp) < 2:
        return np.nan
    a, b = gp[0], gp[1]
    m = (t >= a.t_peak_rate) & (t <= b.t_peak_rate)
    if not m.any():
        return np.nan
    v = float(np.min(rate[m]))
    return 1.0 - v / min(a.peak_rate, b.peak_rate)


def explainable_class(res: PhaseResult) -> str:
    """
    The class with every optics- or emulsion-flagged secondary event removed:
    what is left if each bend above the linear range, and every event in a
    settling medium, is treated as an artefact. ``no_growth`` and ``single``
    pass through.
    """
    if res.shape_class in ("no_growth", "single", "single_incomplete"):
        return res.shape_class
    gp = sorted([p for p in res.phases if p.kind in ("growth", "creep")], key=lambda p: p.t_start)
    keep_first = gp[0] if gp else None
    clean = [p for p in res.phases if p is keep_first or not
             ({"above_linear_od", "emulsion_medium"} & set(p.flags))]
    growth = [p for p in clean if p.kind == "growth"]
    creep = [p for p in clean if p.kind == "creep"]
    decl = [p for p in clean if p.kind == "decline"]
    if decl and any(p.t_start > decl[0].t_start for p in growth + creep):
        return "dip_recover"
    if len(growth) >= 2:
        return "multiphase_decline" if decl else "multiphase"
    if decl:
        return "single_decline"
    if creep:
        return "single_creep"
    return "single"
