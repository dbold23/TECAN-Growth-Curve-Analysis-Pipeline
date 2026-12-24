"""
Plate-aware quality control: checks on the raw wells before any curve is fitted.

A classifier that sees one blank-subtracted, replicate-averaged curve cannot
see the faults that live in the *other* wells: a blank that grew, one
replicate that never got cells, a lone contaminated replicate, an incubator
that drifted, edge wells that evaporated. This module looks at every well of
the plate and returns

* a **per-well table** (:func:`well_features`): position, role, baseline,
  rise, settling, noise -- reusable by any analysis that needs well-level data;
* **flags** at four levels (well, condition, media, plate), each with a
  severity (``info`` < ``warn`` < ``fail``), the value it saw, the threshold,
  and the action taken;
* **corrections** for the faults that can be repaired: a contaminated blank is
  dropped (or, when no clean blank is left, replaced by its own level before
  it grew), a dead replicate is left out of the average, and a curve whose
  second growth phase is the larger one gets its first phase as the fit window;
* a **condition verdict** (``pass`` / ``corrected`` / ``fail``) that
  :func:`analyze_plate_qc` folds into the existing GOOD/BAD call.

Thresholds live in :class:`QCSettings`; their defaults were set on the
eleven committed plates and the synthetic benchmark (see
``docs/PLATE_QC.md`` for the numbers behind each one).

Typical use::

    from tecan_growth.catalog import load_catalog
    from tecan_growth.plateqc import run_plate_qc, analyze_plate_qc
    b = load_catalog(groups=["G2"])[0]
    report = run_plate_qc(b.run, b.key, blank_map=b.blank_map, plate_id=b.plate_id)
    print(report.to_markdown())
    results = analyze_plate_qc(b.run, b.key, blank_map=b.blank_map)   # PlateResults with qc_* columns
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .io import PlateRun
from .plate import PlateKey, well_sort_key
from .preprocess import ProcessedPlate, curve_id as make_curve_id, preprocess_plate

SEVERITY_ORDER = {"info": 0, "warn": 1, "fail": 2}

FLAG_COLUMNS = ["level", "target", "check", "severity", "value", "threshold", "message", "action"]


@dataclass
class QCSettings:
    """Thresholds of every plate check (OD in absorbance units, time in hours)."""
    baseline_h: float = 1.0             # opening segment that defines a well's baseline
    smooth_points: int = 5              # rolling-median window for rise/settling
    # blanks
    blank_growth_od: float = 0.10       # a blank rising more than this above its baseline grew: fail
    blank_watch_od: float = 0.05        # ... more than this: warn
    blank_settle_od: float = 0.05       # a blank falling more than this is settling (emulsion): info
    blank_disagree_od: float = 0.05     # mean |difference| from the media's other blanks: warn
    # inoculum / starting level
    start_offset_od: float = 0.12       # sample baseline above its blank's baseline ...
    start_offset_frac: float = 0.13     # ... and that offset as a fraction of the well's final level: fail
    # replicates
    dead_rise_od: float = 0.05          # a well rising less than this did not grow ...
    dead_rise_rel: float = 0.10         # ... nor did one rising less than this fraction of its replicates
    rep_gap_od: float = 0.15            # replicate rise gap that counts as disagreement (absolute) ...
    rep_gap_rel: float = 0.5            # ... and relative to the larger rise
    rep_lag_frac: float = 0.25          # time-to-half-rise gap, as a fraction of the run: warn
    late_onset_frac: float = 0.5        # growth reaching half its rise after this fraction of the run ...
    late_onset_min_h: float = 36.0      # ... and after this many hours is "late" (possible contamination)
    # position
    edge_drift_od: float = 0.05         # a non-growing edge well drifting up more than interior ones: warn
    gradient_rel: float = 0.15          # row/column effect on rise (relative) worth reporting
    # temperature and timing
    temp_warmup_h: float = 0.5          # ignore the first half hour (the incubator is warming up)
    temp_tolerance_c: float = 1.0       # allowed deviation from the run's median temperature
    temp_range_c: float = 2.0           # total range after warm-up that triggers a warning
    temp_outside_frac: float = 0.05     # fraction of the run outside tolerance that triggers a warning
    interval_jitter: float = 0.10       # read-interval deviation from the median that counts as a gap
    # multi-phase growth
    phase_slope_frac: float = 0.15      # slope threshold, as a fraction of the steepest slope
    phase_min_rise_od: float = 0.05     # a growth phase must add at least this much ...
    phase_min_rise_rel: float = 0.15    # ... and this fraction of the curve's total rise
    phase_smooth_h: float = 1.5         # smoothing window for the slope, in hours
    phase_min_gap_h: float = 1.5        # slow stretch between two phases
    refit_first_phase: bool = True      # fit the first phase when the second one is larger

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# =============================================================================
# Per-well features (reusable)
# =============================================================================

def _baseline_n(time_h: np.ndarray, hours: float) -> int:
    dt = float(np.nanmedian(np.diff(time_h))) if len(time_h) > 1 else 1.0
    return int(max(3, min(len(time_h), round(hours / dt) if dt > 0 else 3)))


def _smooth(x: np.ndarray, k: int) -> np.ndarray:
    return pd.Series(x).rolling(k, center=True, min_periods=1).median().to_numpy()


def well_position(well: str) -> Tuple[str, int]:
    return well[0], int(well[1:])


def well_long(run: PlateRun, key: PlateKey, plate_id: Optional[str] = None) -> pd.DataFrame:
    """
    Every keyed well as a long table: ``plate_id, well, row, col, media, strain,
    role, curve_id, time_h, od_raw`` (one row per well per read).
    """
    t = key.table[key.table.in_use]
    frames = []
    for r in t.itertuples():
        if r.well not in run.wells.columns:
            continue
        row, col = well_position(r.well)
        frames.append(pd.DataFrame({
            "plate_id": plate_id, "well": r.well, "row": row, "col": col, "media": r.media, "strain": r.strain,
            "role": "blank" if r.is_blank else "sample",
            "curve_id": None if r.is_blank else make_curve_id(r.media, r.strain),
            "time_h": run.time_h, "od_raw": run.wells[r.well].to_numpy(dtype=float),
        }))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def well_features(run: PlateRun, key: PlateKey, settings: Optional[QCSettings] = None,
                  plate_id: Optional[str] = None) -> pd.DataFrame:
    """
    One row per keyed well with model-free summaries of its raw trace.

    Columns: ``plate_id, well, row, col, is_edge, role, media, strain, curve_id,
    baseline`` (median of the first ``baseline_h``), ``od_max`` (smoothed),
    ``rise`` (smoothed max minus baseline), ``t_max_h``, ``end_change`` (last
    smoothed value minus baseline; negative = settling), ``min_change``,
    ``t_half_h`` (first time half the rise is reached), ``auc`` (area above
    baseline, OD*h), ``noise`` (median absolute read-to-read jump of the
    residual from the smoothed trace), ``n_missing``.
    """
    s = settings or QCSettings()
    time_h = np.asarray(run.time_h, dtype=float)
    nb = _baseline_n(time_h, s.baseline_h)
    rows_all = sorted({w[0] for w in run.wells.columns} | set("ABCDEFGH"))
    cols_all = sorted({int(w[1:]) for w in run.wells.columns} | set(range(1, 13)))
    edge_rows = {rows_all[0], rows_all[-1]}
    edge_cols = {cols_all[0], cols_all[-1]}
    out = []
    for r in key.table[key.table.in_use].itertuples():
        if r.well not in run.wells.columns:
            continue
        x = run.wells[r.well].to_numpy(dtype=float)
        ok = np.isfinite(x)
        xs = _smooth(x, s.smooth_points)
        base = float(np.nanmedian(x[:nb]))
        fin = np.where(np.isfinite(xs))[0]
        if len(fin) == 0:
            continue
        i_max = int(np.nanargmax(xs))
        rise = float(xs[i_max] - base)
        half = np.where(xs - base >= 0.5 * rise)[0] if rise > 0 else np.array([], dtype=int)
        resid = x[ok] - xs[ok]
        row, col = well_position(r.well)
        out.append({
            "plate_id": plate_id, "well": r.well, "row": row, "col": col,
            "is_edge": row in edge_rows or col in edge_cols,
            "role": "blank" if r.is_blank else "sample", "media": r.media, "strain": r.strain,
            "curve_id": None if r.is_blank else make_curve_id(r.media, r.strain),
            "baseline": base, "od_max": float(xs[i_max]), "rise": rise, "t_max_h": float(time_h[i_max]),
            "end_change": float(xs[fin[-1]] - base), "min_change": float(np.nanmin(xs) - base),
            "t_half_h": float(time_h[half[0]]) if len(half) else np.nan,
            "auc": float(np.trapezoid(np.nan_to_num(xs - base), time_h)) if hasattr(np, "trapezoid")
            else float(np.trapz(np.nan_to_num(xs - base), time_h)),
            "noise": float(np.median(np.abs(np.diff(resid)))) if len(resid) > 2 else np.nan,
            "n_missing": int((~ok).sum()),
        })
    df = pd.DataFrame(out)
    df.attrs["t0"] = float(time_h[0]) if len(time_h) else 0.0
    if len(df):
        df = df.sort_values("well", key=lambda c: c.map(well_sort_key)).reset_index(drop=True)
    return df


# =============================================================================
# Report container
# =============================================================================

@dataclass
class PlateQCReport:
    plate_id: Optional[str]
    settings: QCSettings
    wells: pd.DataFrame                 # well_features + qc_status, qc_flags
    flags: pd.DataFrame                 # FLAG_COLUMNS
    conditions: pd.DataFrame            # curve_id, media, strain, wells, wells_used, wells_excluded, qc_status, qc_flags, qc_reason, blank_action, window_end_h
    blanks: pd.DataFrame                # media, blank_wells, clean_wells, action, onset_h
    plate: Dict[str, Any]               # temperature, timing, edge, gradient summaries
    blank_map: Dict[str, List[str]] = field(default_factory=dict)
    blank_vectors: Dict[str, np.ndarray] = field(default_factory=dict)
    exclude_wells: List[str] = field(default_factory=list)

    # ------------------------------------------------------------- helpers
    def flags_for(self, level: Optional[str] = None, severity: Optional[str] = None) -> pd.DataFrame:
        f = self.flags
        if level:
            f = f[f.level == level]
        if severity:
            f = f[f.severity.map(SEVERITY_ORDER) >= SEVERITY_ORDER[severity]]
        return f

    @property
    def status(self) -> str:
        if self.flags.empty:
            return "pass"
        return max(self.flags.severity, key=SEVERITY_ORDER.get)

    def corrected_preprocess(self, run: PlateRun, key: PlateKey, **kwargs) -> ProcessedPlate:
        """Blank subtraction and replicate averaging with every QC correction applied."""
        return preprocess_plate(run, key, blank_map=self.blank_map or None, exclude_wells=self.exclude_wells,
                                blank_vectors=self.blank_vectors or None, **kwargs)

    def to_markdown(self) -> str:
        L = [f"# Plate QC report{(' - ' + self.plate_id) if self.plate_id else ''}", ""]
        n_fail = int((self.conditions.qc_status == "fail").sum())
        n_corr = int((self.conditions.qc_status == "corrected").sum())
        L.append(f"Overall: **{self.status}**. {len(self.conditions)} conditions: "
                 f"{len(self.conditions) - n_fail - n_corr} pass, {n_corr} corrected, {n_fail} fail.")
        L.append("")
        temp = self.plate.get("temperature") or {}
        if temp.get("available"):
            L.append(f"Temperature: median {temp['median_c']:.1f} C, range {temp['min_c']:.1f}-{temp['max_c']:.1f} C "
                     f"after warm-up, {100 * temp['frac_outside']:.1f} % of reads outside +/-{self.settings.temp_tolerance_c:g} C.")
        else:
            L.append("Temperature: not recorded in this file.")
        tm = self.plate.get("timing") or {}
        if tm:
            L.append(f"Reads: {tm['n_reads']} every {tm['interval_min']:.1f} min over {tm['duration_h']:.1f} h; "
                     f"{tm['n_gaps']} irregular interval(s).")
        edge = self.plate.get("edge") or {}
        if edge.get("n_pairs"):
            L.append(f"Edge vs interior replicates: median rise ratio {edge['median_ratio']:.2f} over {edge['n_pairs']} "
                     f"condition(s) with both (edge lower in {edge['n_edge_lower']}).")
        L.append("")
        if len(self.blanks):
            L.append("## Blanks")
            L.append("")
            L.append("| media | blank wells | action | clean wells |")
            L.append("|---|---|---|---|")
            for b in self.blanks.itertuples():
                L.append(f"| {b.media} | {', '.join(b.blank_wells) or '-'} | {b.action} | {', '.join(b.clean_wells) or '-'} |")
            L.append("")
        bad = self.flags_for(severity="warn")
        if len(bad):
            L.append("## Flags (warn and fail)")
            L.append("")
            L.append("| level | target | check | severity | message |")
            L.append("|---|---|---|---|---|")
            for f in bad.itertuples():
                L.append(f"| {f.level} | {f.target} | {f.check} | {f.severity} | {f.message} |")
            L.append("")
        return "\n".join(L)


# =============================================================================
# Checks
# =============================================================================

def _flag(flags: List[Dict[str, Any]], level, target, check, severity, value, threshold, message, action=""):
    flags.append({"level": level, "target": target, "check": check, "severity": severity,
                  "value": None if value is None else float(value),
                  "threshold": None if threshold is None else float(threshold),
                  "message": message, "action": action})


def _onset(time_h, x, base, level, k) -> Optional[float]:
    xs = _smooth(x, k)
    idx = np.where(xs - base > level)[0]
    return float(time_h[idx[0]]) if len(idx) else None


def check_blanks(run: PlateRun, key: PlateKey, feats: pd.DataFrame, s: QCSettings,
                 blank_map: Optional[Dict[str, List[str]]], flags: List[Dict[str, Any]]):
    """Blank wells tracked over time; returns (blank table, corrected blank_map, blank_vectors)."""
    time_h = np.asarray(run.time_h, dtype=float)
    nb = _baseline_n(time_h, s.baseline_h)
    fb = feats[feats.role == "blank"].set_index("well")
    bad_wells: Dict[str, float] = {}
    for w, r in fb.iterrows():
        if r.rise >= s.blank_growth_od:
            onset = _onset(time_h, run.wells[w].to_numpy(float), r.baseline, s.blank_watch_od, s.smooth_points)
            bad_wells[w] = onset if onset is not None else float(time_h[0])
            _flag(flags, "well", w, "blank_growth", "fail", r.rise, s.blank_growth_od,
                  f"Blank {w} ({r.media}) rose {r.rise:.2f} OD above its start"
                  + (f" from {onset:.1f} h" if onset is not None else "") + ": contaminated, not used as a blank",
                  "drop_blank")
        elif r.rise >= s.blank_watch_od:
            _flag(flags, "well", w, "blank_drift_up", "warn", r.rise, s.blank_watch_od,
                  f"Blank {w} ({r.media}) rose {r.rise:.3f} OD: watch for contamination or evaporation")
        if r.end_change <= -s.blank_settle_od:
            _flag(flags, "well", w, "blank_settling", "info", r.end_change, -s.blank_settle_od,
                  f"Blank {w} ({r.media}) fell {-r.end_change:.2f} OD over the run (emulsion settling); "
                  "samples in this media inherit the same fall")

    # which blanks serve which media
    used = key.table[key.table.in_use]
    sample_media = list(dict.fromkeys(used[~used.is_blank].media))
    served: Dict[str, List[str]] = {}
    for m in sample_media:
        if blank_map is not None and m in blank_map:
            served[m] = [w for w in blank_map[m] if w in fb.index]
        else:
            served[m] = [w for w in key.blank_wells(m) if w in fb.index]

    # disagreement among a media's clean blanks (a grown blank is already flagged)
    for m, ws in served.items():
        ws = [w for w in ws if w not in bad_wells]
        if len(ws) < 3:
            continue
        mat = run.wells[ws].to_numpy(float)
        for j, w in enumerate(ws):
            others = np.delete(mat, j, axis=1)
            d = float(np.nanmean(np.abs(mat[:, j] - np.nanmedian(others, axis=1))))
            if d > s.blank_disagree_od:
                _flag(flags, "well", w, "blank_disagrees", "warn", d, s.blank_disagree_od,
                      f"Blank {w} differs from the other {m} blank(s) by {d:.3f} OD on average")

    # settling mismatch: a blank that falls faster than the samples beside it
    # turns its fall into apparent growth of every sample in the media
    smp = feats[feats.role == "sample"]
    for m, ws in served.items():
        ws = [w for w in ws if w not in bad_wells]
        if not ws:
            continue
        b_fall = float(np.median(fb.loc[ws, "end_change"]))
        flat = smp[(smp.media == m) & (smp.rise < s.dead_rise_od)]
        if len(flat) >= 2 and b_fall <= -s.blank_watch_od:
            s_fall = float(np.median(flat.end_change))
            gap = s_fall - b_fall
            if gap >= s.blank_watch_od:
                _flag(flags, "media", m, "blank_settling_mismatch", "warn", gap, s.blank_watch_od,
                      f"{m}: blanks fall {-b_fall:.3f} OD over the run but its non-growing sample wells fall only "
                      f"{-s_fall:.3f}; blank subtraction adds about {gap:.3f} OD of false growth to every sample "
                      "(rises this small are not evidence of growth)")
        if len(ws) >= 2:
            falls = fb.loc[ws, "end_change"]
            if falls.min() <= -s.blank_settle_od and falls.max() < 0 and falls.min() / falls.max() >= 1.5:
                _flag(flags, "media", m, "blank_settling_spread", "info", float(falls.min() / falls.max()), 1.5,
                      f"{m}: its blanks settle unevenly ({', '.join(f'{w} {v:+.3f}' for w, v in falls.items())} OD); "
                      "the blank correction is uncertain by about the difference")

    new_map: Dict[str, List[str]] = {}
    vectors: Dict[str, np.ndarray] = {}
    rows = []
    for m, ws in served.items():
        clean = [w for w in ws if w not in bad_wells]
        dropped = [w for w in ws if w in bad_wells]
        action, onset = "kept", None
        if not ws:
            action = "none available"
        elif dropped and clean:
            action = f"dropped {', '.join(dropped)}"
            new_map[m] = clean
            _flag(flags, "media", m, "blank_replaced", "warn", len(dropped), None,
                  f"{m}: contaminated blank(s) {', '.join(dropped)} left out; blanked with {', '.join(clean)}",
                  "drop_blank")
        elif dropped and not clean:
            # No clean blank: hold each blank at its own level before it grew.
            onset = min(bad_wells[w] for w in dropped)
            pre = time_h < onset
            if pre.sum() < nb:
                pre = np.zeros_like(pre); pre[:nb] = True
            level = float(np.nanmedian(run.wells[dropped].to_numpy(float)[pre]))
            vectors[m] = np.full(len(time_h), level)
            action = f"rebuilt from pre-growth level of {', '.join(dropped)} ({level:.3f} OD, before {onset:.1f} h)"
            _flag(flags, "media", m, "blank_rebuilt", "warn", level, None,
                  f"{m}: every blank grew ({', '.join(dropped)}); blank held at its level before {onset:.1f} h. "
                  "Settling or drift after that point is not corrected", "rebuild_blank")
        else:
            new_map[m] = ws
        rows.append({"media": m, "blank_wells": ws, "clean_wells": clean, "action": action, "onset_h": onset})
    if blank_map:
        for m, ws in blank_map.items():
            new_map.setdefault(m, list(ws))
    return pd.DataFrame(rows), new_map, vectors


def check_starts(feats: pd.DataFrame, blank_base: Dict[str, float], s: QCSettings, flags) -> Dict[str, List[str]]:
    """Sample wells that start far above their blank (contamination or a heavy inoculum)."""
    hits: Dict[str, List[str]] = {}
    for r in feats[feats.role == "sample"].itertuples():
        bb = blank_base.get(r.media)
        if bb is None or not np.isfinite(bb):
            continue
        off = r.baseline - bb
        if off >= s.start_offset_od:
            frac = off / max(r.rise + off, 1e-9)
            if frac >= s.start_offset_frac:
                hits.setdefault(r.curve_id, []).append(r.well)
                why = ("contaminated or over-inoculated" if r.rise >= s.rep_gap_od
                       else "and never grows: cloudier medium, precipitate or a wrong blank")
                _flag(flags, "well", r.well, "high_start", "warn", off, s.start_offset_od,
                      f"{r.well} ({r.curve_id}) starts {off:.3f} OD above its blank, "
                      f"{100 * frac:.0f} % of its final level, {why}")
            else:
                _flag(flags, "well", r.well, "high_start", "info", off, s.start_offset_od,
                      f"{r.well} ({r.curve_id}) starts {off:.3f} OD above its blank (small next to its growth)")
    return hits


def check_replicates(feats: pd.DataFrame, s: QCSettings, duration_h: float, flags) -> Dict[str, Dict[str, Any]]:
    """Replicate agreement per condition; returns {curve_id: {'exclude': [...], 'fail': reason or None, ...}}."""
    out: Dict[str, Dict[str, Any]] = {}
    smp = feats[feats.role == "sample"]
    for cid, g in smp.groupby("curve_id", sort=False):
        res = {"exclude": [], "fail": None, "warn": []}
        out[cid] = res
        if len(g) < 2:
            continue
        rise = g.set_index("well").rise.clip(lower=0)

        def disagree(a, b):
            hi, lo = max(a, b), min(a, b)
            return (hi - lo) >= s.rep_gap_od and (hi - lo) >= s.rep_gap_rel * hi

        if len(g) == 2:
            a, b = rise.iloc[0], rise.iloc[1]
            if disagree(a, b):
                res["fail"] = f"its two wells disagree ({a:.2f} vs {b:.2f} OD rise) and neither can be preferred"
                _flag(flags, "condition", cid, "replicates_discordant", "fail", abs(a - b), s.rep_gap_od,
                      f"{cid}: {res['fail']}")
            continue
        t_half = g.set_index("well").t_half_h
        t_first = float(feats.attrs.get("t0", 0.0))

        def late_onset(ws):
            cut = max(s.late_onset_frac * duration_h, s.late_onset_min_h)
            return bool(duration_h > 0 and np.all(t_half[list(ws)] - t_first >= cut))

        med = float(rise.median())
        dev = (rise - med).abs()
        w_out = dev.idxmax()
        others = rise.drop(w_out)
        others_agree = all(not disagree(x, y) for i, x in enumerate(others) for y in list(others)[i + 1:])
        ref = float(others.median())
        if disagree(rise[w_out], ref) and others_agree:
            dead_cut = max(s.dead_rise_od, s.dead_rise_rel * ref)
            if rise[w_out] < ref and rise[w_out] >= dead_cut:
                res["warn"].append("low_outlier")
                _flag(flags, "well", w_out, "replicate_outlier_low", "warn", rise[w_out], ref,
                      f"{cid}: well {w_out} grew less ({rise[w_out]:.2f} OD) than its replicates ({ref:.2f}); kept")
            elif rise[w_out] < ref and late_onset(others.index):
                res["fail"] = (f"well {w_out} stayed flat while {', '.join(others.index)} grew only late "
                               f"(half their rise after {max(s.late_onset_frac * duration_h, s.late_onset_min_h):.0f} h): "
                               "late contamination cannot be ruled out")
                _flag(flags, "condition", cid, "replicate_late_growth", "fail", rise[w_out], ref, f"{cid}: {res['fail']}")
            elif rise[w_out] < ref:
                res["exclude"].append(w_out)
                _flag(flags, "well", w_out, "replicate_dropout", "warn", rise[w_out], ref,
                      f"{cid}: well {w_out} rose {rise[w_out]:.2f} OD while its replicates rose {ref:.2f}; "
                      "left out of the average (no cells, or a failed well)", "exclude_well")
            elif ref < s.dead_rise_od:
                res["fail"] = (f"only well {w_out} grew ({rise[w_out]:.2f} OD); "
                               f"{len(others)} replicate(s) stayed flat ({', '.join(f'{v:.2f}' for v in others)})")
                _flag(flags, "condition", cid, "replicate_lone_grower", "fail", rise[w_out], ref,
                      f"{cid}: {res['fail']}: contamination of one well, or growth that did not reproduce")
            else:
                res["exclude"].append(w_out)
                _flag(flags, "well", w_out, "replicate_outlier_high", "warn", rise[w_out], ref,
                      f"{cid}: well {w_out} rose {rise[w_out]:.2f} OD against {ref:.2f} in its replicates; "
                      "left out of the average", "exclude_well")
        elif not others_agree and disagree(rise.max(), rise.min()):
            res["fail"] = "its wells disagree with no majority (" + ", ".join(f"{v:.2f}" for v in rise) + " OD rise)"
            _flag(flags, "condition", cid, "replicates_discordant", "fail", float(rise.max() - rise.min()),
                  s.rep_gap_od, f"{cid}: {res['fail']}")
        # timing agreement among the wells that grew
        grew = g[(g.rise >= s.rep_gap_od) & ~g.well.isin(res["exclude"])]
        if len(grew) >= 2 and duration_h > 0:
            spread = float(grew.t_half_h.max() - grew.t_half_h.min())
            if spread >= s.rep_lag_frac * duration_h:
                res["warn"].append("timing")
                _flag(flags, "condition", cid, "replicate_timing", "warn", spread, s.rep_lag_frac * duration_h,
                      f"{cid}: replicates reach half their rise {spread:.1f} h apart")
    return out


def detect_phases(time_h: np.ndarray, od: np.ndarray, s: QCSettings) -> Dict[str, Any]:
    """
    Growth bursts in one (blanked) curve: stretches whose smoothed slope stays
    above ``phase_slope_frac`` of the steepest slope, merged across gaps shorter
    than ``phase_min_gap_h`` and kept when they add ``phase_min_rise_od``.
    Returns ``{'phases': [(t_start, t_end, rise), ...], 'second_larger': bool, 'window_end_index': int|None}``.
    """
    t = np.asarray(time_h, float)
    y = np.asarray(od, float)
    ok = np.isfinite(y) & np.isfinite(t)
    t, y = t[ok], y[ok]
    out = {"phases": [], "second_larger": False, "window_end_index": None}
    if len(y) < 15:
        return out
    dt = float(np.median(np.diff(t)))
    k = int(max(s.smooth_points, round(s.phase_smooth_h / dt) if dt > 0 else s.smooth_points))
    ys = pd.Series(_smooth(y, k)).rolling(k, center=True, min_periods=1).mean().to_numpy()
    d = np.gradient(ys, t)
    dmax = float(np.nanmax(d))
    if not np.isfinite(dmax) or dmax <= 0:
        return out
    above = d > s.phase_slope_frac * dmax
    runs, i = [], 0
    while i < len(above):
        if above[i]:
            j = i
            while j + 1 < len(above) and above[j + 1]:
                j += 1
            runs.append([i, j])
            i = j + 1
        else:
            i += 1
    merged: List[List[int]] = []
    for r in runs:
        if merged and t[r[0]] - t[merged[-1][1]] < s.phase_min_gap_h:
            merged[-1][1] = r[1]
        else:
            merged.append(list(r))
    total = float(np.nanmax(ys) - np.nanmin(ys[: max(3, len(ys) // 20)]))
    min_rise = max(s.phase_min_rise_od, s.phase_min_rise_rel * total)
    phases = [(a, b, float(ys[b] - ys[a])) for a, b in merged if ys[b] - ys[a] >= min_rise]
    out["phases"] = [(float(t[a]), float(t[b]), r) for a, b, r in phases]
    if len(phases) >= 2:
        first = phases[0][2]
        later = sum(p[2] for p in phases[1:])
        if later > first:
            out["second_larger"] = True
            # keep the first phase plus a short plateau before the second starts
            a1, b1 = phases[0][0], phases[0][1]
            a2 = phases[1][0]
            end = min(b1 + max(3, (a2 - b1) // 2), a2 - 1, len(y) - 1)
            out["window_end_index"] = int(end)
            out["window_end_h"] = float(t[end])
    return out


def check_temperature(run: PlateRun, s: QCSettings, flags) -> Dict[str, Any]:
    temp = run.temperature_c
    if temp is None or not np.isfinite(np.asarray(temp, float)).any():
        return {"available": False}
    t = np.asarray(run.time_h, float)
    x = np.asarray(temp, float)
    keep = (t >= t[0] + s.temp_warmup_h) & np.isfinite(x)
    if keep.sum() < 3:
        keep = np.isfinite(x)
    xk = x[keep]
    med = float(np.median(xk))
    outside = np.abs(xk - med) > s.temp_tolerance_c
    info = {"available": True, "median_c": med, "min_c": float(xk.min()), "max_c": float(xk.max()),
            "sd_c": float(xk.std()), "frac_outside": float(outside.mean()),
            "warmup_start_c": float(x[np.isfinite(x)][0]),
            "target_c": run.metadata.get("target_temperature_c")}
    rng = info["max_c"] - info["min_c"]
    if rng > s.temp_range_c or info["frac_outside"] > s.temp_outside_frac:
        worst = float(t[keep][np.argmax(np.abs(xk - med))])
        _flag(flags, "plate", "temperature", "temperature_unstable", "warn", rng, s.temp_range_c,
              f"Temperature ranged {info['min_c']:.1f}-{info['max_c']:.1f} C after warm-up "
              f"({100 * info['frac_outside']:.0f} % of reads more than {s.temp_tolerance_c:g} C from {med:.1f} C; "
              f"worst at {worst:.1f} h): growth rates near that time are suspect")
    return info


def check_timing(run: PlateRun, s: QCSettings, flags) -> Dict[str, Any]:
    t = np.asarray(run.time_h, float)
    if len(t) < 3:
        return {}
    dt = np.diff(t)
    med = float(np.median(dt))
    gaps = np.where(np.abs(dt - med) > s.interval_jitter * med)[0]
    info = {"n_reads": int(len(t)), "interval_min": med * 60, "duration_h": float(t[-1] - t[0]),
            "n_gaps": int(len(gaps)), "gap_times_h": [float(t[i]) for i in gaps[:10]]}
    if len(gaps):
        _flag(flags, "plate", "timing", "irregular_reads", "warn" if np.any(dt[gaps] > 2 * med) else "info",
              len(gaps), None,
              f"{len(gaps)} read interval(s) differ from {med * 60:.1f} min by more than {100 * s.interval_jitter:.0f} %"
              f" (first at {t[gaps[0]]:.2f} h)")
    return info


def check_position(feats: pd.DataFrame, excluded: Sequence[str], s: QCSettings, flags) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Edge vs interior replicates, evaporation drift in edge wells, row/column gradients."""
    smp = feats[(feats.role == "sample") & ~feats.well.isin(excluded)]
    # 1. edge vs interior replicates of growing conditions
    ratios = []
    for cid, g in smp.groupby("curve_id"):
        e, i = g[g.is_edge], g[~g.is_edge]
        if len(e) and len(i) and i.rise.median() >= s.rep_gap_od:
            ratios.append(float(e.rise.median() / i.rise.median()))
    edge = {"n_pairs": len(ratios)}
    if ratios:
        edge.update(median_ratio=float(np.median(ratios)), n_edge_lower=int(sum(r < 1 for r in ratios)))
    # 2. wells that never grew: does the edge drift up more than the interior?
    flat = feats[(feats.rise < s.dead_rise_od * 3) & ~feats.well.isin(excluded)]
    fe, fi = flat[flat.is_edge], flat[~flat.is_edge]
    if len(fe) >= 2 and len(fi) >= 2:
        ref = float(fi.end_change.median())
        edge.update(flat_edge_drift=float(fe.end_change.median()), flat_interior_drift=ref)
        for r in fe.itertuples():
            if r.end_change - ref > s.edge_drift_od:
                _flag(flags, "well", r.well, "edge_drift", "warn" if r.role == "blank" else "info", r.end_change - ref, s.edge_drift_od,
                      f"Edge well {r.well} ({r.media}/{r.strain}) drifted {r.end_change - ref:+.3f} OD more than "
                      "interior wells that did not grow: evaporation or condensation")
    # 3. row/column effects on growth, relative to each condition's median
    grad: Dict[str, Any] = {}
    gw = smp[smp.rise >= s.rep_gap_od].copy()
    if len(gw) >= 12:
        gw["rel"] = np.log(gw.rise / gw.groupby("curve_id").rise.transform("median"))
        for axis in ("row", "col"):
            eff = gw.groupby(axis).rel.agg(["median", "count"])
            eff = eff[eff["count"] >= 3]
            if len(eff):
                worst = eff["median"].abs().idxmax()
                grad[axis] = {"worst": str(worst), "effect": float(np.expm1(eff.loc[worst, "median"])),
                              "n": int(eff.loc[worst, "count"])}
                if abs(grad[axis]["effect"]) >= s.gradient_rel:
                    _flag(flags, "plate", f"{axis} {worst}", "position_gradient", "info", grad[axis]["effect"],
                          s.gradient_rel,
                          f"Wells in {axis} {worst} rise {100 * grad[axis]['effect']:+.0f} % against their replicates "
                          f"elsewhere ({grad[axis]['n']} wells)")
    return edge, grad


# =============================================================================
# Orchestration
# =============================================================================

def run_plate_qc(run: PlateRun, key: Optional[PlateKey] = None, settings: Optional[QCSettings] = None,
                 blank_map: Optional[Dict[str, List[str]]] = None, plate_id: Optional[str] = None) -> PlateQCReport:
    """Run every plate check and return the report with its corrections."""
    s = settings or QCSettings()
    key = key or run.key
    if key is None:
        raise ValueError("A plate key is required for plate QC")
    flags: List[Dict[str, Any]] = []
    feats = well_features(run, key, s, plate_id)
    time_h = np.asarray(run.time_h, float)

    blanks, new_map, vectors = check_blanks(run, key, feats, s, blank_map, flags)

    # blank baselines after correction (for the starting-level check)
    blank_base: Dict[str, float] = {}
    fb = feats[feats.role == "blank"].set_index("well")
    for m, ws in new_map.items():
        ws = [w for w in ws if w in fb.index]
        if ws:
            blank_base[m] = float(np.median(fb.loc[ws, "baseline"]))
    for m, v in vectors.items():
        blank_base[m] = float(v[0])
    start_hits = check_starts(feats, blank_base, s, flags)
    rep = check_replicates(feats, s, float(time_h[-1] - time_h[0]), flags)
    exclude = sorted({w for r in rep.values() for w in r["exclude"]}, key=well_sort_key)
    plate = {"temperature": check_temperature(run, s, flags), "timing": check_timing(run, s, flags)}
    plate["edge"], plate["gradient"] = check_position(feats, exclude, s, flags)
    bcols = sorted(set(feats[feats.role == "blank"].col))
    scols = sorted(set(feats[feats.role == "sample"].col))
    plate["blank_columns"] = bcols
    if bcols and scols and max(bcols) < min(scols):
        _flag(flags, "plate", "layout", "blanks_segregated", "info", len(bcols), None,
              f"All blanks sit in column(s) {', '.join(map(str, bcols))} and no sample shares them: a position "
              "effect (settling, evaporation, temperature) cannot be told apart from the blank correction")

    # multi-phase check on the corrected average of each condition
    processed = preprocess_plate(run, key, blank_map=new_map or None, exclude_wells=exclude,
                                 blank_vectors=vectors or None)
    phase_info: Dict[str, Dict[str, Any]] = {}
    for cid in processed.curve_ids:
        tt, yy = processed.curve(cid)
        ph = detect_phases(tt, yy, s)
        phase_info[cid] = ph
        if ph["second_larger"]:
            _flag(flags, "condition", cid, "second_phase_larger", "warn", len(ph["phases"]), None,
                  f"{cid}: {len(ph['phases'])} growth phases and the later one(s) add more than the first "
                  f"({', '.join(f'{a:.0f}-{b:.0f} h +{r:.2f}' for a, b, r in ph['phases'])}); "
                  + (f"fitted on the first phase, up to {ph['window_end_h']:.1f} h" if s.refit_first_phase
                     else "first-peak window may span both phases"),
                  "first_phase_window" if s.refit_first_phase else "")

    # condition verdicts
    fl = pd.DataFrame(flags, columns=FLAG_COLUMNS)
    blank_by_media = {b.media: b for b in blanks.itertuples()} if len(blanks) else {}
    crow = []
    cond = processed.conditions.set_index("curve_id")
    all_wells = feats[feats.role == "sample"].groupby("curve_id").well.agg(list)
    for cid, wells in all_wells.items():
        media = feats.loc[feats.curve_id == cid, "media"].iloc[0]
        strain = feats.loc[feats.curve_id == cid, "strain"].iloc[0]
        r = rep.get(cid, {"exclude": [], "fail": None, "warn": []})
        reasons_fail, corrections, notes = [], [], []
        if r["fail"]:
            reasons_fail.append(r["fail"])
        if cid in start_hits and len(start_hits[cid]) * 2 > len(wells):
            reasons_fail.append(f"{len(start_hits[cid])} of {len(wells)} well(s) start far above the blank "
                                f"({', '.join(start_hits[cid])})")
        elif cid in start_hits:
            notes.append(f"high start in {', '.join(start_hits[cid])}")
        if r["exclude"]:
            corrections.append(f"left out {', '.join(r['exclude'])}")
        b = blank_by_media.get(media)
        blank_action = b.action if b is not None else "none available"
        if b is not None and b.action not in ("kept", "none available"):
            corrections.append(f"blank {b.action}")
        ph = phase_info.get(cid, {})
        window_end_h = ph.get("window_end_h") if (ph.get("second_larger") and s.refit_first_phase) else None
        if window_end_h is not None:
            corrections.append(f"first-phase window to {window_end_h:.1f} h")
        if "timing" in r["warn"]:
            notes.append("replicate timing spread")
        if "low_outlier" in r["warn"]:
            notes.append("one replicate grew less")
        status = "fail" if reasons_fail else ("corrected" if corrections else "pass")
        used = list(cond.loc[cid, "wells"]) if cid in cond.index else []
        crow.append({
            "curve_id": cid, "media": media, "strain": strain, "wells": wells, "wells_used": used,
            "wells_excluded": r["exclude"], "qc_status": status,
            "qc_reason": "; ".join(reasons_fail) if reasons_fail else "; ".join(corrections + notes),
            "qc_corrections": "; ".join(corrections), "qc_notes": "; ".join(notes),
            "blank_action": blank_action, "window_end_h": window_end_h,
            "window_end_index": ph.get("window_end_index") if window_end_h is not None else None,
        })
    conditions = pd.DataFrame(crow)

    # per-well status
    wl = fl[fl.level == "well"]
    worst = wl.groupby("target").severity.agg(lambda v: max(v, key=SEVERITY_ORDER.get)) if len(wl) else pd.Series(dtype=object)
    names = wl.groupby("target").check.agg(lambda v: ";".join(dict.fromkeys(v))) if len(wl) else pd.Series(dtype=object)
    feats["qc_status"] = feats.well.map(worst).fillna("pass")
    feats["qc_flags"] = feats.well.map(names).fillna("")
    feats["excluded"] = feats.well.isin(exclude) | feats.well.isin(
        [w for b in blanks.itertuples() for w in b.blank_wells if w not in b.clean_wells] if len(blanks) else [])

    return PlateQCReport(plate_id=plate_id, settings=s, wells=feats, flags=fl, conditions=conditions,
                         blanks=blanks, plate=plate, blank_map=new_map, blank_vectors=vectors, exclude_wells=exclude)


# =============================================================================
# Folding QC into the GOOD/BAD call
# =============================================================================

QC_COLUMNS = ["qc_status", "qc_reason", "qc_corrections", "wells_excluded", "blank_action", "window_end_h",
              "is_good_before_qc", "classification_before_qc"]


def analyze_plate_qc(run: PlateRun, key: Optional[PlateKey] = None, analysis_settings=None,
                     qc_settings: Optional[QCSettings] = None, blank_map: Optional[Dict[str, List[str]]] = None,
                     plate_id: Optional[str] = None, report: Optional[PlateQCReport] = None,
                     baseline: bool = True, **preprocess_kwargs):
    """
    Plate QC, corrected preprocessing, the usual per-curve analysis, and one verdict.

    * ``fail`` conditions become BAD with ``classification_reason``
      ``"BAD: plate QC: ..."`` and ``failed_gates`` gaining ``plate_qc``.
    * ``corrected`` conditions are analysed on the corrected data (bad blank
      out, dead replicate out, first-phase window); their gates decide.
    * ``pass`` conditions are analysed exactly as before.

    Returns ``(PlateResults, PlateQCReport)``. The results table gains
    :data:`QC_COLUMNS`; with ``baseline=True`` the uncorrected analysis is run
    too, so ``is_good_before_qc`` shows what QC changed.
    """
    from .analyze import RESULT_COLUMNS, analyze_curve, analyze_plate
    from .settings import AnalysisSettings

    key = key or run.key
    settings = analysis_settings or AnalysisSettings.from_config()
    report = report or run_plate_qc(run, key, qc_settings, blank_map=blank_map, plate_id=plate_id)
    processed = report.corrected_preprocess(run, key, **preprocess_kwargs)
    results = analyze_plate(processed, settings)

    before = None
    if baseline:
        before = analyze_plate(preprocess_plate(run, key, blank_map=blank_map, **preprocess_kwargs), settings).table \
            .set_index("curve_id")

    cq = report.conditions.set_index("curve_id")
    meta = processed.conditions.set_index("curve_id")
    for cid in list(results.curves):
        if cid not in cq.index:
            continue
        q = cq.loc[cid]
        cr = results.curves[cid]
        if q.window_end_index is not None and np.isfinite(q.window_end_index):
            end = int(min(q.window_end_index, len(cr.time_h) - 1))
            t, y = processed.curve(cid)
            r = meta.loc[cid]
            cr = analyze_curve(t, y, cid, settings, media=str(r.media), strain=str(r.strain),
                               wells=list(r.wells), truncation_override=(0, end))
            results.curves[cid] = cr
        if q.qc_status == "fail":
            cls = cr.legacy.classification
            cls.is_good = False
            cls.reason = f"BAD: plate QC: {q.qc_reason}"
            fg = list(getattr(cls, "failed_gates", None) or [])
            cls.failed_gates = ["plate_qc"] + [g for g in fg if g != "plate_qc"]
            if cls.metrics.get("ml_classification") is not None:
                cls.metrics["ml_classification"] = "BAD"
            from .analyze import Gate, result_row
            cr.gates = [Gate("plate_qc", "Plate QC (blanks, replicates, starting level)", 0.0, 1.0, ">=", False,
                             note=q.qc_reason)] + [g for g in cr.gates if g.name != "plate_qc"]
            cr.row = result_row(cr)
        else:
            from .analyze import Gate, result_row
            cr.gates = [Gate("plate_qc", "Plate QC (blanks, replicates, starting level)", 1.0, 1.0, ">=", True,
                             note=q.qc_reason)] + [g for g in cr.gates if g.name != "plate_qc"]
            cr.row = result_row(cr)

    rows = []
    for cid in list(results.table.curve_id):
        row = dict(results.curves[cid].row)
        q = cq.loc[cid] if cid in cq.index else None
        row.update({
            "qc_status": q.qc_status if q is not None else "pass",
            "qc_reason": q.qc_reason if q is not None else "",
            "qc_corrections": q.qc_corrections if q is not None else "",
            "wells_excluded": ",".join(q.wells_excluded) if q is not None else "",
            "blank_action": q.blank_action if q is not None else "",
            "window_end_h": q.window_end_h if q is not None else None,
            "is_good_before_qc": bool(before.loc[cid, "is_good"]) if before is not None and cid in before.index else None,
            "classification_before_qc": before.loc[cid, "classification"] if before is not None and cid in before.index else None,
        })
        rows.append(row)
    results.table = pd.DataFrame(rows, columns=RESULT_COLUMNS + QC_COLUMNS)
    results.qc = list(results.qc) + [f"[plate QC] {m}" for m in report.flags_for(severity="warn").message]
    return results, report
