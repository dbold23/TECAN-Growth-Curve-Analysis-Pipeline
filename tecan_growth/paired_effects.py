"""
Model-free, paired comparison of a pesticide against its own plate's rich-medium control.

The question this answers, per strain: when the strain grows in LB, does adding
the pesticide change how fast it grows, how long it waits before it starts, or
how much biomass it ends with?

Everything here is deliberately model-free. No Gompertz curve is fitted, nothing
is truncated, and no curve is averaged before it is measured. Each *well* is
measured on its own and the replicates are compared as a set, because with three
wells a condition the spread between replicates is the main thing a reader needs
to see.

Three measures per well, all taken from the blank-corrected trace:

``max_slope``
    Largest ordinary-least-squares slope (OD/h) over a sliding window of
    ``slope_window_h`` hours. This is the growth *rate* in OD units, not a
    specific growth rate: it is not divided by OD, so it cannot be compared
    with a doubling time.
``lag_h``
    Where the tangent at the steepest window crosses the starting OD, the
    classical tangent-intercept lag. ``None`` when the well never grows.
``yield_od``
    Highest smoothed blank-corrected OD reached, minus the starting OD, so a
    well that starts high from carried-over medium is not credited for it.

A well that never rises by ``min_growth_od`` above its own start is reported as
a non-grower: its rate and lag are not meaningful and are left empty rather than
filled with a number read off noise.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .plate import is_blank_label

# Wells that must not be used as blanks. Group 2 B1 is the MALATHIONANDLB blank
# and it grows to OD 1.9 -- it is contaminated, and subtracting it erases real
# growth and fakes a post-peak decline. Verified against the raw wells
# 2026-11-18 and again 2026-12-24.
KNOWN_BAD_BLANKS: Dict[str, Tuple[str, ...]] = {
    "Group2": ("B1",),
}


def _odd(n: int) -> int:
    return n if n % 2 == 1 else n + 1


def smooth(od: np.ndarray, window: int) -> np.ndarray:
    """Centred rolling mean, with the ends held by the shortest available window."""
    if window <= 1:
        return np.asarray(od, dtype=float)
    return (
        pd.Series(np.asarray(od, dtype=float))
        .rolling(_odd(window), center=True, min_periods=1)
        .mean()
        .to_numpy()
    )


@dataclass
class WellMetrics:
    well: str
    media: str
    strain: str
    start_od: float
    yield_od: Optional[float]
    max_slope: Optional[float]
    lag_h: Optional[float]
    grew: bool
    note: str = ""

    def as_row(self) -> Dict[str, object]:
        return {
            "well": self.well,
            "media": self.media,
            "strain": self.strain,
            "start_od": self.start_od,
            "yield_od": self.yield_od,
            "max_slope_od_per_h": self.max_slope,
            "lag_h": self.lag_h,
            "grew": self.grew,
            "note": self.note,
        }


def well_metrics(
    time_h: np.ndarray,
    od: np.ndarray,
    *,
    slope_window_h: float = 2.0,
    smooth_window_h: float = 1.0,
    baseline_h: float = 1.0,
    min_growth_od: float = 0.05,
) -> Tuple[Optional[float], Optional[float], Optional[float], float, bool]:
    """
    Measure one well. Returns ``(yield_od, max_slope, lag_h, start_od, grew)``.

    ``min_growth_od`` is the smallest rise above the well's own starting OD that
    counts as growth at all. The default of 0.05 is above the drift seen in the
    pyrethroid blanks on these plates and is *not* a detection limit: settling
    emulsions move an unused well by a few hundredths either way.
    """
    time_h = np.asarray(time_h, dtype=float)
    od = np.asarray(od, dtype=float)
    if time_h.size < 4 or time_h.size != od.size:
        return None, None, None, float("nan"), False

    dt = float(np.median(np.diff(time_h)))
    if not np.isfinite(dt) or dt <= 0:
        return None, None, None, float("nan"), False

    sm = smooth(od, max(1, int(round(smooth_window_h / dt))))
    n_base = max(1, int(round(baseline_h / dt)))
    start_od = float(np.median(sm[:n_base]))

    rise = float(np.nanmax(sm)) - start_od
    if not np.isfinite(rise) or rise < min_growth_od:
        return (rise if np.isfinite(rise) else None), None, None, start_od, False

    # Steepest window.
    w = max(3, _odd(int(round(slope_window_h / dt))))
    if w >= sm.size:
        w = _odd(max(3, sm.size // 2))
    best_slope = -np.inf
    best_i = 0
    for i in range(0, sm.size - w + 1):
        t = time_h[i : i + w]
        y = sm[i : i + w]
        slope = float(np.polyfit(t, y, 1)[0])
        if slope > best_slope:
            best_slope, best_i = slope, i

    lag: Optional[float] = None
    if best_slope > 0:
        t = time_h[best_i : best_i + w]
        y = sm[best_i : best_i + w]
        slope, intercept = (float(v) for v in np.polyfit(t, y, 1))
        crossing = (start_od - intercept) / slope
        # A lag before the run started, or after the steepest window, is not a lag.
        if 0.0 <= crossing <= float(t[-1]):
            lag = float(crossing)

    return rise, (float(best_slope) if best_slope > 0 else None), lag, start_od, True


def flag_grown_blanks(blanks: pd.DataFrame, tolerance_od: float = 0.10) -> List[str]:
    """
    Blank wells that rise far above the other blanks of the same medium.

    A blank holds medium with no cells, so the blanks of one medium should track
    each other. One that peaks more than ``tolerance_od`` above the median peak
    of its medium's blanks is taken as contaminated. On these plates the rule
    drops Group 2 ``B1`` (peaks at 1.998 against 0.129) and Group 2 ``A1``
    (0.341 against 0.173); it drops nothing else, and it is a rule rather than a
    hand-written list so a new plate is checked the same way.
    """
    out: List[str] = []
    if blanks.empty:
        return out
    for _, block in blanks.groupby("media"):
        if len(block) < 2:
            continue
        median_peak = float(np.median(block.max_od))
        out.extend(str(w) for w in block.well[block.max_od > median_peak + tolerance_od])
    return out


def blank_corrected_wells(
    bundle,
    *,
    bad_blanks: Sequence[str] = (),
) -> Tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    """
    Blank-correct every sample well of one plate against the mean of the blank
    wells that serve its medium, at each time point.

    ``bundle`` is a :class:`~tecan_growth.catalog.PlateBundle`, so the blank
    assignment is the shared one: on the 2022 plates some media borrow another
    pesticide's blanks, and that is recorded in ``bundle.notes`` rather than
    decided again here.

    Returns ``(time_h, wells, blanks)``: ``wells`` is wide (one column a well,
    blank-corrected) with a ``meta`` frame attached, and ``blanks`` reports every
    blank well, how far it drifted, and whether it was used.
    """
    run = bundle.run
    table = bundle.key.table
    in_use = table[table.in_use]
    strain_of = in_use.set_index("well").strain
    media_of = in_use.set_index("well").media
    time_h = np.asarray(run.time_h, dtype=float)

    # Every blank well, described before anything is subtracted, so that a grown
    # blank can be spotted against the other blanks of the same medium.
    blank_rows: List[Dict[str, object]] = []
    for media in bundle.key.media_names:
        for w in bundle.blank_wells_for(media):
            if w not in run.wells.columns:
                continue
            trace = run.wells[w].to_numpy(dtype=float)
            blank_rows.append(
                {
                    "plate_id": bundle.plate_id,
                    "media": str(media),
                    "well": w,
                    "start_od": float(trace[0]),
                    "end_od": float(trace[-1]),
                    "max_od": float(np.nanmax(trace)),
                    "drift_od": float(trace[-1] - trace[0]),
                }
            )
    blanks = pd.DataFrame(blank_rows)
    bad = {b.upper() for b in bad_blanks} | {b.upper() for b in flag_grown_blanks(blanks)}
    if not blanks.empty:
        blanks["used"] = [w.upper() not in bad for w in blanks.well]

    out: Dict[str, np.ndarray] = {}
    meta: List[Dict[str, object]] = []
    for media in bundle.key.media_names:
        blank_wells = [w for w in bundle.blank_wells_for(media) if w in run.wells.columns]
        used = [w for w in blank_wells if w.upper() not in bad]
        dropped = [w for w in blank_wells if w.upper() in bad]
        if used:
            blank_mean = run.wells[used].to_numpy(dtype=float).mean(axis=1)
            source = f"{len(used)} blank well(s): {', '.join(used)}"
            # How much apparent growth the blank itself could contribute: a blank
            # that falls (settling emulsion) adds its own fall to every well.
            blank_drift = float(blank_mean[-1] - blank_mean[0])
            blank_span = float(np.nanmax(blank_mean) - np.nanmin(blank_mean))
        else:
            blank_mean = np.zeros_like(time_h)
            source = "no usable blank well, nothing subtracted"
            blank_drift = blank_span = float("nan")
        if dropped:
            source += f"; dropped {', '.join(dropped)}"

        for w in media_of.index[media_of == media]:
            if w not in run.wells.columns:
                continue
            strain = strain_of.get(w)
            if bool(in_use.set_index("well").is_blank.get(w)):
                continue
            out[w] = run.wells[w].to_numpy(dtype=float) - blank_mean
            meta.append(
                {
                    "well": w,
                    "media": str(media),
                    "strain": str(strain),
                    "blank_source": source,
                    "n_blank_wells": len(used),
                    "blank_drift_od": blank_drift,
                    "blank_span_od": blank_span,
                }
            )

    well_traces = pd.DataFrame(out, index=pd.Index(time_h, name="time_h"))
    well_traces.attrs["meta"] = pd.DataFrame(meta)
    return time_h, well_traces, blanks


def _pesticide_pairs(media_names: Iterable[str]) -> List[Tuple[str, str, str]]:
    """
    Find every ``X + LB`` medium and the plain ``LB`` medium it should be
    compared against. Returns ``(pesticide, combined_media, control_media)``.
    """
    names = list(media_names)
    control = next((m for m in names if m.strip().upper() == "LB"), None)
    pairs: List[Tuple[str, str, str]] = []
    if control is None:
        return pairs
    for m in names:
        u = m.strip().upper()
        if u == "LB" or not u.endswith("ANDLB"):
            continue
        pairs.append((m[: -len("ANDLB")], m, control))
    return pairs


@dataclass
class PairedEffect:
    """One strain, one pesticide, one measure: pesticide+LB against LB on the same plate."""
    group: str  # plate id
    pesticide: str
    strain: str
    measure: str
    control_values: List[float] = field(default_factory=list)
    treated_values: List[float] = field(default_factory=list)

    @property
    def ratio(self) -> Optional[float]:
        c, t = self._medians()
        if c is None or t is None or c == 0:
            return None
        return t / c

    @property
    def ratio_range(self) -> Tuple[Optional[float], Optional[float]]:
        """Smallest and largest ratio over every control/treated well pairing."""
        if not self.control_values or not self.treated_values:
            return None, None
        rs = [t / c for c in self.control_values for t in self.treated_values if c]
        return (min(rs), max(rs)) if rs else (None, None)

    def _medians(self) -> Tuple[Optional[float], Optional[float]]:
        c = float(np.median(self.control_values)) if self.control_values else None
        t = float(np.median(self.treated_values)) if self.treated_values else None
        return c, t

    @property
    def separated(self) -> bool:
        """True when no treated well overlaps any control well: the strongest
        statement three replicates a side can make."""
        if len(self.control_values) < 2 or len(self.treated_values) < 2:
            return False
        return max(self.treated_values) < min(self.control_values) or min(
            self.treated_values
        ) > max(self.control_values)

    def as_row(self) -> Dict[str, object]:
        c, t = self._medians()
        lo, hi = self.ratio_range
        return {
            "group": self.group,
            "pesticide": self.pesticide,
            "strain": self.strain,
            "measure": self.measure,
            "n_control_wells": len(self.control_values),
            "n_treated_wells": len(self.treated_values),
            "control_median": c,
            "treated_median": t,
            "ratio": self.ratio,
            "ratio_min": lo,
            "ratio_max": hi,
            "replicates_separated": self.separated,
            "control_values": ";".join(f"{v:.4f}" for v in self.control_values),
            "treated_values": ";".join(f"{v:.4f}" for v in self.treated_values),
        }


MEASURES = ("max_slope_od_per_h", "lag_h", "yield_od")

#: Media names spell the same pesticide differently from plate to plate
#: (``Bifenthrin`` on Group 1, ``MALATHION`` on Group 2). One spelling a
#: pesticide, so the same compound on different plates lands in one row block.
def pesticide_display(name: str) -> str:
    special = {
        "LAMBDACYHALOTHRIN": "Lambda-cyhalothrin",
        "CISPERMETHRIN": "cis-Permethrin",
    }
    return special.get(str(name).upper(), str(name).capitalize())


def plate_effects(
    bundle,
    *,
    bad_blanks: Optional[Sequence[str]] = None,
    **metric_kwargs,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Measure every well on one plate and pair each ``pesticide + LB`` condition
    against the same strain's LB wells on that plate.

    Returns ``(wells, effects, blanks)``: one row a well, one row a
    strain/pesticide/measure, and the blank-well report.
    """
    group = bundle.plate_id
    if bad_blanks is None:
        bad_blanks = KNOWN_BAD_BLANKS.get(bundle.group, ())
    time_h, wells, blanks = blank_corrected_wells(bundle, bad_blanks=bad_blanks)
    meta = wells.attrs["meta"]

    rows: List[Dict[str, object]] = []
    for _, m in meta.iterrows():
        od = wells[m.well].to_numpy(dtype=float)
        y, slope, lag, start, grew = well_metrics(time_h, od, **metric_kwargs)
        rows.append(
            {
                "group": group,
                "well": m.well,
                "media": m.media,
                "strain": m.strain,
                "start_od": start,
                "yield_od": y,
                "max_slope_od_per_h": slope,
                "lag_h": lag,
                "grew": grew,
                "blank_source": m.blank_source,
                "blank_drift_od": m.blank_drift_od,
                "blank_span_od": m.blank_span_od,
            }
        )
    well_df = pd.DataFrame(rows)

    effects: List[Dict[str, object]] = []
    if not well_df.empty:
        for pesticide, treated_media, control_media in _pesticide_pairs(
            sorted(well_df.media.unique())
        ):
            treated = well_df[well_df.media == treated_media]
            control = well_df[well_df.media == control_media]
            for strain in sorted(set(treated.strain) & set(control.strain)):
                t_rows = treated[treated.strain == strain]
                c_rows = control[control.strain == strain]
                for measure in MEASURES:
                    eff = PairedEffect(
                        group=group,
                        pesticide=pesticide,
                        strain=strain,
                        measure=measure,
                        control_values=[
                            float(v) for v in c_rows[measure].dropna().to_numpy()
                        ],
                        treated_values=[
                            float(v) for v in t_rows[measure].dropna().to_numpy()
                        ],
                    )
                    row = eff.as_row()
                    row["pesticide"] = pesticide_display(pesticide)
                    row["n_control_wells_total"] = int(len(c_rows))
                    row["n_treated_wells_total"] = int(len(t_rows))
                    row["control_wells_grew"] = int(c_rows.grew.sum())
                    row["treated_wells_grew"] = int(t_rows.grew.sum())
                    # Replicates of one condition that disagree about whether
                    # the well grew at all: one well rising while its siblings
                    # stay flat is a single-well event, not a condition effect.
                    row["mixed_growth"] = bool(
                        0 < row["control_wells_grew"] < len(c_rows)
                        or 0 < row["treated_wells_grew"] < len(t_rows)
                    )
                    row["is_evidence"] = bool(
                        row["replicates_separated"] and not row["mixed_growth"]
                    )
                    effects.append(row)

    return well_df, pd.DataFrame(effects), blanks
