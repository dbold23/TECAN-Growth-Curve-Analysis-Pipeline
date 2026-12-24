"""The blank nuisance a next-round design has to beat.

The synthetic generator already models instrument noise, replicate structure and
blank over-subtraction, all calibrated from Group 3.  Group 3 carries
imidacloprid and lambda-cyhalothrin blanks on a 99.75 h run, and its
lambda-cyhalothrin blanks are quiet.  So the generator's blank drift band,
``BlankModel.drift_rate_range = (-0.000285, +0.000220)`` OD/h, is the band of a
*settled* emulsion -- at most 0.03 OD over a run.

That band is wrong for the plates where a pesticide-alone growth claim would
live.  Measured here over all four 2025 plates, a pyrethroid-ALONE media blank
starts at 0.14-0.49 OD and falls by up to 0.24 OD as the emulsion settles, with
a time constant between 2.6 and 81 h.  Settling of that size, over that
timescale, is indistinguishable in shape from a slow decline and sits right on
top of the 0.12-0.17 OD rise that PERM4 and PERM7 actually showed.

:class:`SettlingBlankModel` adds that stage, and
:func:`measure_blank_nuisance` re-derives its bands from ``data/raw`` so the
numbers in :mod:`tecan_growth.design.assumptions` are derived, never typed.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from dataclasses import replace as dataclasses_replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

__all__ = [
    "EMULSION_MEDIA_TOKENS",
    "media_class",
    "SettlingBlankModel",
    "BlankNuisance",
    "measure_blank_nuisance",
    "MEASURED_NET_SD_OD",
    "RAW_PLATE_SOURCES",
]

#: Pesticides that go in as an emulsion rather than a solution.  Matched as
#: substrings of the upper-cased media name from the plate key.
EMULSION_MEDIA_TOKENS: Tuple[str, ...] = (
    "PERMETHRIN",
    "BIFENTHRIN",
    "LAMBDACYHALOTHRIN",
    "CYPERM",
    "CISPERM",
    "CYFLUTHRIN",
    "DELTAMETHRIN",
    "ESFENVALERATE",
)

#: The four 2025 plates, as (label, values file, key file) relative to the
#: repository root.  Groups 5 and 6 live only on the juelab_toolbox branch
#: ``genomic-prediction-module`` and are not readable from this repository.
RAW_PLATE_SOURCES: Tuple[Tuple[str, str, str], ...] = (
    ("Group1",
     "data/raw/Group1/GrowthRate_JueLab (Modified)_20250304_134357.xlsx",
     "data/raw/Group1/GROUP1_KEY_V2.csv"),
    ("Group2",
     "data/raw/Group 2/GrowthRate_JueLab (Modified)_20250310_170415.xlsx",
     "data/raw/Group 2/GrowthRate_GROUP2_KEY.csv"),
    ("Group3",
     "data/raw/Group 3/GrowthRate_GROUP3.xlsx",
     "data/raw/Group 3/GROUP3_KEY.csv"),
    ("Group4",
     "data/raw/Group 4/GrowthRate_JueLab (Modified)_20250324_132631.xlsx",
     "data/raw/Group 4/G4_KEY.csv"),
)

#: Group 2 well B1 is a MALATHIONANDLB blank that grows to OD 1.9.  It is a
#: contaminated blank, verified November 2026, and it must not enter any
#: nuisance estimate.  Excluding it is the whole reason this list exists.
EXCLUDED_BLANK_WELLS: Tuple[Tuple[str, str], ...] = (
    ("Group2", "B1"),
)

#: Bounds the settling fit runs under.  A parameter returned at a bound is the
#: solver saying "this form does not describe this well", not an estimate.
TAU_BOUNDS_H: Tuple[float, float] = (0.5, 500.0)

#: Measured median within-triplet SD of a blank's net change over its run, by
#: media class, from the four 2025 plates.  This is what a blank-paired growth
#: test has to clear, and :meth:`SettlingBlankModel.calibrated_for` sizes the
#: simulated well spread to reproduce it.
MEASURED_NET_SD_OD: Dict[str, float] = {
    "emulsion": 0.027,
    "emulsion_rich": 0.035,
    "aqueous": 0.014,
}

#: Smallest settling amplitude worth calling settling.  Above the largest
#: per-well high-frequency sigma measured on these plates (0.0345 OD is Group 2
#: B1, the contaminated blank; the next largest is 0.0077), and above the
#: worst settling-fit residual, so an amplitude this size is a real decay and
#: not the fit chasing noise.
SETTLING_MIN_AMPLITUDE_OD: float = 0.01


def media_class(media: str) -> str:
    """``'emulsion'``, ``'emulsion_rich'`` or ``'aqueous'`` for a media name.

    ``'emulsion'`` is a pyrethroid as the only carbon source: the worst case,
    because there is no growth to swamp the settling.  ``'emulsion_rich'`` is
    the same pesticide with LB, where the cells reach OD 1+ and the settling is
    a small fraction of the signal.
    """
    name = re.sub(r"[^A-Z0-9]", "", str(media).upper())
    if not any(tok in name for tok in EMULSION_MEDIA_TOKENS):
        return "aqueous"
    return "emulsion_rich" if name.endswith("ANDLB") else "emulsion"


# =============================================================================
# The settling stage
# =============================================================================

@dataclass
class SettlingBlankModel:
    """A media blank that settles: ``b_inf + amp * exp(-t/tau)``.

    The amplitude and time constant are drawn per well from the measured bands,
    so three wells of one media disagree the way real ones do -- which is the
    point.  A pesticide-alone well is judged against the *mean* of the plate's
    blanks for its media, and the error in that mean is what a real rise has to
    clear.

    ``amp_od``/``tau_h`` default to the measured pyrethroid-alone bands.  For an
    aqueous media pass ``amp_od=(0.0, 0.0)`` and rely on ``drift_od_per_h``.
    """

    amp_od: Tuple[float, float] = (0.03, 0.41)
    tau_h: Tuple[float, float] = (2.6, 81.1)
    b_inf_od: Tuple[float, float] = (0.10, 0.27)
    drift_od_per_h: Tuple[float, float] = (-0.000285, 0.000220)
    hf_sigma_od: Tuple[float, float] = (0.00036, 0.00248)

    #: SD of the per-well deviation in settling amplitude WITHIN one medium on
    #: one plate.  The bands above describe how much (plate, medium) pairs
    #: differ from each other; this one number is how much three wells of the
    #: SAME medium differ, and it is the quantity a blank-paired growth test is
    #: up against.  Measured as the median within-triplet SD of the net change
    #: over the run: 0.027 OD over the six pyrethroid-alone triplets, 0.014 OD
    #: over the fourteen aqueous ones.
    #:
    #: Drawing each well independently from the wide band instead would put the
    #: within-triplet SD at about 0.11 OD, four times the measured figure, and
    #: would make every design look hopeless for the wrong reason.
    amp_well_sd_od: float = 0.027

    #: SD of the per-well deviation in the settled baseline, within one medium
    #: on one plate.  Real across-well b0 spread per medium is 0.003-0.029 OD
    #: (18 Group 3 blanks); this is its middle.  A constant offset cancels out
    #: of a net-change statistic, so this widens the baseline but not the rise.
    b_inf_well_sd_od: float = 0.012

    #: SD, across the wells of one medium, of the well's TOTAL linear wander
    #: over the whole run.  This is the aqueous failure mode: 39 of 41 aqueous
    #: blanks move under 0.04 OD, but Group2 A1 climbs 0.189 OD and Group1 B1
    #: climbs 0.158 OD, which puts the within-triplet net SD at 0.014 even
    #: though nothing is settling.  An amplitude jitter cannot reproduce that,
    #: because there is no decay to jitter.
    net_wander_well_sd_od: float = 0.0

    def sample_well(self, t: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """One blank-well trace, drawing its own (plate, medium) settling.

        Use :meth:`sample_wells` for wells that sit on the same plate in the
        same medium; those share the draw.
        """
        return self.sample_wells(t, 1, rng)[0]

    def sample_wells(self, t: np.ndarray, n: int,
                     rng: np.random.Generator) -> np.ndarray:
        """``n`` blank wells of ONE medium on ONE plate, shape ``(n, len(t))``.

        The settling amplitude, time constant and settled baseline are drawn
        once -- they are properties of the medium as it was prepared -- and each
        well then deviates by the measured within-triplet amount.  Drift and
        high-frequency noise are per well.
        """
        t = np.asarray(t, dtype=float)
        n = int(n)
        if t.size == 0 or n <= 0:
            return np.zeros((max(n, 0), t.size))
        tt = t - t[0]

        amp = rng.uniform(*self.amp_od)
        tau = max(rng.uniform(*self.tau_h), 1e-6)
        b_inf = rng.uniform(*self.b_inf_od)
        decay = np.exp(-tt / tau)

        out = np.empty((n, tt.size), dtype=float)
        for i in range(n):
            amp_i = amp + (rng.normal(0.0, self.amp_well_sd_od)
                           if self.amp_well_sd_od > 0 else 0.0)
            b_i = b_inf + (rng.normal(0.0, self.b_inf_well_sd_od)
                           if self.b_inf_well_sd_od > 0 else 0.0)
            drift = rng.uniform(*self.drift_od_per_h)
            if self.net_wander_well_sd_od > 0 and tt[-1] > 0:
                drift += rng.normal(0.0, self.net_wander_well_sd_od) / tt[-1]
            sigma = rng.uniform(*self.hf_sigma_od)
            out[i] = (b_i + amp_i * decay + drift * tt
                      + rng.normal(0.0, sigma, size=tt.size))
        return out

    def calibrated_for(self, net_sd_od: float, duration_h: float,
                       *, n_draws: int = 4000, seed: int = 0) -> "SettlingBlankModel":
        """A copy whose within-triplet net-change SD matches ``net_sd_od``.

        A per-well amplitude deviation of ``d`` shows up in the net change over
        a run of ``T`` hours as ``d * (1 - exp(-T/tau))``, so a slow-settling
        medium hides most of it.  This solves for the amplitude deviation that
        delivers the measured net spread at this run length, by averaging that
        attenuation over the measured ``tau`` band, instead of leaving the
        jitter equal to the net SD and quietly under-reproducing it.

        Where there is no settling to jitter -- the aqueous case, ``amp_od``
        zero -- the spread goes into the per-well wander instead.
        """
        if net_sd_od <= 0:
            return dataclasses_replace(self, amp_well_sd_od=0.0, net_wander_well_sd_od=0.0)
        if self.amp_od[1] <= 0.0:
            return dataclasses_replace(self, amp_well_sd_od=0.0,
                                       net_wander_well_sd_od=float(net_sd_od))
        rng = np.random.default_rng(seed)
        taus = rng.uniform(self.tau_h[0], self.tau_h[1], size=n_draws)
        attenuation = float(np.mean(1.0 - np.exp(-float(duration_h) / taus)))
        attenuation = max(attenuation, 1e-3)
        return dataclasses_replace(self, amp_well_sd_od=float(net_sd_od) / attenuation,
                                   net_wander_well_sd_od=0.0)

    def after_pre_settling(self, pre_settle_h: float) -> "SettlingBlankModel":
        """The same medium after sitting ``pre_settle_h`` hours before inoculation.

        Settling is exponential, so holding the dispensed plate at run
        temperature for ``p`` hours before the cells go in leaves
        ``amp * exp(-p/tau)`` to happen during the run -- and attenuates the
        per-well deviation by the same factor, because it is a deviation in the
        same amplitude.  The settled baseline and the high-frequency noise are
        unchanged.

        A fast-settling medium (tau 2.6 h) is almost entirely fixed by a few
        hours of holding; a slow one (tau 81 h) is barely touched, so this
        returns the attenuation averaged over the measured tau band and the
        design report quotes it rather than promising a clean plate.
        """
        if pre_settle_h <= 0:
            return self
        n = 4000
        taus = np.linspace(self.tau_h[0], self.tau_h[1], n)
        factor = float(np.mean(np.exp(-float(pre_settle_h) / taus)))
        return dataclasses_replace(
            self,
            amp_od=(self.amp_od[0] * factor, self.amp_od[1] * factor),
            amp_well_sd_od=self.amp_well_sd_od * factor,
        )

    @classmethod
    def for_media_class(cls, cls_name: str,
                        *, duration_h: Optional[float] = None,
                        net_sd_od: Optional[float] = None) -> "SettlingBlankModel":
        """The model for ``'emulsion'``, ``'emulsion_rich'`` or ``'aqueous'``.

        Pass ``duration_h`` to have the within-well spread calibrated to the
        measured within-triplet net SD for that run length.
        """
        base = cls._base_for_media_class(cls_name)
        if duration_h is None:
            return base
        measured = (net_sd_od if net_sd_od is not None
                    else MEASURED_NET_SD_OD[cls_name])
        return base.calibrated_for(measured, duration_h)

    @classmethod
    def _base_for_media_class(cls, cls_name: str) -> "SettlingBlankModel":
        if cls_name == "emulsion":
            return cls()
        if cls_name == "emulsion_rich":
            # The 6 of 18 pyrethroid+LB blank wells with a credible settling
            # fit: amp 0.015-0.212 OD, tau 6.8-316 h.  Smaller than the
            # pesticide-alone case, because LB raises the baseline the emulsion
            # settles onto, and slower, because less of it is there to fall.
            # Within-triplet net SD over those plates is 0.035 OD, the worst of
            # the three classes.
            return cls(amp_od=(0.015, 0.212), tau_h=(6.8, 316.3), b_inf_od=(0.11, 0.26),
                       amp_well_sd_od=0.035)
        if cls_name == "aqueous":
            # 41 LB, water, malathion, imidacloprid and flupyradifurone blanks:
            # no settling term, b0 0.099-0.231 OD, within-triplet net SD 0.014.
            # That 0.014 is not instrument noise -- it is two wandering wells
            # (Group2 A1, Group1 B1) in fourteen triplets -- so it is carried
            # here as a baseline deviation rather than as settling.
            return cls(amp_od=(0.0, 0.0), tau_h=(1.0, 1.0), b_inf_od=(0.099, 0.231),
                       amp_well_sd_od=0.0, b_inf_well_sd_od=0.012,
                       net_wander_well_sd_od=0.014)
        raise ValueError(f"unknown media class {cls_name!r}")


# =============================================================================
# Re-deriving the bands from the real plates
# =============================================================================

@dataclass
class BlankNuisance:
    """What :func:`measure_blank_nuisance` found."""

    wells: pd.DataFrame
    by_class: pd.DataFrame
    net_drift_sd_by_class: Dict[str, float]
    excluded: List[Dict[str, Any]] = field(default_factory=list)

    def band(self, cls_name: str, column: str,
             quantiles: Tuple[float, float] = (0.0, 1.0),
             *, settling_only: bool = False) -> Tuple[float, float]:
        """Min/max (or a quantile band) of ``column`` over one media class.

        ``settling_only`` keeps the wells whose settling fit is credible:
        amplitude above the blank's own high-frequency noise and a time constant
        that landed inside the solver's bounds.  A blank that does not settle
        reports a tau pinned at the 500 h bound, which says "no decay here", not
        "decays over 500 h", and must not widen the band.
        """
        sub = self.wells[self.wells["media_class"] == cls_name]
        if settling_only:
            sub = sub[(sub["amp_od"] > SETTLING_MIN_AMPLITUDE_OD)
                      & (sub["tau_h"] > TAU_BOUNDS_H[0] * 1.02)
                      & (sub["tau_h"] < TAU_BOUNDS_H[1] * 0.98)]
        values = sub[column].dropna()
        if values.empty:
            raise ValueError(f"no {cls_name} wells carry a usable {column}")
        return (float(values.quantile(quantiles[0])), float(values.quantile(quantiles[1])))

    def settling_wells(self, cls_name: str) -> pd.DataFrame:
        """The wells of one class whose settling fit is credible."""
        sub = self.wells[self.wells["media_class"] == cls_name]
        return sub[(sub["amp_od"] > SETTLING_MIN_AMPLITUDE_OD)
                   & (sub["tau_h"] > TAU_BOUNDS_H[0] * 1.02)
                   & (sub["tau_h"] < TAU_BOUNDS_H[1] * 0.98)]

    def as_assumption_values(self) -> Dict[str, Any]:
        """The values that :mod:`.assumptions` records as measured."""
        return {
            "blank_settling_amplitude_od": tuple(
                round(v, 2) for v in self.band("emulsion", "amp_od", settling_only=True)),
            "blank_settling_tau_h": tuple(
                round(v, 1) for v in self.band("emulsion", "tau_h", settling_only=True)),
            "blank_net_drift_sd_emulsion_od": round(self.net_drift_sd_by_class["emulsion"], 3),
            "blank_net_drift_sd_aqueous_od": round(self.net_drift_sd_by_class["aqueous"], 3),
        }


def _fit_settling(t: np.ndarray, y: np.ndarray) -> Tuple[float, float, float, float]:
    """Least-squares ``b_inf + amp * exp(-t/tau)``; returns (b_inf, amp, tau, rmse)."""
    from scipy.optimize import curve_fit

    def model(tt, b_inf, amp, tau):
        return b_inf + amp * np.exp(-tt / tau)

    p0 = [float(y[-5:].mean()), float(y[:5].mean() - y[-5:].mean()), 20.0]
    try:
        popt, _ = curve_fit(model, t, y, p0=p0,
                            bounds=([0.0, -1.0, TAU_BOUNDS_H[0]], [2.0, 2.0, TAU_BOUNDS_H[1]]),
                            maxfev=20000)
    except Exception:
        return (math.nan, math.nan, math.nan, math.nan)
    resid = y - model(t, *popt)
    return (float(popt[0]), float(popt[1]), float(popt[2]), float(np.sqrt(np.mean(resid ** 2))))


def measure_blank_nuisance(repo_root: Optional[Path] = None,
                           sources: Sequence[Tuple[str, str, str]] = RAW_PLATE_SOURCES,
                           ) -> BlankNuisance:
    """Measure the blank nuisance from the raw 2025 plates.

    Reads every well whose key ``Strain`` is BLANK, fits the settling form, and
    reports per-well parameters plus the across-well SD of the net change within
    each (plate, media) triplet -- the quantity a blank-paired growth test is
    actually up against.

    The contaminated Group 2 B1 blank is excluded and reported in ``excluded``.
    """
    from tecan_growth import load_plate

    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    rows: List[Dict[str, Any]] = []
    excluded: List[Dict[str, Any]] = []

    for label, values_rel, key_rel in sources:
        values = root / values_rel
        key_path = root / key_rel
        if not values.exists() or not key_path.exists():
            continue
        run = load_plate(str(values), str(key_path))
        if run.key is None:
            continue
        t = np.asarray(run.time_h, dtype=float)
        key = run.key.to_dataframe()
        well_col = "Cell" if "Cell" in key.columns else key.columns[0]
        for _, r in key.iterrows():
            if "BLANK" not in str(r.get("Strain", "")).upper():
                continue
            well = str(r[well_col]).strip()
            media = str(r.get("Media", "")).strip()
            if (label, well) in EXCLUDED_BLANK_WELLS:
                excluded.append({"group": label, "well": well, "media": media,
                                 "reason": "contaminated blank, grows to OD 1.9 (verified 2026-11-18)"})
                continue
            if well not in run.wells.columns:
                continue
            y = np.asarray(run.wells[well], dtype=float)
            ok = np.isfinite(y)
            if ok.sum() < 20:
                continue
            tt = t[ok] - t[ok][0]
            yy = y[ok]
            b_inf, amp, tau, rmse = _fit_settling(tt, yy)
            rows.append({
                "group": label,
                "well": well,
                "media": media,
                "media_class": media_class(media),
                "b0_od": float(yy[:5].mean()),
                "end_od": float(yy[-5:].mean()),
                "net_od": float(yy[-5:].mean() - yy[:5].mean()),
                "b_inf_od": b_inf,
                "amp_od": amp,
                "tau_h": tau,
                "fit_rmse_od": rmse,
                "duration_h": float(tt[-1]),
                "hf_sigma_od": float(np.std(np.diff(yy)) / math.sqrt(2.0)),
            })

    wells = pd.DataFrame(rows)
    if wells.empty:
        raise FileNotFoundError(
            "no raw 2025 plates found under %s; measure_blank_nuisance needs data/raw" % root
        )

    # Within-triplet SD of the net change: one number per (plate, media).
    per_triplet = (wells.groupby(["group", "media", "media_class"])["net_od"]
                        .agg(["count", "std"]).reset_index())
    per_triplet = per_triplet[per_triplet["count"] >= 2]
    net_sd = {
        cls_name: float(sub["std"].median())
        for cls_name, sub in per_triplet.groupby("media_class")
    }
    # The emulsion-alone figure is the one the design is sized against; fall
    # back to the aqueous figure only if a plate set carries no emulsion blanks.
    net_sd.setdefault("emulsion", net_sd.get("aqueous", float("nan")))

    by_class = (wells.groupby("media_class")
                     .agg(n_wells=("well", "count"),
                          b0_min=("b0_od", "min"), b0_max=("b0_od", "max"),
                          net_min=("net_od", "min"), net_max=("net_od", "max"),
                          amp_min=("amp_od", "min"), amp_max=("amp_od", "max"),
                          tau_min=("tau_h", "min"), tau_max=("tau_h", "max"))
                     .reset_index())

    return BlankNuisance(wells=wells, by_class=by_class,
                         net_drift_sd_by_class=net_sd, excluded=excluded)
