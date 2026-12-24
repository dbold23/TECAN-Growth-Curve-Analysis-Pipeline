"""What each candidate design would actually be able to show.

Three questions, three Monte Carlo experiments.  Each one simulates whole wells
through the measured nuisance -- settling emulsion blanks, 76 %-shared replicate
noise, biological spread -- runs the analysis a person would run, and reports
how often it gets the right answer.  Each also runs a **null arm** where the
effect is genuinely absent, so a reported power always comes with the false
positive rate of the same test on the same design.  A test that "detects" growth
80 % of the time is worthless if it also detects it in 40 % of dead wells, and
that is exactly the trap the current 0.15 OD gate was built to avoid.

The three:

:func:`power_growth_detection`
    Can ``n_wells`` pesticide-alone wells, judged against ``n_blanks`` blanks of
    the same medium, show a rise of ``true_rise_od``?  This is proposal 1's
    question, sized for the next plate.

:func:`power_dose_response`
    Can a dose ladder show that growth falls with dose, and how precisely does it
    pin the half-inhibiting dose?

:func:`power_day_comparison`
    How many repeat days does it take to tell two operators, or two protocols,
    apart -- or to put a believable bound on the difference?

Every figure these return is conditional on the inputs in
:mod:`tecan_growth.design.assumptions`, and two of the three lean on a
placeholder.  Each result carries ``placeholders_used`` so a report cannot quote
the number without the caveat.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .assumptions import DESIGN_ASSUMPTIONS, AssumptionSet
from .effects import DoseLadder, hill_response
from .nuisance import SettlingBlankModel

__all__ = [
    "PowerResult",
    "power_growth_detection",
    "power_dose_response",
    "power_day_comparison",
    "power_strain_difference",
    "days_needed_for_strain_difference",
    "wells_needed_for_growth_detection",
    "days_needed_for_day_comparison",
]


@dataclass
class PowerResult:
    """One Monte Carlo experiment's answer."""

    question: str
    power: float
    false_positive_rate: float
    n_sims: int
    design: Dict[str, Any] = field(default_factory=dict)
    extra: Dict[str, Any] = field(default_factory=dict)
    placeholders_used: Tuple[str, ...] = ()

    @property
    def usable(self) -> bool:
        """Power at or above 0.8 with the false positive rate held at or under 0.05."""
        return self.power >= 0.80 and self.false_positive_rate <= 0.05

    def summary(self) -> str:
        verdict = "adequate" if self.usable else "NOT adequate"
        tail = ""
        if self.placeholders_used:
            tail = f"  [rests on placeholders: {', '.join(self.placeholders_used)}]"
        return (f"{self.question}: power {self.power:.0%}, "
                f"false positives {self.false_positive_rate:.1%} -- {verdict}{tail}")


# =============================================================================
# Shared machinery
# =============================================================================

def _time_grid(duration_h: float, interval_h: float) -> np.ndarray:
    n = int(round(duration_h / interval_h)) + 1
    return np.arange(n, dtype=float) * interval_h


def _gompertz(t: np.ndarray, A: float, mu: float, lam: float) -> np.ndarray:
    """OD over time.  ``mu`` is the OD/h slope at the inflection, as the pipeline defines it."""
    if A <= 0:
        return np.zeros_like(t)
    e = np.e
    return A * np.exp(-np.exp((mu * e / A) * (lam - t) + 1.0))


def _correlated_well_noise(clean: np.ndarray, n_wells: int, sigma_base: float,
                           shared_fraction: float,
                           rng: np.random.Generator) -> np.ndarray:
    """``n_wells`` noisy copies of ``clean`` sharing ``shared_fraction`` of their noise.

    Reproduces the measured averaging ratio: with a shared fraction of 0.76 the
    mean of three wells has 0.85 of one well's sigma, not 0.58.
    """
    sigma = sigma_base * (1.0 + np.asarray(clean))          # sigma grows with OD, slope 1
    shared = rng.normal(0.0, 1.0, size=clean.size) * shared_fraction
    indep = rng.normal(0.0, 1.0, size=(n_wells, clean.size)) * np.sqrt(
        max(1.0 - shared_fraction ** 2, 0.0))
    return np.asarray(clean) + (shared + indep) * sigma


def _blank_paired_rise(wells: np.ndarray, blanks: np.ndarray,
                       baseline_points: int = 5) -> np.ndarray:
    """Per-well rise over the run after subtracting the blank mean.

    This is the pipeline's own ``delta_od = max(od) - mean(od[:5])`` statistic
    (01_growth_curve_analysis.py:289), applied per well instead of to the
    replicate average, on the blank-subtracted trace.
    """
    blank_mean = blanks.mean(axis=0)
    corrected = np.maximum(wells - blank_mean, 0.0)
    return corrected.max(axis=1) - corrected[:, :baseline_points].mean(axis=1)


# =============================================================================
# 1. Can we see growth on the pesticide alone?
# =============================================================================

def power_growth_detection(true_rise_od: float,
                           *,
                           n_wells: int = 3,
                           n_blanks: int = 3,
                           media_class_name: str = "emulsion",
                           duration_h: float = 96.0,
                           interval_h: float = 0.25,
                           lag_h: float = 12.0,
                           pre_settle_h: float = 0.0,
                           n_sims: int = 400,
                           alpha: float = 0.05,
                           assumptions: Optional[AssumptionSet] = None,
                           seed: int = 42,
                           ) -> PowerResult:
    """Chance of showing a real ``true_rise_od`` rise on pesticide alone.

    The test is the one the lab can defend: a one-sided t-test of the
    blank-paired per-well rise against the detection limit, where the detection
    limit is what proposal 1 is supposed to measure.  The null arm is the same
    design with no growth at all -- only settling blanks and noise -- so the
    reported false positive rate includes the settling artifact that currently
    gives CISPERM1 and CYPERM2 a spurious 0.07 OD.

    ``pre_settle_h`` is the design lever that actually moves this number.  It is
    the time the dispensed medium sits in the plate at run temperature, with no
    cells in it, before inoculation: the emulsion settles during it, so what
    remains when the run starts is ``amp * exp(-pre_settle_h / tau)``.  Adding
    replicate wells and blanks barely helps here, because the dominant term is
    each well's OWN settling deviation and that does not average down; removing
    the settling before the measurement starts does.
    """
    from scipy import stats

    aset = assumptions or DESIGN_ASSUMPTIONS
    rng = np.random.default_rng(seed)
    t = _time_grid(duration_h, interval_h)
    blank_model = SettlingBlankModel.for_media_class(media_class_name,
                                                     duration_h=duration_h)
    if pre_settle_h > 0:
        blank_model = blank_model.after_pre_settling(pre_settle_h)
    sigma_base = float(aset.value("well_sigma_od"))
    shared = float(aset.value("replicate_shared_sigma_fraction"))
    a_cv = float(aset.value("replicate_a_cv"))
    limit = float(aset.value("detection_limit_od"))

    def one_trial(rise: float) -> bool:
        # Wells and blanks come off the same plate, so each well sits on its own
        # draw from the same settling media and the blanks are an independent
        # draw of the same thing.
        well_blanks = blank_model.sample_wells(t, n_wells, rng)
        ref_blanks = blank_model.sample_wells(t, n_blanks, rng)
        if rise > 0:
            per_well_A = rise * (1.0 + rng.normal(0.0, a_cv, size=n_wells))
            growth = np.vstack([_gompertz(t, A=max(a, 1e-6), mu=max(a, 1e-6) / 20.0, lam=lag_h)
                                for a in per_well_A])
        else:
            growth = np.zeros((n_wells, t.size))
        clean_mean = growth.mean(axis=0)
        noisy = _correlated_well_noise(clean_mean, n_wells, sigma_base, shared, rng)
        wells = well_blanks + (noisy - clean_mean) + growth
        rises = _blank_paired_rise(wells, ref_blanks)
        if n_wells < 2:
            return bool(rises[0] > limit)
        tstat, p = stats.ttest_1samp(rises, limit, alternative="greater")
        return bool(np.isfinite(p) and p < alpha)

    hits = sum(one_trial(true_rise_od) for _ in range(n_sims))
    false_hits = sum(one_trial(0.0) for _ in range(n_sims))

    return PowerResult(
        question=(f"detect a {true_rise_od:.2f} OD rise on {media_class_name} pesticide alone, "
                  f"{n_wells} wells vs {n_blanks} blanks"),
        power=hits / n_sims,
        false_positive_rate=false_hits / n_sims,
        n_sims=n_sims,
        design={"n_wells": n_wells, "n_blanks": n_blanks,
                "media_class": media_class_name, "duration_h": duration_h,
                "detection_limit_od": limit},
        placeholders_used=("detection_limit_od",),
    )


def wells_needed_for_growth_detection(true_rise_od: float,
                                      *,
                                      media_class_name: str = "emulsion",
                                      blanks_per_media: Optional[int] = None,
                                      max_wells: int = 12,
                                      target_power: float = 0.80,
                                      n_sims: int = 300,
                                      assumptions: Optional[AssumptionSet] = None,
                                      seed: int = 42,
                                      ) -> Dict[str, Any]:
    """Smallest replicate count that reaches ``target_power`` with false positives under 5 %."""
    trace: List[Dict[str, Any]] = []
    for n in range(3, max_wells + 1):
        n_blanks = blanks_per_media if blanks_per_media is not None else n
        res = power_growth_detection(true_rise_od, n_wells=n, n_blanks=n_blanks,
                                     media_class_name=media_class_name,
                                     n_sims=n_sims, assumptions=assumptions,
                                     seed=seed + n)
        trace.append({"n_wells": n, "n_blanks": n_blanks,
                      "power": res.power, "fpr": res.false_positive_rate})
        if res.power >= target_power and res.false_positive_rate <= 0.05:
            return {"n_wells": n, "n_blanks": n_blanks, "reached": True, "trace": trace}
    return {"n_wells": None, "n_blanks": None, "reached": False, "trace": trace}


# =============================================================================
# 2. Does growth fall with dose, and where is the half-inhibiting dose?
# =============================================================================

def power_dose_response(ladder: DoseLadder,
                        *,
                        n_wells: int = 3,
                        background: str = "LB",
                        baseline_mu: float = 0.15,
                        baseline_A: float = 1.6,
                        n_sims: int = 400,
                        alpha: float = 0.05,
                        ic50_multiple: Optional[float] = None,
                        max_inhibition: float = 1.0,
                        plate_effect_cv: float = 0.0,
                        assumptions: Optional[AssumptionSet] = None,
                        seed: int = 7,
                        ) -> PowerResult:
    """Chance that a dose ladder shows inhibition, and how well it pins IC50.

    The response measured is maximum slope over the run -- model-free, because
    the Ki work showed that a model-based inhibition constant is not identifiable
    from these data and a Gompertz rate is not a specific growth rate anyway.
    The test for inhibition is a Spearman correlation between dose and growth
    rate across all wells, which assumes only that the effect is monotone.

    The null arm gives every dose the same growth, so the false positive rate
    covers a ladder that merely looks ordered because of plate position or
    replicate spread.

    ``max_inhibition`` is the largest fraction of growth the pesticide can remove
    at an infinite dose.  1.0 shuts growth down completely and is the easy case;
    bifenthrin plus LB at the current dose slows growth by 27-43 %, so 0.35 is
    the realistic stress test.

    ``plate_effect_cv`` multiplies each dose rung by its own lognormal factor.
    Zero is a ladder on one plate.  A positive value is a ladder whose rungs sit
    on different plates or days, where a plate shift is indistinguishable from a
    dose effect; use ``between_day_mu_cv`` (a placeholder) to size it.

    ``extra['ic50_recovery']`` reports the spread of the fitted half-inhibiting
    dose over the simulations: the median, the central 90 % interval, and the
    fraction of fits landing within a factor of two of the truth.  A ladder can
    easily pass the monotone test and still place IC50 anywhere, which is the
    difference between "the pesticide inhibits" and "the pesticide inhibits at
    this dose".
    """
    from scipy import stats
    from scipy.optimize import curve_fit

    aset = assumptions or DESIGN_ASSUMPTIONS
    rng = np.random.default_rng(seed)
    hill = float(aset.value("inhibition_hill_slope"))
    ic50 = float(ic50_multiple if ic50_multiple is not None
                 else aset.value("inhibition_ic50_dose_fraction"))
    mu_cv = float(aset.value("replicate_mu_cv"))
    doses = np.asarray(ladder.multiples, dtype=float)

    plate_sd = float(np.sqrt(np.log1p(plate_effect_cv ** 2))) if plate_effect_cv > 0 else 0.0
    floor = 1.0 - float(max_inhibition)

    def simulate(effect: bool) -> Tuple[np.ndarray, np.ndarray]:
        rel = (hill_response(doses, ic50_multiple=ic50, hill=hill, floor=floor)
               if effect else np.ones_like(doses))
        rung = np.exp(rng.normal(0.0, plate_sd, size=doses.size)) if plate_sd else np.ones_like(doses)
        mu_true = baseline_mu * rel * rung
        obs_mu = np.concatenate([
            m * (1.0 + rng.normal(0.0, mu_cv, size=n_wells)) for m in mu_true])
        obs_dose = np.repeat(doses, n_wells)
        return obs_dose, np.maximum(obs_mu, 0.0)

    def detects(effect: bool) -> bool:
        d, m = simulate(effect)
        rho, p = stats.spearmanr(d, m)
        return bool(np.isfinite(p) and p < alpha and rho < 0)

    hits = sum(detects(True) for _ in range(n_sims))
    false_hits = sum(detects(False) for _ in range(n_sims))

    # IC50 recovery, on the simulations where an effect is present.
    def model(d, ic, top, bottom):
        return bottom + (top - bottom) / (1.0 + np.power(d / ic, hill))

    fitted: List[float] = []
    for _ in range(n_sims):
        d, m = simulate(True)
        try:
            popt, _ = curve_fit(model, d, m, p0=[max(ic50, 1e-3), baseline_mu, baseline_mu * floor],
                                bounds=([doses.min() / 100.0, 0.0, 0.0],
                                        [doses.max() * 100.0, baseline_mu * 5.0, baseline_mu * 5.0]),
                                maxfev=20000)
            fitted.append(float(popt[0]))
        except Exception:
            continue
    fitted_arr = np.asarray(fitted, dtype=float)
    if fitted_arr.size:
        within_2x = float(np.mean((fitted_arr >= ic50 / 2.0) & (fitted_arr <= ic50 * 2.0)))
        recovery = {
            "true_ic50_multiple": ic50,
            "median_fitted": float(np.median(fitted_arr)),
            "p05_fitted": float(np.quantile(fitted_arr, 0.05)),
            "p95_fitted": float(np.quantile(fitted_arr, 0.95)),
            "within_2x_of_truth": within_2x,
            "n_fits": int(fitted_arr.size),
            "inside_ladder": bool(doses.min() <= ic50 <= doses.max()),
        }
    else:
        recovery = {"n_fits": 0, "note": "no dose-response fit converged"}

    return PowerResult(
        question=(f"show inhibition of {ladder.pesticide} across {ladder.n_doses} doses "
                  f"spanning {ladder.delivered_span:.0f}x, {n_wells} wells per dose"),
        power=hits / n_sims,
        false_positive_rate=false_hits / n_sims,
        n_sims=n_sims,
        design={"pesticide": ladder.pesticide, "doses": list(doses),
                "n_wells_per_dose": n_wells, "background": background,
                "ladder_truncated": ladder.truncated,
                "max_inhibition": max_inhibition, "plate_effect_cv": plate_effect_cv},
        extra={"ic50_recovery": recovery},
        placeholders_used=("inhibition_ic50_dose_fraction", "inhibition_hill_slope")
        + (("pyrethroid_max_soluble_multiple",) if ladder.truncated else ()),
    )


# =============================================================================
# 3. How many repeat days does a reproducibility comparison need?
# =============================================================================

def power_day_comparison(*,
                         n_days_per_arm: int = 3,
                         n_strains: int = 8,
                         n_wells: int = 3,
                         true_arm_ratio: float = 1.5,
                         n_sims: int = 600,
                         alpha: float = 0.05,
                         assumptions: Optional[AssumptionSet] = None,
                         seed: int = 11,
                         ) -> PowerResult:
    """Chance of detecting a ``true_arm_ratio`` difference between two arms.

    An "arm" is whatever is being compared -- two operators, two protocols, two
    read intervals -- run on ``n_days_per_arm`` separate days each, with the same
    ``n_strains`` strains in ``n_wells`` wells per strain per day.  The test is a
    two-sample t-test on per-day strain-averaged log growth rate, with the day as
    the unit of analysis, because a day is what the effect would ride on.

    Using the day as the unit is the whole point.  The drafts' operator
    comparison had one run per operator, which is zero degrees of freedom however
    many wells it contained; adding wells to one day cannot fix that.

    ``true_arm_ratio=1.0`` makes the arms identical and the power becomes a second
    estimate of the false positive rate.  ``extra['detectable_ratio_80']`` reports
    the smallest ratio this design can see at 80 % power.
    """
    from scipy import stats

    aset = assumptions or DESIGN_ASSUMPTIONS
    rng = np.random.default_rng(seed)
    day_cv = float(aset.value("between_day_mu_cv"))
    well_cv = float(aset.value("replicate_mu_cv"))
    # Work in logs: a CV maps to a log-SD of sqrt(log(1+cv^2)).
    day_sd = float(np.sqrt(np.log1p(day_cv ** 2)))
    well_sd = float(np.sqrt(np.log1p(well_cv ** 2)))

    def arm_day_means(ratio: float, n_days: int) -> np.ndarray:
        day_effects = rng.normal(0.0, day_sd, size=n_days)
        well_noise = rng.normal(0.0, well_sd, size=(n_days, n_strains, n_wells))
        per_day = np.log(ratio) + day_effects[:, None, None] + well_noise
        return per_day.mean(axis=(1, 2))

    def detects(ratio: float, n_days: int) -> bool:
        a = arm_day_means(1.0, n_days)
        b = arm_day_means(ratio, n_days)
        if n_days < 2:
            return False                      # no within-arm variance to test against
        _, p = stats.ttest_ind(a, b)
        return bool(np.isfinite(p) and p < alpha)

    hits = sum(detects(true_arm_ratio, n_days_per_arm) for _ in range(n_sims))
    false_hits = sum(detects(1.0, n_days_per_arm) for _ in range(n_sims))

    # Smallest ratio this design can see at 80 %.
    detectable = None
    for ratio in (1.1, 1.2, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0):
        p = sum(detects(ratio, n_days_per_arm) for _ in range(max(n_sims // 3, 100)))
        if p / max(n_sims // 3, 100) >= 0.80:
            detectable = ratio
            break

    return PowerResult(
        question=(f"tell two arms apart at a {true_arm_ratio:g}x growth-rate difference, "
                  f"{n_days_per_arm} days per arm"),
        power=hits / n_sims,
        false_positive_rate=false_hits / n_sims,
        n_sims=n_sims,
        design={"n_days_per_arm": n_days_per_arm, "n_strains": n_strains,
                "n_wells": n_wells, "unit_of_analysis": "run day"},
        extra={"detectable_ratio_80": detectable,
               "between_day_mu_cv": day_cv,
               "note": ("n_days_per_arm = 1 is the drafts' design and can never reach "
                        "significance: with one day per arm there is no within-arm variance "
                        "to test against, which is why the published 'none of 12 tests "
                        "significant' result was vacuous rather than negative.")},
        placeholders_used=("between_day_mu_cv",),
    )


def days_needed_for_day_comparison(true_arm_ratio: float = 1.5,
                                   *,
                                   max_days: int = 10,
                                   target_power: float = 0.80,
                                   n_sims: int = 400,
                                   assumptions: Optional[AssumptionSet] = None,
                                   seed: int = 11,
                                   **kwargs: Any,
                                   ) -> Dict[str, Any]:
    """Smallest number of run days per arm that reaches ``target_power``."""
    trace: List[Dict[str, Any]] = []
    for n in range(2, max_days + 1):
        res = power_day_comparison(n_days_per_arm=n, true_arm_ratio=true_arm_ratio,
                                   n_sims=n_sims, assumptions=assumptions,
                                   seed=seed + n, **kwargs)
        trace.append({"n_days_per_arm": n, "power": res.power,
                      "fpr": res.false_positive_rate})
        if res.power >= target_power and res.false_positive_rate <= 0.08:
            return {"n_days_per_arm": n, "reached": True, "trace": trace}
    return {"n_days_per_arm": None, "reached": False, "trace": trace}


# =============================================================================
# 4. Do near-identical strains grow differently?  One plate, several dates.
# =============================================================================

def power_strain_difference(*,
                            n_days: int = 3,
                            n_clones: int = 7,
                            n_wells: int = 3,
                            true_ratio: float = 1.5,
                            target: str = "outlier_lineage",
                            well_cv: Optional[float] = None,
                            row_cv: float = 0.0,
                            n_sims: int = 600,
                            alpha: float = 0.05,
                            assumptions: Optional[AssumptionSet] = None,
                            seed: int = 21,
                            ) -> PowerResult:
    """Chance of detecting a real growth-rate difference between strains on one plate.

    All ``n_clones`` near-clones plus one more strain sit on the SAME plate, run on
    ``n_days`` dates.  Putting them on one plate is the point: a day effect is shared
    by every strain on it and cancels in a strain-versus-strain difference, so only the
    strain-by-day and well variance remain.  The existing 2022 plates cannot do this --
    only two of the malathion strains were repeated and every difference sits inside
    day noise.

    ``target`` is what is being tested:

    ``'outlier_lineage'``
        the extra strain (a different lineage) grows ``true_ratio`` times as fast as
        the clones, which are all identical.  The test is a one-sample t-test, over
        days, of its log rate minus the clones' mean log rate.
    ``'one_clone'``
        one clone differs from the other ``n_clones - 1`` by ``true_ratio``, tested the
        same way with a Bonferroni correction over all ``n_clones`` clones, because
        nobody knows in advance which clone to single out.

    The null arm sets ``true_ratio`` to 1 and reports how often the test fires anyway.
    """
    from scipy import stats

    aset = assumptions or DESIGN_ASSUMPTIONS
    rng = np.random.default_rng(seed)
    wcv = float(well_cv if well_cv is not None else aset.value("replicate_mu_cv"))
    sd_well = float(np.sqrt(np.log1p(wcv ** 2)))
    sd_sd = float(np.sqrt(np.log1p(float(aset.value("strain_by_day_mu_cv")) ** 2)))
    sd_row = float(np.sqrt(np.log1p(row_cv ** 2))) if row_cv > 0 else 0.0
    n_strains = n_clones + 1
    n_tests = 1 if target == "outlier_lineage" else n_clones
    a_level = alpha / n_tests

    def trial(ratio: float) -> bool:
        # log mean rate per (day, strain): strain-by-day plus the mean of its wells
        base = np.zeros(n_strains)
        base[-1 if target == "outlier_lineage" else 0] = np.log(ratio)
        by_day = rng.normal(0.0, sd_sd, size=(n_days, n_strains))
        wells = rng.normal(0.0, sd_well, size=(n_days, n_strains, n_wells))
        if sd_row > 0:
            wells = wells + rng.normal(0.0, sd_row, size=(n_days, n_strains, n_wells))
        day_strain = base[None, :] + by_day + wells.mean(axis=2)   # shared day effect cancels
        if target == "outlier_lineage":
            diffs = day_strain[:, -1] - day_strain[:, :n_clones].mean(axis=1)
            if n_days < 2:
                return False
            _, p = stats.ttest_1samp(diffs, 0.0)
            return bool(np.isfinite(p) and p < a_level and diffs.mean() > 0)
        hits = False
        for c in range(n_clones):
            others = [i for i in range(n_clones) if i != c]
            diffs = day_strain[:, c] - day_strain[:, others].mean(axis=1)
            if n_days < 2:
                return False
            _, p = stats.ttest_1samp(diffs, 0.0)
            hits = hits or bool(np.isfinite(p) and p < a_level)
        return hits

    power = sum(trial(true_ratio) for _ in range(n_sims)) / n_sims
    fpr = sum(trial(1.0) for _ in range(n_sims)) / n_sims
    return PowerResult(
        question=(f"detect a {true_ratio:g}x growth-rate difference ({target.replace('_', ' ')}) "
                  f"on one plate of {n_strains} strains, {n_days} dates, {n_wells} wells each"),
        power=power,
        false_positive_rate=fpr,
        n_sims=n_sims,
        design={"n_days": n_days, "n_clones": n_clones, "n_wells": n_wells,
                "target": target, "well_cv": wcv, "row_cv": row_cv,
                "bonferroni_tests": n_tests},
        placeholders_used=("strain_by_day_mu_cv",),
    )


def days_needed_for_strain_difference(true_ratio: float,
                                      *,
                                      max_days: int = 10,
                                      target_power: float = 0.80,
                                      n_sims: int = 400,
                                      seed: int = 21,
                                      **kwargs: Any,
                                      ) -> Dict[str, Any]:
    """Smallest number of dates that reaches ``target_power`` for a strain difference."""
    for n in range(2, max_days + 1):
        r = power_strain_difference(n_days=n, true_ratio=true_ratio, n_sims=n_sims,
                                    seed=seed + n, **kwargs)
        if r.power >= target_power and r.false_positive_rate <= 0.08:
            return {"n_days": n, "reached": True}
    return {"n_days": None, "reached": False}
