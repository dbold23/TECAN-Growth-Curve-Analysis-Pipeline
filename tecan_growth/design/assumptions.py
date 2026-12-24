"""Every number the design simulation stands on, with its provenance.

Why this module exists
----------------------
Proposal 6 ("next-experiment design") was ranked *after* proposals 1 and 2 in
the review, because the honest version of it needs a detection limit (1) and
between-day variance numbers (2).  Neither exists yet.  The design work can
still be done now -- the plate geometry, the dose ladder, the randomisation and
the Monte Carlo machinery do not depend on those numbers -- but the moment a
power figure is quoted, the reader has to know which inputs were measured and
which were assumed.

So every input lives here as an :class:`Assumption` carrying a ``status``:

``measured``
    Derived from files in this repository.  ``source`` names the files and the
    wells, and ``derived_by`` names the script that re-derives it.  Change the
    data, re-run the script, get a new number.

``placeholder``
    A stand-in.  ``blocked_on`` names the piece of work that replaces it, and
    ``rationale`` says where the stand-in came from and which way it is likely
    to be wrong.  Any report that uses one prints it in a PLACEHOLDERS block.

Nothing in here is hand-tuned to make a power curve look good.  The measured
entries are reproduced by ``scripts/16_design_next_round.py --remeasure``; the
placeholders are deliberately on the pessimistic side of what little is known,
so that a design judged adequate here is not judged adequate by optimism.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

__all__ = [
    "Assumption",
    "AssumptionSet",
    "DESIGN_ASSUMPTIONS",
    "placeholders",
    "format_assumption_table",
]


@dataclass(frozen=True)
class Assumption:
    """One input to the design simulation."""

    key: str
    value: Any
    units: str
    status: str                     # 'measured' | 'placeholder'
    summary: str
    source: str = ""
    derived_by: str = ""
    blocked_on: str = ""
    rationale: str = ""

    def __post_init__(self) -> None:
        if self.status not in ("measured", "placeholder"):
            raise ValueError(f"{self.key}: status must be measured or placeholder, got {self.status!r}")
        if self.status == "measured" and not self.source:
            raise ValueError(f"{self.key}: a measured assumption must name its source")
        if self.status == "placeholder" and not self.blocked_on:
            raise ValueError(f"{self.key}: a placeholder must name what unblocks it")

    @property
    def is_placeholder(self) -> bool:
        return self.status == "placeholder"


class AssumptionSet:
    """A keyed collection of :class:`Assumption` with value lookup."""

    def __init__(self, assumptions: Sequence[Assumption]):
        self._items: Dict[str, Assumption] = {}
        for a in assumptions:
            if a.key in self._items:
                raise ValueError(f"duplicate assumption key {a.key!r}")
            self._items[a.key] = a

    def __getitem__(self, key: str) -> Assumption:
        return self._items[key]

    def __iter__(self):
        return iter(self._items.values())

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, key: object) -> bool:
        return key in self._items

    def value(self, key: str) -> Any:
        """The value alone.  Use this in the simulation code."""
        return self._items[key].value

    def keys(self) -> List[str]:
        return list(self._items)

    def placeholders(self) -> List[Assumption]:
        return [a for a in self._items.values() if a.is_placeholder]

    def measured(self) -> List[Assumption]:
        return [a for a in self._items.values() if not a.is_placeholder]

    def replace(self, key: str, value: Any, *, source: str, derived_by: str = "",
                summary: Optional[str] = None) -> "AssumptionSet":
        """Return a copy with ``key`` promoted to a measured value.

        This is the hook the sibling threads use: once proposal 1 reports a
        detection limit, ``replace('detection_limit_od', 0.07, source=...)``
        turns the placeholder into a measured input and the reports stop
        flagging it.
        """
        old = self._items[key]
        new = Assumption(
            key=key,
            value=value,
            units=old.units,
            status="measured",
            summary=summary or old.summary,
            source=source,
            derived_by=derived_by,
        )
        items = list(self._items.values())
        items = [new if a.key == key else a for a in items]
        return AssumptionSet(items)

    def to_records(self) -> List[Dict[str, Any]]:
        return [
            {
                "key": a.key,
                "value": a.value,
                "units": a.units,
                "status": a.status,
                "summary": a.summary,
                "source": a.source or a.blocked_on,
                "rationale": a.rationale,
            }
            for a in self._items.values()
        ]


# =============================================================================
# The inputs
# =============================================================================
#
# MEASURED entries are re-derived by
# ``python scripts/16_design_next_round.py --remeasure``, which reads the four
# 2025 plates under data/raw/ with ``tecan_growth.load_plate`` and recomputes
# the blank nuisance bands.  The values below are that script's output at the
# commit that added this module; the script asserts they still hold.

_MEASURED: List[Assumption] = [
    Assumption(
        key="blank_settling_amplitude_od",
        value=(0.03, 0.41),
        units="OD600",
        status="measured",
        summary=(
            "Fall of a pyrethroid-ALONE media blank over a run, fitted as "
            "b(t) = b_inf + amp * exp(-t/tau).  This is the emulsion settling out, "
            "and it is the single largest nuisance standing between a plate reader "
            "and a low-biomass growth claim."
        ),
        source=(
            "18 pyrethroid-alone blank wells: Group1 C1-C3 (bifenthrin) and E1-E3 "
            "(lambda-cyhalothrin), Group2 E1-E3, Group3 E1-E3, Group4 C1-C3 "
            "(permethrin) and E1-E3, read from data/raw/ with tecan_growth.load_plate"
        ),
        derived_by="tecan_growth.design.nuisance.measure_blank_nuisance",
    ),
    Assumption(
        key="blank_settling_tau_h",
        value=(2.6, 81.1),
        units="hours",
        status="measured",
        summary="Time constant of that fall.  Fast settling (2-10 h) sits inside the lag phase of a slow grower.",
        source="the same 18 pyrethroid-alone blank wells",
        derived_by="tecan_growth.design.nuisance.measure_blank_nuisance",
    ),
    Assumption(
        key="blank_net_drift_sd_emulsion_od",
        value=0.027,
        units="OD600",
        status="measured",
        summary=(
            "Across-well SD, within one media on one plate, of the blank's net change "
            "over the run.  A pesticide-alone well is compared against the blank mean, "
            "so this is what a real rise has to clear."
        ),
        source=(
            "six (plate, media) triplets of pyrethroid-alone blanks; per-triplet SD of "
            "net change 0.010-0.048 OD, median 0.027"
        ),
        derived_by="tecan_growth.design.nuisance.measure_blank_nuisance",
    ),
    Assumption(
        key="blank_net_drift_sd_aqueous_od",
        value=0.014,
        units="OD600",
        status="measured",
        summary="The same quantity for LB, water, malathion, imidacloprid and flupyradifurone blanks.",
        source=(
            "41 aqueous blank wells over the four 2025 plates, in 14 (plate, media) triplets. "
            "Driven by two wandering wells: Group2 A1 (LB) rises 0.189 OD and Group1 B1 (H2O) "
            "rises 0.158 OD over their runs, while the other 39 move under 0.04 OD. So an "
            "aqueous blank is usually quiet and occasionally is not, which is itself a design "
            "input: it is why the layouts below carry more than three blanks per medium"
        ),
        derived_by="tecan_growth.design.nuisance.measure_blank_nuisance",
    ),
    Assumption(
        key="well_sigma_od",
        value=0.0009,
        units="OD600",
        status="measured",
        summary="Per-read high-frequency noise of a median real well at low OD.",
        source=(
            "synthetic_data/src/noise_models.py NOISE_PRESETS['medium'], calibrated from "
            "96 Group 3 wells (sigma_hat median 0.00127 whole-trace, 0.00114 over OD 0.05-0.20)"
        ),
        derived_by="synthetic_data (already in the repository)",
    ),
    Assumption(
        key="replicate_shared_sigma_fraction",
        value=0.76,
        units="fraction",
        status="measured",
        summary=(
            "Fraction of a well's noise that is COMMON to the three wells of a condition. "
            "Averaging replicates therefore buys far less than 1/sqrt(3)."
        ),
        source=(
            "synthetic_data/src/data_generator.py REPLICATE_SHARED_SIGMA_FRACTION; "
            "measured averaging ratio 0.848 over 24 Group 3 conditions against 0.577 for "
            "independent noise"
        ),
        derived_by="synthetic_data (already in the repository)",
    ),
    Assumption(
        key="replicate_mu_cv",
        value=0.10,
        units="fraction",
        status="measured",
        summary="Well-to-well biological spread in growth rate within one condition on one plate.",
        source="synthetic_data/src/data_generator.py DEFAULT_REPLICATE_MU_CV, from real plateau CV 1.9-21.5 %",
        derived_by="synthetic_data (already in the repository)",
    ),
    Assumption(
        key="replicate_a_cv",
        value=0.05,
        units="fraction",
        status="measured",
        summary="Well-to-well spread in final yield within one condition on one plate.",
        source="synthetic_data/src/data_generator.py DEFAULT_REPLICATE_A_CV",
        derived_by="synthetic_data (already in the repository)",
    ),
    Assumption(
        key="pesticide_alone_observed_rise_od",
        value=(0.12, 0.17),
        units="OD600",
        status="measured",
        summary=(
            "The largest real pesticide-alone rise in the dataset: PERM4 and PERM7 on "
            "permethrin, 6/6 wells.  The design is sized to detect an effect this size, "
            "because it is the only one the lab has ever seen."
        ),
        source=(
            "Group 4 permethrin wells, verified 2026-11-18 and re-checked 2026-12-24; "
            "the same strains also rise 0.01-0.12 OD in plain water, so the water control "
            "is part of the claim"
        ),
        derived_by="prior Jue Lab review threads",
    ),
]

_MEASURED += [
    Assumption(
        key="detection_limit_split_fit_od",
        value=0.041,
        units="OD600",
        status="measured",
        summary=(
            "Largest apparent growth returned by any clean blank well when each well is "
            "split into a falling baseline plus a rising growth curve, with no blank "
            "subtraction.  The detection limit of the per-well low-biomass test."
        ),
        source=(
            "PR #4 (per-well low-biomass growth test), results/low_biomass/blank_screen.csv: "
            "106 clean blanks over the 11 plates, maximum 0.041 OD"
        ),
        derived_by="scripts/15_low_biomass_growth_test.py on PR #4",
    ),
    Assumption(
        key="spike_in_detectability_emulsion",
        value=(0.56, 0.72),
        units="fraction detected",
        status="measured",
        summary=(
            "Chance that early growth of 0.10-0.15 OD added to a real settling pyrethroid "
            "blank is detected by that same test.  The cross-check for this module's "
            "blank-paired simulation (48-74 % at 0.15 OD depending on hold time and wells)."
        ),
        source="PR #4 spike-in on real blank wells, results/low_biomass/spike_in.csv",
        derived_by="scripts/15_low_biomass_growth_test.py on PR #4",
    ),
]

_PLACEHOLDERS: List[Assumption] = [
    Assumption(
        key="detection_limit_od",
        value=0.08,
        units="OD600",
        status="placeholder",
        summary=(
            "Smallest rise a single pesticide-alone well shows under BLANK-PAIRED analysis "
            "(well minus the mean of its medium's blanks).  Every blank-paired 'can we "
            "detect growth' figure in this module scales with it.  The per-well split-fit "
            "limit, 0.041 OD, is recorded separately and measured."
        ),
        blocked_on=(
            "a spike-in on real blanks run through the blank-paired statistic itself; PR #4 "
            "measured the split-fit statistic, not this one"
        ),
        rationale=(
            "Not transferable from PR #4's 0.041 OD: put into this module's own blank-paired "
            "test it raises the false positive rate on emulsions from 6 % to 10 %, which is "
            "the reason to prefer the split-fit analysis for the next plates. "
            "Set to 0.08 OD = 3 x the measured 0.027 OD across-well settling SD of an "
            "emulsion blank, i.e. a rough 95 % one-sided bound for a single well. It is a "
            "stand-in for a spike-recovery experiment and is likely OPTIMISTIC, because it "
            "counts only the settling spread and not the carry-over that makes IMID2, IMID8 "
            "and four of five malathion strains rise as much in water as in pesticide."
        ),
    ),
    Assumption(
        key="between_day_mu_cv",
        value=0.35,
        units="fraction",
        status="placeholder",
        summary=(
            "Day-to-day spread in growth rate for the same strain and medium, over and "
            "above the well-to-well spread.  Decides how many repeat days an operator or "
            "reproducibility comparison needs."
        ),
        blocked_on=(
            "proposal 2 (PR #9) merged, and refitted on more than the 3 LB run dates it "
            "currently has"
        ),
        rationale=(
            "Kept at the conservative end of what PR #9 measured on 2022 Group 5 LB (log "
            "scale of max slope, so SDs read as CVs): day-to-day 0.15 with a 95 % interval "
            "of 0-0.33, plate row 0.23 [0-0.45], well 0.38 [0.30-0.45]; a triplicate mean "
            "from one new run sits about 0.30 from the strain's long-run value, 0.28 after "
            "dropping the 8 flagged wells.  With only 3 dates the day SD is an upper bound "
            "of about the well SD, so 0.35 is the top of its interval, not its centre.  The "
            "report also sweeps 0.15 and 0.25.  Operator, year and strain set still change "
            "together in that data, so it says nothing about an operator effect.  2022 wells "
            "are much noisier than 2025 ones (well SD 0.05-0.15 within a 2025 plate), partly "
            "an edge-row effect with rows A and H reading low."
        ),
    ),
    Assumption(
        key="strain_by_day_mu_cv",
        value=0.15,
        units="fraction",
        status="placeholder",
        summary=(
            "How much one strain's growth rate moves from day to day RELATIVE to its "
            "neighbours on the same plate.  A shared day effect cancels when strains share a "
            "plate; this part does not."
        ),
        blocked_on=(
            "more than the 3 LB run dates PR #9 has: with three dates the interaction cannot "
            "be separated from zero"
        ),
        rationale=(
            "PR #9's point estimate on 2022 Group 5 LB, not a ceiling: 0.15 with a 95 % "
            "interval of 0-0.32, or 0.20 [0-0.34] without the 8 replicate-flagged wells; the "
            "plate-wide run-date effect is 0 [0-0.23].  The data cannot tell it from zero, so "
            "it is held as a stated assumption and the report sweeps it up to 0.33.  The "
            "glucose plates do identify the component, but in OD units on near-zero growth "
            "(0.004 OD/h on a mean max slope of 0.010, about 0.4 relative), which does not "
            "carry over to rich medium."
        ),
    ),
    Assumption(
        key="between_day_a_cv",
        value=0.15,
        units="fraction",
        status="placeholder",
        summary="Day-to-day spread in final yield.",
        blocked_on="proposal 2, the well-level variance model",
        rationale=(
            "Set to 3 x the within-plate yield CV of 0.05, on the same reasoning as "
            "between_day_mu_cv.  Final yield is usually the steadier parameter, which is why "
            "this is lower than the growth-rate figure."
        ),
    ),
    Assumption(
        key="inhibition_ic50_dose_fraction",
        value=0.5,
        units="fraction of the current single dose",
        status="placeholder",
        summary=(
            "Where the dose that halves growth sits relative to the dose the lab already "
            "uses.  The dose ladder is centred on it."
        ),
        blocked_on=(
            "the lab: the stock concentration, carrier solvent and final in-well dose per "
            "pesticide are recorded in no file, so no dose is known in mg/L"
        ),
        rationale=(
            "Bifenthrin plus LB slows growth to 0.57-0.73 of the LB rate at the current "
            "dose, so that dose is somewhere near, probably just under, the half-inhibiting "
            "dose; 0.5 puts IC50 just below it.  A ladder centred this way brackets "
            "inhibition if the guess is within about 4x either way, which is why the default "
            "ladder spans 64x rather than 10x."
        ),
    ),
    Assumption(
        key="inhibition_hill_slope",
        value=1.0,
        units="dimensionless",
        status="placeholder",
        summary="Steepness of the dose-response curve.",
        blocked_on="any dose series at all; the existing plates have one dose per pesticide",
        rationale=(
            "A slope of 1 is the shallow, hardest-to-detect case and the usual default where "
            "nothing is known.  A steeper real curve makes the ladder easier to resolve, not "
            "harder, so this choice is conservative for the power figures."
        ),
    ),
    Assumption(
        key="pyrethroid_max_soluble_multiple",
        value=4.0,
        units="multiple of the current dose",
        status="placeholder",
        summary=(
            "How far above the current dose a pyrethroid can be pushed before it stops "
            "dissolving and the well is measuring emulsion instead of chemistry."
        ),
        blocked_on="the lab: the carrier solvent and stock concentration per pesticide",
        rationale=(
            "The review's own caution.  Pyrethroids are practically insoluble in water and "
            "the blanks already show the emulsion settling out by 0.03-0.41 OD, so the "
            "upper rungs of a wide ladder may be undissolved.  4x is a guess chosen to be "
            "restrictive: it makes the module refuse the top of a 64x ladder for pyrethroids "
            "and recommend the solvent-matched design instead."
        ),
    ),
]

DESIGN_ASSUMPTIONS = AssumptionSet(_MEASURED + _PLACEHOLDERS)


def placeholders(assumptions: Optional[AssumptionSet] = None) -> List[Assumption]:
    """The assumptions a reader must not mistake for measurements."""
    return (assumptions or DESIGN_ASSUMPTIONS).placeholders()


def format_assumption_table(assumptions: Optional[AssumptionSet] = None,
                            *, markdown: bool = True) -> str:
    """Render the assumption set, placeholders first and plainly marked."""
    aset = assumptions or DESIGN_ASSUMPTIONS
    lines: List[str] = []
    ph = aset.placeholders()
    if ph:
        lines.append("### Placeholders -- not measured, do not quote as results")
        lines.append("")
        for a in ph:
            lines.append(f"- **{a.key} = {a.value} {a.units}**  ")
            lines.append(f"  {a.summary}  ")
            lines.append(f"  _Replaced by:_ {a.blocked_on}  ")
            lines.append(f"  _Why this stand-in:_ {a.rationale}")
            lines.append("")
    lines.append("### Measured from the data in this repository")
    lines.append("")
    for a in aset.measured():
        lines.append(f"- **{a.key} = {a.value} {a.units}**  ")
        lines.append(f"  {a.summary}  ")
        lines.append(f"  _Source:_ {a.source}")
        lines.append("")
    text = "\n".join(lines)
    return text if markdown else text.replace("**", "").replace("_", "")
