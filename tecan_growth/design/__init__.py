"""Design the next round of plates.

Proposal 6 of the December 2026 review: simulated experiments built on the
repository's own synthetic-curve generator and on the measured plate nuisance,
producing ready-to-run plate maps with a stated chance of success.

What the parts do:

``assumptions``
    Every input, each marked ``measured`` (with the files it came from) or
    ``placeholder`` (with the work that replaces it).  Two power figures here
    rest on placeholders and say so wherever they are printed.

``nuisance``
    The blank behaviour a design has to beat, re-derived from ``data/raw``.  Its
    finding: a pyrethroid-alone media blank settles by 0.03-0.41 OD with a time
    constant of 2.6-81 h, and three wells of one medium disagree about that by
    0.027 OD -- which is a fifth of the largest real pesticide-alone rise the lab
    has ever measured.

``effects``
    The dose ladder, and the dose-response model the power simulation assumes.

``power``
    Monte Carlo for the three questions the next round would answer, each with
    the false positive rate of the same test on the same design.

``layout``
    96-well plate maps: conditions, replicates, controls, randomised positions,
    written in the pipeline's own KEY format so the next run drops straight into
    ``load_plate``.
"""

from .assumptions import (
    DESIGN_ASSUMPTIONS,
    Assumption,
    AssumptionSet,
    format_assumption_table,
    placeholders,
)
from .effects import PESTICIDES, DoseLadder, dose_ladder, hill_response
from .nuisance import (
    SettlingBlankModel,
    measure_blank_nuisance,
    media_class,
)
from .power import (
    PowerResult,
    days_needed_for_day_comparison,
    days_needed_for_strain_difference,
    power_strain_difference,
    power_day_comparison,
    power_dose_response,
    power_growth_detection,
    wells_needed_for_growth_detection,
)

__all__ = [
    "DESIGN_ASSUMPTIONS",
    "Assumption",
    "AssumptionSet",
    "DoseLadder",
    "PESTICIDES",
    "PowerResult",
    "SettlingBlankModel",
    "days_needed_for_day_comparison",
    "days_needed_for_strain_difference",
    "power_strain_difference",
    "dose_ladder",
    "format_assumption_table",
    "hill_response",
    "measure_blank_nuisance",
    "media_class",
    "placeholders",
    "power_day_comparison",
    "power_dose_response",
    "power_growth_detection",
    "wells_needed_for_growth_detection",
]
