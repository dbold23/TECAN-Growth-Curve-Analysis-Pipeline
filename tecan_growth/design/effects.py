"""Dose ladders, and what a dose is assumed to do to growth.

The existing plates run one dose per pesticide, which is why no inhibition
constant can be estimated from them.  This module builds the ladder that fixes
that and states the effect model the power simulation assumes.

Two things are worth being explicit about.

**The ladder is geometric and wide.**  Nobody knows the in-well dose in mg/L,
so the ladder is expressed as a multiple of the dose the lab already uses and
spans 64x by default (1/8 to 8x in five steps, or 1/16 to 16x in seven).  A
narrow ladder is only safe when the half-inhibiting dose is already known; a
wide one brackets it even if the guess is 4x out either way.

**Pyrethroids get a shorter ladder.**  They are practically insoluble, and the
blanks already show the emulsion settling out by up to 0.41 OD, so the top rungs
of a wide ladder would be measuring undissolved pesticide.
:func:`dose_ladder` therefore refuses to go above
``pyrethroid_max_soluble_multiple`` for an emulsion pesticide and says so in the
returned :class:`DoseLadder`, rather than quietly producing a design that cannot
be run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .assumptions import DESIGN_ASSUMPTIONS, AssumptionSet
from .nuisance import media_class

__all__ = [
    "DoseLadder",
    "dose_ladder",
    "hill_response",
    "PESTICIDES",
]

#: The seven pesticides with growth data, and whether they go in as an
#: emulsion.  Flupyradifurone, imidacloprid, malathion, diazinon and
#: chlorpyrifos are water-soluble enough to dose as a solution; the pyrethroids
#: are not.
PESTICIDES: Dict[str, str] = {
    "permethrin": "emulsion",
    "bifenthrin": "emulsion",
    "lambda_cyhalothrin": "emulsion",
    "imidacloprid": "aqueous",
    "flupyradifurone": "aqueous",
    "malathion": "aqueous",
    "diazinon": "aqueous",
}


@dataclass
class DoseLadder:
    """A dose series for one pesticide, in multiples of the current dose."""

    pesticide: str
    multiples: Tuple[float, ...]
    media_class: str
    requested_span: float
    delivered_span: float
    truncated: bool
    note: str = ""

    @property
    def n_doses(self) -> int:
        return len(self.multiples)

    def labels(self) -> List[str]:
        """Media labels for the plate key, e.g. ``PERMETHRIN_0.125X``."""
        out = []
        for m in self.multiples:
            if m == 0:
                out.append(f"{self.pesticide.upper()}_SOLVENT")
            else:
                out.append(f"{self.pesticide.upper()}_{m:g}X".replace(".", "p"))
        return out


def dose_ladder(pesticide: str,
                n_doses: int = 5,
                *,
                span: float = 64.0,
                assumptions: Optional[AssumptionSet] = None,
                ) -> DoseLadder:
    """A geometric dose ladder centred on the lab's current dose.

    ``span`` is the ratio of the top rung to the bottom one.  Five doses over
    64x gives 1/8, 1/2.8, 1, 2.8, 8 -- each step a factor 2.83, which is coarse
    enough to cover ignorance about where inhibition starts and fine enough that
    two adjacent rungs differ by more than the measured well-to-well spread.

    For an emulsion pesticide the ladder is truncated at
    ``pyrethroid_max_soluble_multiple`` and ``truncated`` is set.
    """
    aset = assumptions or DESIGN_ASSUMPTIONS
    if n_doses < 2:
        raise ValueError("a dose ladder needs at least 2 doses")
    cls_name = PESTICIDES.get(pesticide.lower())
    if cls_name is None:
        cls_name = media_class(pesticide)
        cls_name = "emulsion" if cls_name.startswith("emulsion") else "aqueous"

    half = float(np.sqrt(span))
    lo, hi = 1.0 / half, half
    multiples = np.geomspace(lo, hi, n_doses)

    truncated = False
    note = ""
    if cls_name == "emulsion":
        cap = float(aset.value("pyrethroid_max_soluble_multiple"))
        if multiples.max() > cap:
            truncated = True
            multiples = np.geomspace(lo, cap, n_doses)
            note = (
                f"Capped at {cap:g}x the current dose: pyrethroids are practically "
                f"insoluble and the blanks already settle by up to 0.41 OD, so rungs above "
                f"the cap would be measuring undissolved pesticide rather than a dose. "
                f"The cap itself is a PLACEHOLDER; the lab's stock concentration and carrier "
                f"solvent would replace it with a real solubility limit."
            )

    multiples = tuple(float(round(m, 4)) for m in multiples)
    delivered = multiples[-1] / multiples[0]
    return DoseLadder(pesticide=pesticide.lower(), multiples=multiples,
                      media_class=cls_name, requested_span=float(span),
                      delivered_span=float(delivered), truncated=truncated, note=note)


def hill_response(dose_multiple: np.ndarray,
                  *,
                  ic50_multiple: float,
                  hill: float = 1.0,
                  baseline: float = 1.0,
                  floor: float = 0.0) -> np.ndarray:
    """Relative growth at each dose: a descending Hill curve.

    ``dose_multiple`` is in the same units as :func:`dose_ladder` -- multiples
    of the lab's current dose -- and ``ic50_multiple`` is where growth is halved.
    A dose of 0 (the solvent-only control) returns ``baseline`` exactly.

    ``floor`` is residual growth at an infinite dose; 0 means the pesticide can
    shut growth down completely.
    """
    d = np.asarray(dose_multiple, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = 1.0 / (1.0 + np.power(np.where(d > 0, d, np.nan) / ic50_multiple, hill))
    frac = np.where(d > 0, frac, 1.0)
    return floor + (baseline - floor) * frac
