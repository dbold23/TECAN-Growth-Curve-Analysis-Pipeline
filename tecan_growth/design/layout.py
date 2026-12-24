"""96-well plate maps for the next round: conditions, controls, randomised positions.

Why randomise at all
--------------------
Every existing plate is laid out in blocks: one medium per row, its blank in
columns 1-3, its strains in order after that.  That is readable and it is also
the reason several results cannot be defended.  A medium's blank and its wells
share a row, so a row-wise gradient -- evaporation at the plate edge, a
temperature tilt, a settling emulsion pipetted in one pass -- moves the blank and
the wells it is meant to correct in step, and nothing in the analysis can tell
that apart from a biological effect.  Group 2 well B1 is the clearest case: one
contaminated blank in a block layout silently re-based an entire medium.

:func:`build_plate` assigns well positions at random under constraints, so a
position effect becomes noise that spreads across every condition instead of
loading onto one.  The randomisation is seeded and the seed is written into the
plate map, so the layout is reproducible and auditable.

What the constraints are, and why
---------------------------------
* **Replicates are spread across rows and columns.**  Three wells of one
  condition never share a row, and never share a column, while the plate has
  room for that.  This is the constraint that makes a gradient show up as spread
  within a condition rather than as a shift between conditions.
* **Blanks are spread too, and there are more than three.**  The measured
  within-triplet spread says the error in a blank mean is what a growth claim has
  to clear, and that error falls as the blank count rises.  Six blanks per medium
  halves it against three.
* **Edge wells are declared, not avoided.**  Dropping the 36 edge wells of a
  96-well plate costs more than a third of the plate.  They are used, labelled
  ``edge=True`` in the map, and the analysis can then carry edge as a covariate
  or drop them after the fact.

Output
------
:meth:`PlateDesign.to_key_frame` writes the ``Cell,Media,Strain`` CSV that
``tecan_growth.load_plate`` already reads, so a plate designed here needs no new
code to analyse.  The richer :meth:`PlateDesign.to_map_frame` keeps the dose,
role and randomisation metadata the key format has no column for.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .effects import DoseLadder, dose_ladder
from .nuisance import media_class

__all__ = [
    "Condition",
    "PlateDesign",
    "PlateSet",
    "pack_plates",
    "build_plate",
    "dose_series_plate",
    "near_clone_plate",
    "audit_existing_layouts",
    "PLATE_ROWS",
    "PLATE_COLS",
]

PLATE_ROWS: Tuple[str, ...] = tuple("ABCDEFGH")
PLATE_COLS: Tuple[int, ...] = tuple(range(1, 13))


def _all_wells() -> List[str]:
    return [f"{r}{c}" for r in PLATE_ROWS for c in PLATE_COLS]


def _is_edge(well: str) -> bool:
    row, col = well[0], int(well[1:])
    return row in ("A", "H") or col in (1, 12)


@dataclass(frozen=True)
class Condition:
    """One thing to put in wells, replicated ``n_wells`` times."""

    media: str
    strain: str
    n_wells: int
    role: str = "test"           # test | blank | solvent_control | carbon_control | water_control
    dose_multiple: Optional[float] = None
    pesticide: Optional[str] = None
    note: str = ""

    @property
    def label(self) -> str:
        return f"{self.media}|{self.strain}"


@dataclass
class PlateDesign:
    """A finished plate map."""

    name: str
    conditions: Tuple[Condition, ...]
    assignment: Dict[str, Condition]          # well -> condition
    seed: int
    duration_h: float
    interval_h: float
    unused_wells: Tuple[str, ...] = ()
    constraint_report: Dict[str, Any] = field(default_factory=dict)
    notes: Tuple[str, ...] = ()

    @property
    def n_wells_used(self) -> int:
        return len(self.assignment)

    def to_map_frame(self) -> pd.DataFrame:
        """Full map: one row per well, with role, dose and edge flag."""
        rows = []
        for well in _all_wells():
            cond = self.assignment.get(well)
            if cond is None:
                rows.append({"Cell": well, "Media": "", "Strain": "", "role": "unused",
                             "dose_multiple": None, "pesticide": None,
                             "edge": _is_edge(well), "note": ""})
            else:
                rows.append({"Cell": well, "Media": cond.media, "Strain": cond.strain,
                             "role": cond.role, "dose_multiple": cond.dose_multiple,
                             "pesticide": cond.pesticide, "edge": _is_edge(well),
                             "note": cond.note})
        return pd.DataFrame(rows)

    def to_key_frame(self) -> pd.DataFrame:
        """The ``Cell,Media,Strain`` key the pipeline reads.  Unused wells are dropped."""
        df = self.to_map_frame()
        return df[df["role"] != "unused"][["Cell", "Media", "Strain"]].reset_index(drop=True)

    def write(self, directory: Path) -> Dict[str, Path]:
        """Write ``<name>_KEY.csv`` and ``<name>_MAP.csv`` into ``directory``."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        key_path = directory / f"{self.name}_KEY.csv"
        map_path = directory / f"{self.name}_MAP.csv"
        self.to_key_frame().to_csv(key_path, index=False)
        self.to_map_frame().to_csv(map_path, index=False)
        return {"key": key_path, "map": map_path}

    def ascii_grid(self, value: str = "role") -> str:
        """The plate drawn as a grid, for eyeballing the randomisation."""
        short = {"test": ".", "blank": "B", "solvent_control": "S",
                 "carbon_control": "C", "water_control": "W", "unused": " "}
        lines = ["    " + " ".join(f"{c:>2}" for c in PLATE_COLS)]
        for r in PLATE_ROWS:
            cells = []
            for c in PLATE_COLS:
                cond = self.assignment.get(f"{r}{c}")
                role = cond.role if cond else "unused"
                cells.append(short.get(role, "?") if value == "role" else (cond.strain[:2] if cond else "  "))
            lines.append(f"  {r} " + " ".join(f"{x:>2}" for x in cells))
        return "\n".join(lines)


def _spread_score(wells: Sequence[str]) -> Tuple[int, int]:
    """(repeated rows, repeated columns) among a condition's wells.  Lower is better."""
    rows = [w[0] for w in wells]
    cols = [int(w[1:]) for w in wells]
    return (len(rows) - len(set(rows)), len(cols) - len(set(cols)))


def build_plate(name: str,
                conditions: Sequence[Condition],
                *,
                seed: int = 2027,
                duration_h: float = 96.0,
                interval_h: float = 0.25,
                attempts: int = 400,
                notes: Sequence[str] = (),
                ) -> PlateDesign:
    """Assign wells at random, spreading each condition's replicates.

    Raises :class:`ValueError` if the conditions need more than 96 wells.

    The search draws ``attempts`` whole random assignments and keeps the one
    with the fewest shared rows and columns within conditions.  It is a plain
    best-of-N rather than a solver, because the objective is cheap and the
    search space is small; the chosen assignment and its score go into
    ``constraint_report`` so the result is not a black box.
    """
    total = sum(c.n_wells for c in conditions)
    if total > len(_all_wells()):
        raise ValueError(
            f"{name}: conditions need {total} wells, a 96-well plate has 96. "
            f"Split the design across plates or cut replicates."
        )
    if total == 0:
        raise ValueError(f"{name}: no conditions")

    wells = _all_wells()
    rng = np.random.default_rng(seed)

    best: Optional[Tuple[Tuple[int, int], Dict[str, Condition]]] = None
    for _ in range(attempts):
        order = list(rng.permutation(wells))
        assignment: Dict[str, Condition] = {}
        per_condition: Dict[str, List[str]] = {}
        idx = 0
        for cond in conditions:
            chosen = order[idx: idx + cond.n_wells]
            idx += cond.n_wells
            for w in chosen:
                assignment[w] = cond
            per_condition[cond.label] = chosen
        penalty = np.sum([_spread_score(ws) for ws in per_condition.values()], axis=0)
        score = (int(penalty[0]), int(penalty[1]))
        if best is None or score < best[0]:
            best = (score, assignment)
            if score == (0, 0):
                break

    assert best is not None
    score, assignment = best
    used = set(assignment)
    unused = tuple(w for w in wells if w not in used)

    per_condition_wells: Dict[str, List[str]] = {}
    for w, cond in assignment.items():
        per_condition_wells.setdefault(cond.label, []).append(w)

    report = {
        "seed": seed,
        "attempts": attempts,
        "shared_rows_within_conditions": score[0],
        "shared_cols_within_conditions": score[1],
        "n_conditions": len(conditions),
        "n_wells_used": len(used),
        "n_wells_unused": len(unused),
        "n_edge_wells_used": sum(1 for w in used if _is_edge(w)),
        "blank_wells": sum(1 for c in assignment.values() if c.role == "blank"),
        "blank_fraction_in_cols_1_3": round(
            sum(1 for w, c in assignment.items() if c.role == "blank" and int(w[1:]) <= 3)
            / max(1, sum(1 for c in assignment.values() if c.role == "blank")), 3),
        "blank_columns_used": len({int(w[1:]) for w, c in assignment.items() if c.role == "blank"}),
        "conditions_fully_spread": sum(
            1 for ws in per_condition_wells.values() if _spread_score(ws) == (0, 0)),
    }

    return PlateDesign(name=name, conditions=tuple(conditions), assignment=assignment,
                       seed=seed, duration_h=duration_h, interval_h=interval_h,
                       unused_wells=unused, constraint_report=report,
                       notes=tuple(notes))


@dataclass
class PlateSet:
    """A design that needs more than one plate, packed so blanks stay put.

    A blank only corrects the wells it shares a plate with: the settling
    amplitude and the baseline are properties of the medium *as prepared on that
    plate*, and the measured (plate, medium) bands are far wider than the
    within-triplet spread.  So the packer treats one medium -- its strains and
    its blanks -- as an indivisible block and never splits a block across plates.
    """

    name: str
    plates: Tuple[PlateDesign, ...]
    ladder: Optional[DoseLadder] = None
    notes: Tuple[str, ...] = ()

    @property
    def n_plates(self) -> int:
        return len(self.plates)

    @property
    def n_wells_used(self) -> int:
        return sum(p.n_wells_used for p in self.plates)

    def write(self, directory: Path) -> Dict[str, List[Path]]:
        paths: Dict[str, List[Path]] = {"key": [], "map": []}
        for plate in self.plates:
            written = plate.write(directory)
            paths["key"].append(written["key"])
            paths["map"].append(written["map"])
        return paths

    def summary_frame(self) -> pd.DataFrame:
        return pd.DataFrame([{
            "plate": p.name,
            "wells_used": p.n_wells_used,
            "wells_free": 96 - p.n_wells_used,
            "conditions": len(p.conditions),
            "media": len({c.media for c in p.conditions}),
            "edge_wells_used": p.constraint_report.get("n_edge_wells_used"),
            "conditions_fully_spread": p.constraint_report.get("conditions_fully_spread"),
            "seed": p.seed,
        } for p in self.plates])


def pack_plates(name: str,
                conditions: Sequence[Condition],
                *,
                seed: int = 2027,
                duration_h: float = 96.0,
                interval_h: float = 0.25,
                notes: Sequence[str] = (),
                capacity: int = 96,
                ) -> PlateSet:
    """Pack conditions onto as few plates as possible, one medium never split.

    Blocks are filled largest-first into the first plate with room -- plain
    first-fit-decreasing.  A block larger than a plate is an error, not something
    to split silently.
    """
    blocks: Dict[str, List[Condition]] = {}
    for cond in conditions:
        blocks.setdefault(cond.media, []).append(cond)

    sized = sorted(((sum(c.n_wells for c in cs), media, cs)
                    for media, cs in blocks.items()),
                   key=lambda x: -x[0])
    for size, media, _ in sized:
        if size > capacity:
            raise ValueError(
                f"{name}: medium {media!r} needs {size} wells, more than one plate holds "
                f"({capacity}). Cut its replicates or its blanks; splitting a medium across "
                f"plates would leave its wells corrected by a blank prepared separately."
            )

    bins: List[List[Condition]] = []
    bin_used: List[int] = []
    for size, _media, conds in sized:
        placed = False
        for i, used in enumerate(bin_used):
            if used + size <= capacity:
                bins[i].extend(conds)
                bin_used[i] = used + size
                placed = True
                break
        if not placed:
            bins.append(list(conds))
            bin_used.append(size)

    plates = tuple(
        build_plate(f"{name}_P{i + 1}", bin_conds, seed=seed + i,
                    duration_h=duration_h, interval_h=interval_h, notes=notes)
        for i, bin_conds in enumerate(bins)
    )
    return PlateSet(name=name, plates=plates, notes=tuple(notes))


def dose_series_plate(pesticide: str,
                      strains: Sequence[str],
                      *,
                      n_doses: int = 5,
                      n_wells: int = 3,
                      n_blanks: int = 6,
                      n_blanks_rich: Optional[int] = None,
                      rich_doses: int = 3,
                      strains_per_plate: int = 1,
                      span: float = 64.0,
                      seed: int = 2027,
                      duration_h: float = 96.0,
                      interval_h: float = 0.25,
                      name: Optional[str] = None,
                      ) -> Tuple[PlateSet, DoseLadder]:
    """Dose-series plates for one pesticide, with the controls the review asked for.

    **The whole ladder goes on one plate.**  Each dose is its own medium, so a
    packer that keeps media whole would scatter the rungs over different plates,
    and then dose is confounded with plate: any plate-to-plate shift reads as a
    dose effect.  The simulation in :func:`power.power_dose_response` shows the
    size of that confound (``plate_effect_cv``).  So plates are split by strain,
    never by dose: every plate carries the complete ladder for its strains.

    On every plate:

    * the pesticide at each dose as the only carbon source, ``n_wells`` wells
      per strain, plus ``n_blanks`` blanks at that dose;
    * the LB-background arm (dose on top of LB, the arm that measures inhibition
      of a strain that is certainly growing) at ``rich_doses`` rungs spread over
      the ladder -- lowest, middle, highest by default -- because LB wells reach
      OD 1+ and do not need a rung each to show a trend;
    * **a solvent-only control**: the carrier alone, no pesticide, which no
      existing plate has;
    * **a glucose-only control**: the 2022 plates ran glucose with pesticide and
      never glucose alone;
    * **a water-only control per strain**: PERM4 and PERM7 rise 0.01-0.12 OD in
      plain water, so carry-over is subtracted from any pesticide-alone claim;
    * an LB reference per strain and blanks for every medium.

    With the defaults one strain needs exactly 96 wells (5 doses, 3 wells, 6
    blanks, 3 LB rungs), which is why ``strains_per_plate`` defaults to 1.  A
    second strain on the same plate means giving something up; the error raised
    names the levers.  A pyrethroid ladder is capped at the placeholder
    solubility limit and the cap is recorded in the notes.
    """
    ladder = dose_ladder(pesticide, n_doses=n_doses, span=span)
    n_blanks_rich = 3 if n_blanks_rich is None else int(n_blanks_rich)
    pest = pesticide.upper()
    rich_idx = sorted({int(round(i)) for i in np.linspace(0, len(ladder.multiples) - 1,
                                                          max(0, min(rich_doses, len(ladder.multiples))))}) \
        if rich_doses > 0 else []

    base_notes: List[str] = []
    if ladder.note:
        base_notes.append(ladder.note)
    base_notes.append(
        f"Media class of {ladder.pesticide}: {media_class(pest)}. Run {duration_h:g} h at "
        f"{interval_h * 60:g} min reads."
    )
    base_notes.append(
        f"{n_blanks} blanks per pesticide-alone medium, {n_blanks_rich} per LB-background "
        f"medium: the blank mean's error is what a pesticide-alone claim has to clear, and it "
        f"barely matters once the cells reach OD 1."
    )
    base_notes.append("Whole ladder on every plate; plates split by strain so dose is never "
                      "confounded with plate.")

    set_name = name or f"NEXT_{pest}_DOSE"
    plates: List[PlateDesign] = []
    groups = [list(strains[i:i + strains_per_plate])
              for i in range(0, len(strains), strains_per_plate)]
    for gi, group in enumerate(groups):
        conditions: List[Condition] = []
        for di, (mult, label) in enumerate(zip(ladder.multiples, ladder.labels())):
            for strain in group:
                conditions.append(Condition(media=label, strain=strain, n_wells=n_wells,
                                            role="test", dose_multiple=mult,
                                            pesticide=ladder.pesticide,
                                            note="pesticide as sole carbon source"))
            conditions.append(Condition(media=label, strain="BLANK", n_wells=n_blanks,
                                        role="blank", dose_multiple=mult,
                                        pesticide=ladder.pesticide))
            if di in rich_idx:
                rich = f"{label}_LB"
                for strain in group:
                    conditions.append(Condition(media=rich, strain=strain, n_wells=n_wells,
                                                role="test", dose_multiple=mult,
                                                pesticide=ladder.pesticide,
                                                note="inhibition arm: dose on top of LB"))
                conditions.append(Condition(media=rich, strain="BLANK", n_wells=n_blanks_rich,
                                            role="blank", dose_multiple=mult,
                                            pesticide=ladder.pesticide))
        conditions.append(Condition(media=f"{pest}_SOLVENT", strain="BLANK", n_wells=n_blanks,
                                    role="blank", dose_multiple=0.0, pesticide=ladder.pesticide,
                                    note="carrier solvent at the top dose's concentration, no pesticide"))
        for strain in group:
            conditions.append(Condition(media=f"{pest}_SOLVENT", strain=strain, n_wells=n_wells,
                                        role="solvent_control", dose_multiple=0.0,
                                        pesticide=ladder.pesticide,
                                        note="does the strain grow on the carrier alone?"))
            conditions.append(Condition(media="H2O", strain=strain, n_wells=n_wells,
                                        role="water_control",
                                        note="carry-over from the starter culture"))
            conditions.append(Condition(media="GLUCOSE", strain=strain, n_wells=n_wells,
                                        role="carbon_control",
                                        note="glucose alone: the baseline the 2022 glucose arm never had"))
            conditions.append(Condition(media="LB", strain=strain, n_wells=n_wells,
                                        role="test", note="rich-medium reference"))
        conditions.append(Condition(media="H2O", strain="BLANK", n_wells=n_blanks, role="blank"))
        conditions.append(Condition(media="GLUCOSE", strain="BLANK", n_wells=n_blanks, role="blank"))
        conditions.append(Condition(media="LB", strain="BLANK", n_wells=n_blanks_rich, role="blank"))

        total = sum(c.n_wells for c in conditions)
        if total > 96:
            raise ValueError(
                f"{set_name}: strains {group} need {total} wells on one plate, a plate holds 96. "
                f"Levers, in the order that costs least: fewer rich_doses (now {rich_doses}), "
                f"fewer n_blanks (now {n_blanks}), fewer strains_per_plate (now {strains_per_plate}). "
                f"Splitting the ladder across plates is not offered, because it confounds dose with plate."
            )
        plates.append(build_plate(f"{set_name}_{'_'.join(group)}", conditions,
                                  seed=seed + gi, duration_h=duration_h,
                                  interval_h=interval_h, notes=base_notes))
    return PlateSet(name=set_name, plates=tuple(plates), ladder=ladder,
                    notes=tuple(base_notes)), ladder


def near_clone_plate(strains: Sequence[str],
                     *,
                     pesticide: str = "malathion",
                     n_wells: int = 3,
                     n_blanks: int = 6,
                     seed: int = 2027,
                     duration_h: float = 96.0,
                     interval_h: float = 0.25,
                     name: Optional[str] = None,
                     ) -> PlateDesign:
    """One plate carrying every strain of a near-clone comparison side by side.

    Meant for the malathion isolates: Mal1 to Mal8, seven of them near-identical
    genomes and Mal2 a different lineage.  Run this same plate on at least three
    dates (the report says how many dates a given difference needs).  Putting all
    strains on ONE plate is what makes the comparison possible, because a day or
    plate effect is then shared and cancels in strain-versus-strain differences.

    Media: the pesticide on top of LB (current dose), LB alone, and water.  LB is
    the arm whose growth rate is a clean number; pesticide alone is low-biomass
    and is better read with the per-well low-biomass test.  Water carries the
    carry-over control.  Blanks for every medium, interleaved.
    """
    pest = pesticide.upper()
    conds: List[Condition] = []
    for strain in strains:
        conds.append(Condition(media=f"{pest}_LB", strain=strain, n_wells=n_wells,
                               role="test", dose_multiple=1.0, pesticide=pesticide.lower(),
                               note="pesticide on top of LB, current dose"))
        conds.append(Condition(media="LB", strain=strain, n_wells=n_wells, role="test",
                               note="rich-medium reference"))
        conds.append(Condition(media="H2O", strain=strain, n_wells=n_wells,
                               role="water_control", note="carry-over from the starter culture"))
    for media in (f"{pest}_LB", "LB", "H2O"):
        conds.append(Condition(media=media, strain="BLANK", n_wells=n_blanks, role="blank"))
    total = sum(c.n_wells for c in conds)
    if total > 96:
        raise ValueError(
            f"near-clone plate needs {total} wells for {len(strains)} strains; a plate holds 96. "
            f"Reduce n_blanks (now {n_blanks}) or n_wells (now {n_wells})."
        )
    return build_plate(name or f"NEXT_{pest}_NEARCLONES", conds, seed=seed,
                       duration_h=duration_h, interval_h=interval_h,
                       notes=("All strains on one plate; repeat on at least 3 dates.",
                              "Same plate map every date, positions fixed so the plate "
                              "effect is the same across dates; re-randomize only between "
                              "replicate sets of dates.",))


# =============================================================================
# What the existing plates are missing
# =============================================================================

#: Words that mark a carrier-solvent well in a media name.
_SOLVENT_TOKENS = ("SOLVENT", "DMSO", "ETHANOL", "ETOH", "ACETONE", "METHANOL", "VEHICLE")


def audit_existing_layouts(repo_root: Optional[Path] = None) -> pd.DataFrame:
    """One row per 2025 plate: which controls its key actually contains.

    Reads the key files only.  ``solvent_control`` means a media name naming a
    carrier solvent; ``glucose_alone`` means a glucose medium with no pesticide
    in it.  ``blanks_per_medium`` is the smallest blank count of any medium.
    """
    from .nuisance import RAW_PLATE_SOURCES

    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    rows = []
    for label, _values, key_rel in RAW_PLATE_SOURCES:
        path = root / key_rel
        if not path.exists():
            continue
        key = pd.read_csv(path)
        key.columns = [c.strip() for c in key.columns]
        key = key.dropna(subset=["Media", "Strain"]).reset_index(drop=True)
        media = key["Media"].astype(str).str.upper()
        strain = key["Strain"].astype(str).str.upper()
        blanks = key[strain.str.contains("BLANK")]
        per_medium = blanks.groupby(blanks["Media"].astype(str).str.upper()).size()
        glucose = media[media.str.contains("GLUC")]
        rows.append({
            "plate": label,
            "wells_keyed": len(key),
            "media": media.nunique(),
            "solvent_control": bool(media.apply(lambda m: any(t in m for t in _SOLVENT_TOKENS)).any()),
            "glucose_alone": bool((~glucose.str.contains("|".join(["PERM", "BIF", "CYH", "MAL", "IMID", "FLUP", "DIAZ"]))).any()),
            "water_control": bool(media.str.contains("H2O|WATER").any()),
            "blanks_per_medium_min": int(per_medium.min()) if len(per_medium) else 0,
            "max_rows_spanned_by_a_medium": int(
                key.groupby(media)["Cell"].apply(lambda c: c.astype(str).str[0].nunique()).max()),
        })
    return pd.DataFrame(rows)
