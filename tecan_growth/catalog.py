"""
Every plate run the lab has, loaded the same way.

The repository holds eleven plate runs in two layouts:

* **2025, Groups 1-4** (one plate per folder): a TECAN values table plus a
  ``Cell, Media, Strain`` key. Media names already say which pesticide is in
  the well (``MALATHION``, ``MALATHIONANDLB``, ``LB``, ``H2O``).
* **2022, Group 5** (Nate Walton, five run dates) and **2018, Group 6**
  (Dominique Scott, two run dates): one *stacked* values file and one stacked
  key per group, with ``Name`` and ``Date`` columns saying which plate a row
  belongs to. Media are short codes (``P`` pesticide, ``G`` pesticide +
  glucose, ``LB``) and the pesticide is only in the strain name
  (``Mal 4``, ``Imid 1Y``, ``Diaz 28``). Blank wells are spelled ``Blank``,
  ``Blank Mal``, ``Mal Blank`` and so on.

:func:`load_catalog` returns one :class:`PlateBundle` per run date, each with
a :class:`~tecan_growth.io.PlateRun` (raw wells, time in hours, temperature
when recorded), a :class:`~tecan_growth.plate.PlateKey` whose media names
follow the 2025 convention, and a ``blank_map`` saying which blank wells serve
which media. ``bundle.preprocess()`` runs the standard blank subtraction with
that map.

What the 2022/2018 conversion assumes, and keeps visible
----------------------------------------------------------
* ``P`` -> ``{PESTICIDE}``, ``G`` -> ``{PESTICIDE}ANDG``, ``LB`` ->
  ``{PESTICIDE}ANDLB``. **No file says whether the 2022/2018 LB wells contain
  pesticide.** The ``ANDLB`` name follows the April preprocessing; the
  original code is kept in ``key.table.media_code`` so any analysis can
  regroup by it. Use ``lb_means="LB"`` to name them plain ``LB`` instead.
* A blank named for a pesticide (``Blank Mal``) serves that pesticide in its
  medium code. A plain ``Blank`` serves every pesticide of its medium code on
  that date. A pesticide with neither falls back to the other blanks of the
  same code on that date, with a note, because the base medium is the same.
* Strain names become the 2025 style: ``Mal 4 `` -> ``MAL4``,
  ``Imid 1Y`` -> ``IMID1Y``.

Nothing here averages across run dates: a strain repeated on three dates stays
three separate conditions on three plates, which is what a day-to-day variance
model needs.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

from .io import PlateRun, load_plate
from .plate import PlateKey, normalize_well, well_sort_key

PathLike = Union[str, Path]

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = REPO_ROOT / "data" / "raw"

#: 2025 plates: group -> (folder, values file, key file).
GROUPS_2025 = {
    "G1": ("Group1", "GrowthRate_ Group1_Values.csv", "GROUP1_KEY_V2.csv"),
    "G2": ("Group 2", "GrowthRate_GROUP2_DATA.csv", "GrowthRate_GROUP2_KEY.csv"),
    "G3": ("Group 3", "GROUP3_VALUES.csv", "GROUP3_KEY.csv"),
    "G4": ("Group 4", "G4_VALUES.csv", "G4_KEY.csv"),
}

#: Stacked multi-date groups: group -> (folder, values file, key file, year).
STACKED_GROUPS = {
    "G5": ("Group5", "Group5_DATA.csv", "Group5_KEY.csv", 2022),
    "G6": ("Group6", "Group6_DATA.csv", "Group6_KEY.csv", 2018),
}

#: Strain-name prefix -> pesticide (media name stem).
PESTICIDE_PREFIXES = {"imid": "IMIDACLOPRID", "mal": "MALATHION", "diaz": "DIAZINON"}

_STRAIN_RE = re.compile(r"^\s*(imid|mal|diaz)\s*(.*?)\s*$", re.IGNORECASE)
_BLANK_RE = re.compile(r"^\s*(?:blank\s*(imid|mal|diaz)?|(imid|mal|diaz)\s*blank)\s*$", re.IGNORECASE)


@dataclass
class PlateBundle:
    """One plate run: raw wells, key, the blank wells each media uses, and provenance."""
    plate_id: str                 # 'G2', 'G5-20220730'
    group: str                    # 'G2', 'G5'
    year: int
    run: PlateRun
    key: PlateKey
    blank_map: Optional[Dict[str, List[str]]] = None   # None = the key's own per-media blanks
    operator: Optional[str] = None
    date: Optional[str] = None    # 'YYYY-MM-DD' when known
    notes: List[str] = field(default_factory=list)

    def preprocess(self, **kwargs):
        """:func:`~tecan_growth.preprocess.preprocess_plate` with this plate's blank map."""
        from .preprocess import preprocess_plate
        kwargs.setdefault("blank_map", self.blank_map)
        return preprocess_plate(self.run, self.key, **kwargs)

    def blank_wells_for(self, media: str) -> List[str]:
        if self.blank_map is not None and media in self.blank_map:
            return list(self.blank_map[media])
        return self.key.blank_wells(media)

    def summary(self) -> Dict[str, Any]:
        t = self.key.table
        used = t[t.in_use]
        return {
            "plate_id": self.plate_id, "group": self.group, "year": self.year,
            "operator": self.operator, "date": self.date,
            "n_wells": int(len(used)), "n_blank_wells": int(used.is_blank.sum()),
            "n_conditions": int(len(self.key.conditions().query("~is_blank"))),
            "n_cycles": self.run.n_cycles, "duration_h": round(self.run.duration_h, 2),
            "interval_min": round(self.run.interval_h * 60, 1) if self.run.n_cycles > 1 else None,
            "has_temperature": self.run.temperature_c is not None,
            "media": ", ".join(self.key.media_names),
        }


# =============================================================================
# 2025 plates
# =============================================================================

def load_2025_group(group: str, raw_dir: PathLike = DEFAULT_RAW_DIR) -> PlateBundle:
    folder, values, key = GROUPS_2025[group]
    base = Path(raw_dir) / folder
    run = load_plate(base / values, base / key)
    return PlateBundle(plate_id=group, group=group, year=2025, run=run, key=run.key,
                       notes=list(run.warnings))


# =============================================================================
# 2022 / 2018 stacked plates
# =============================================================================

def strain_id(label: str) -> Optional[str]:
    """``'Mal 4 '`` -> ``'MAL4'``, ``'Imid 1Y'`` -> ``'IMID1Y'``; None for a blank or an unknown prefix."""
    if label is None or _BLANK_RE.match(str(label)):
        return None
    m = _STRAIN_RE.match(str(label))
    if not m:
        return None
    suffix = re.sub(r"\s+", "", m.group(2)).upper()
    return f"{m.group(1).upper()}{suffix}"


def pesticide_of(label: str) -> Optional[str]:
    m = _STRAIN_RE.match(str(label)) if label is not None else None
    return PESTICIDE_PREFIXES[m.group(1).lower()] if m else None


def blank_pesticide(label: str) -> Union[None, str, bool]:
    """For a blank label: its pesticide (``'MALATHION'``), True for a plain ``Blank``; None if not a blank."""
    m = _BLANK_RE.match(str(label)) if label is not None else None
    if not m:
        return None
    p = m.group(1) or m.group(2)
    return PESTICIDE_PREFIXES[p.lower()] if p else True


def media_name(code: str, pesticide: str, lb_means: str = "ANDLB") -> str:
    code = str(code).strip().upper()
    if code == "P":
        return pesticide
    if code == "G":
        return f"{pesticide}ANDG"
    if code == "LB":
        return f"{pesticide}ANDLB" if lb_means == "ANDLB" else "LB"
    return f"{pesticide}_{code}"


def _read_stacked(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _split_stacked_run(data: pd.DataFrame, source: str) -> PlateRun:
    """One date's rows of a stacked values file -> PlateRun (time in hours)."""
    cols = list(data.columns)
    if "Time [s]" in cols:
        t = data["Time [s]"].to_numpy(dtype=float) / 3600.0
    elif "timeh" in cols:
        t = data["timeh"].to_numpy(dtype=float)
    else:
        raise ValueError(f"{source}: no time column ('Time [s]' or 'timeh')")
    temp_col = next((c for c in cols if c.lower().startswith("temp")), None)
    well_cols = [c for c in cols if normalize_well(c) is not None and c not in ("Name", "Date")]
    wells = data[well_cols].apply(pd.to_numeric, errors="coerce")
    wells.columns = [normalize_well(c) for c in well_cols]
    # Rows past the end of a shorter run are all-NaN in every well (2018 file)
    keep = wells.notna().any(axis=1).to_numpy() & np.isfinite(t)
    wells = wells[keep].reset_index(drop=True)
    wells.index = np.arange(1, len(wells) + 1)
    t = t[keep]
    temp = data[temp_col].to_numpy(dtype=float)[keep] if temp_col else None
    if temp is not None and not np.isfinite(temp).any():
        temp = None
    # Drop wells with no reading at all on this date (unused positions)
    wells = wells.loc[:, wells.notna().any(axis=0)]
    wells = wells[sorted(wells.columns, key=lambda w: (int(w[1:]), w[0]))]
    return PlateRun(time_h=t, wells=wells, temperature_c=temp, source={"path": source, "format": "stacked_csv"})


def _stacked_key(key_rows: pd.DataFrame, lb_means: str, notes: List[str]):
    """Build a PlateKey (+ media_code/pesticide columns) and blank map for one date."""
    rows = []
    for _, r in key_rows.iterrows():
        well = normalize_well(r["Cell"])
        label = r["Strain"]
        code = str(r["Media"]).strip().upper() if pd.notna(r["Media"]) else ""
        if well is None or pd.isna(label) or not str(label).strip() or not code:
            continue
        label = str(label).strip()
        bp = blank_pesticide(label)
        if bp is not None:
            rows.append({"well": well, "code": code, "label": label, "blank": True,
                         "pesticide": bp if isinstance(bp, str) else None, "strain": "BLANK"})
            continue
        pest = pesticide_of(label)
        sid = strain_id(label)
        if pest is None or sid is None:
            notes.append(f"Well {well}: strain '{label}' has no Imid/Mal/Diaz prefix; well skipped")
            continue
        rows.append({"well": well, "code": code, "label": label, "blank": False, "pesticide": pest, "strain": sid})
    tab = pd.DataFrame(rows)
    samples = tab[~tab.blank]
    blanks = tab[tab.blank]

    blank_map: Dict[str, List[str]] = {}
    for (code, pest), _ in samples.groupby(["code", "pesticide"]):
        media = media_name(code, pest, lb_means)
        same_code = blanks[blanks.code == code]
        specific = list(same_code[same_code.pesticide == pest].well)
        generic = list(same_code[~same_code.pesticide.map(lambda v: isinstance(v, str))].well)
        chosen = specific or generic
        if not chosen and len(same_code):
            chosen = list(same_code.well)
            notes.append(f"{media}: no blank for this pesticide in medium '{code}'; "
                         f"using the other '{code}' blank(s) {', '.join(chosen)} ({', '.join(same_code.label)})")
        elif not chosen:
            notes.append(f"{media}: no blank well in medium '{code}' on this plate; curves are not blank-corrected")
        if media in blank_map:  # lb_means='LB' merges pesticides into one media
            chosen = sorted(set(blank_map[media]) | set(chosen), key=well_sort_key)
        blank_map[media] = sorted(chosen, key=well_sort_key)

    # Media label for each blank well in the key: its own pesticide's media when
    # it names one, else the code-level shared label.
    def blank_media(r):
        if isinstance(r.pesticide, str):
            return media_name(r.code, r.pesticide, lb_means)
        served = sorted(m for m, ws in blank_map.items() if r.well in ws)
        return served[0] if len(served) == 1 else f"{r.code} (shared blank)"

    key_df = pd.DataFrame({
        "Cell": tab.well,
        "Media": [blank_media(r) if r.blank else media_name(r.code, r.pesticide, lb_means) for r in tab.itertuples()],
        "Strain": tab.strain,
    })
    key = PlateKey.from_dataframe(key_df, blank_labels=("blank",))
    extra = tab.set_index("well")
    key.table["media_code"] = key.table.well.map(extra.code)
    key.table["pesticide"] = key.table.well.map(extra.pesticide)
    key.table["label_original"] = key.table.well.map(extra.label)
    return key, blank_map


def load_stacked_group(group: str, raw_dir: PathLike = DEFAULT_RAW_DIR, lb_means: str = "ANDLB") -> List[PlateBundle]:
    """Split a stacked 2022/2018 group into one :class:`PlateBundle` per run date."""
    folder, values, keyfile, year = STACKED_GROUPS[group]
    base = Path(raw_dir) / folder
    data = _read_stacked(base / values)
    key = _read_stacked(base / keyfile)
    bundles = []
    for date in sorted(key["Date"].dropna().unique()):
        notes: List[str] = []
        d_rows = data[data["Date"] == date]
        k_rows = key[key["Date"] == date]
        if d_rows.empty:
            continue
        run = _split_stacked_run(d_rows, f"{base / values} [Date={date}]")
        pkey, bmap = _stacked_key(k_rows, lb_means, notes)
        missing = [w for w in pkey.table[pkey.table.in_use].well if w not in run.wells.columns]
        if missing:
            notes.append(f"Keyed wells with no readings were dropped: {', '.join(missing)}")
            pkey.table.loc[pkey.table.well.isin(missing), "in_use"] = False
            bmap = {m: [w for w in ws if w not in missing] for m, ws in bmap.items()}
        run.key = pkey
        ds = str(int(date))
        iso = f"{ds[:4]}-{ds[4:6]}-{ds[6:]}"
        run.metadata["date"] = iso
        operator = str(k_rows["Name"].dropna().iloc[0]) if "Name" in k_rows and k_rows["Name"].notna().any() else None
        run.metadata["user"] = operator
        bundles.append(PlateBundle(plate_id=f"{group}-{ds}", group=group, year=year, run=run, key=pkey,
                                   blank_map=bmap, operator=operator, date=iso, notes=notes + run.warnings))
    return bundles


# =============================================================================
# Everything
# =============================================================================

def load_catalog(raw_dir: PathLike = DEFAULT_RAW_DIR, groups: Optional[Sequence[str]] = None,
                 lb_means: str = "ANDLB") -> List[PlateBundle]:
    """
    All plate runs (11 with the committed data), in group/date order.

    ``groups`` limits it, e.g. ``['G5']``. ``lb_means`` is passed to the
    2022/2018 conversion (see the module notes).
    """
    wanted = list(groups) if groups else list(GROUPS_2025) + list(STACKED_GROUPS)
    out: List[PlateBundle] = []
    for g in wanted:
        if g in GROUPS_2025:
            out.append(load_2025_group(g, raw_dir))
        elif g in STACKED_GROUPS:
            out.extend(load_stacked_group(g, raw_dir, lb_means))
        else:
            raise KeyError(f"Unknown group '{g}' (known: {', '.join(list(GROUPS_2025) + list(STACKED_GROUPS))})")
    return out


def catalog_summary(bundles: Sequence[PlateBundle]) -> pd.DataFrame:
    return pd.DataFrame([b.summary() for b in bundles])
