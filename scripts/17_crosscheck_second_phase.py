#!/usr/bin/env python3
"""
Cross-check the atlas's model-free late phases against the fitted second
Gompertz phase (``results/tables/second_phase_yield.csv``, written by
``scripts/10_second_phase_yield.py`` on the figures branch).

The two answer different questions and are not meant to agree everywhere:

* The fit calls "two phases" whenever a second Gompertz improves the fit to
  the residual after the first-phase window, including a slow tail of the
  first phase that never forms a separate rate peak.
* The atlas calls a late phase only when the growth rate makes a new peak
  after a pause (multiphase), or the OD rises again after a plateau or a
  decline (creep, dip_recover).

Usage::

    python scripts/17_crosscheck_second_phase.py path/to/second_phase_yield.csv
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ATLAS = ROOT / "results" / "phase_atlas"
LATE = {"multiphase", "multiphase_decline", "single_creep", "dip_recover"}


def main(path):
    s = pd.read_csv(path)
    s = s[s.yield_status.notna()].copy()
    s["plate"] = s.group.str.replace("Group", "G")
    s["media"] = s.strain.str.split("-").str[0]
    s["st"] = s.strain.str.split("-", n=1).str[1].str.upper()
    w = pd.read_csv(ATLAS / "wells.csv")
    ph = pd.read_csv(ATLAS / "phases.csv")
    gp = ph[ph.kind != "decline"].sort_values("t_start")
    later = pd.DataFrame([{"plate": k[0], "well": k[1], "later_gain": d.delta_od.iloc[1:].sum()}
                          for k, d in gp.groupby(["plate", "well"])])
    w = w.merge(later, on=["plate", "well"], how="left")
    w["later_gain"] = w.later_gain.fillna(0.0)
    w["has_late"] = w.shape_class.isin(LATE)
    w["st"] = w.strain.str.upper()
    agg = w.groupby(["plate", "media", "st"]).agg(
        n_wells=("well", "size"), n_wells_late=("has_late", "sum"),
        atlas_later_gain=("later_gain", "median"), atlas_phase1_end_h=("phase1_end_h", "median"),
        atlas_classes=("shape_class", ",".join)).reset_index()
    m = s.merge(agg, on=["plate", "media", "st"], how="left")
    m["atlas_late_phase"] = m.n_wells_late * 3 >= m.n_wells * 2
    cols = ["group", "strain", "yield_status", "second_phase_a", "truncation_time", "atlas_classes",
            "atlas_late_phase", "atlas_later_gain", "atlas_phase1_end_h"]
    m[cols].to_csv(ATLAS / "crosscheck_second_phase.csv", index=False, float_format="%.4g")
    print(pd.crosstab(m.yield_status, m.atlas_late_phase))


if __name__ == "__main__":
    main(sys.argv[1])
