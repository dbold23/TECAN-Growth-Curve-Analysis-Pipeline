#!/usr/bin/env python3
"""
Refit the Group 2 malathion + LB curves without the contaminated blank.

Well B1 on the Group 2 plate is a malathion + LB blank that grew (it reaches
OD 1.9). The published table subtracts it, with the two clean blanks B2 and
B3, from every malathion + LB curve. This script leaves that table alone and
writes the corrected fits beside it:

    results/tables/group2_malathion_lb_reblanked.csv

Each row holds the published A, mu, lambda and verdict next to the refit made
with B1 left out, under the same settings as the published run
(scripts/config.yaml), plus the total yield from tecan_growth.second_phase.

    python scripts/11_reblank_group2_malathion.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tecan_growth.analyze import analyze_curve  # noqa: E402
from tecan_growth.io import load_plate  # noqa: E402
from tecan_growth.preprocess import preprocess_plate  # noqa: E402
from tecan_growth.second_phase import COLUMNS, second_phase  # noqa: E402
from tecan_growth.settings import AnalysisSettings  # noqa: E402

GROUP, MEDIA, BAD_BLANK = "Group2", "MALATHIONANDLB", "B1"
PUBLISHED = ["is_good", "gompertz_a", "gompertz_mu", "gompertz_lambda", "fit_r_squared", "truncation_time"]


def main() -> int:
    spec = yaml.safe_load(open(ROOT / "scripts/config.yaml"))["groups"][GROUP]
    key = pd.read_csv(ROOT / spec["raw_key"])
    well_column = key.columns[0]
    assert (key[well_column] == BAD_BLANK).sum() == 1, f"{BAD_BLANK} not found once in the key"
    with tempfile.TemporaryDirectory() as tmp:
        clean_key = Path(tmp) / "key_without_bad_blank.csv"
        key[key[well_column] != BAD_BLANK].to_csv(clean_key, index=False)
        plate = preprocess_plate(load_plate(ROOT / spec["raw_values"], clean_key))

    settings = AnalysisSettings.from_config()
    published = pd.read_csv(ROOT / "results/tables/all_groups_results.csv")
    published = published[published.group == GROUP].set_index("strain")

    rows = []
    conditions = plate.conditions[plate.conditions.media.str.upper() == MEDIA]
    for cond in conditions.itertuples(index=False):
        time, od = plate.curve(cond.curve_id)
        result = analyze_curve(time, od, cond.curve_id, settings, media=cond.media, strain=cond.strain)
        name = f"{cond.media}-{cond.strain}"
        row = {"group": GROUP, "strain": name, "blank_wells": cond.n_blank_wells}
        row.update({f"published_{c}": published.loc[name, c] for c in PUBLISHED})
        fit = result.fit if result.fit_succeeded else None
        cut = result.truncation.truncation_time if result.truncation is not None else None
        row.update(is_good=bool(result.is_good), classification_reason=result.legacy.classification.reason,
                   gompertz_a=fit.a_opt if fit else None, gompertz_mu=fit.mu_opt if fit else None,
                   gompertz_lambda=fit.lambda_opt if fit else None,
                   fit_r_squared=fit.r_squared if fit else None, truncation_time=cut,
                   max_od=float(pd.Series(od).max()))
        row.update(second_phase(time, od, fit.a_opt, fit.mu_opt, fit.lambda_opt, cut)
                   if fit else dict.fromkeys(COLUMNS))
        rows.append(row)

    out = pd.DataFrame(rows)
    path = ROOT / "results/tables/group2_malathion_lb_reblanked.csv"
    out.to_csv(path, index=False)
    print(f"wrote {path}")
    print(out[["strain", "blank_wells", "published_is_good", "is_good", "published_gompertz_a", "gompertz_a",
               "published_gompertz_mu", "gompertz_mu", "max_od", "total_yield", "yield_status"]]
          .round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
