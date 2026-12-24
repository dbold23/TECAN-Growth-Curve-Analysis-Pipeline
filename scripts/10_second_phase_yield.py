#!/usr/bin/env python3
"""
Add the total yield to the results table, without touching any fitted number.

Reads results/tables/all_groups_results.csv and, for every curve with a
Gompertz fit, the blank-subtracted curve that fit was made on. Writes
results/tables/second_phase_yield.csv: the original identifying and Gompertz
columns copied through unchanged, plus the columns from
tecan_growth.second_phase. The script checks that the copied columns are
identical to the input before it writes anything.

    python scripts/10_second_phase_yield.py
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tecan_growth.second_phase import COLUMNS, second_phase  # noqa: E402

KEPT = ["group", "strain", "is_good", "max_od", "truncation_time",
        "gompertz_a", "gompertz_mu", "gompertz_lambda", "fit_r_squared"]


def load_curves(data_dir: Path) -> dict:
    """Curve name -> (hours, od) for every *_DATA.csv in one group's directory.

    Names and the time column are read the way 01_growth_curve_analysis.py
    reads them, so each curve is the one its fit was made on.
    """
    curves = {}
    for path in sorted(data_dir.glob("*_DATA.csv")):
        table = pd.read_csv(path, float_precision="round_trip")
        time_columns = [c for c in table.columns if re.match(r"^\s*time\b", str(c), re.IGNORECASE)]
        if not time_columns:
            continue
        hours = table[time_columns[0]].to_numpy(float)
        if len(hours) and np.nanmax(hours) > 1000:
            hours = hours / 3600.0
        for column in table.columns:
            if column != time_columns[0]:
                name = column.replace("_blanked", "").replace("_", "-")
                curves[name] = (hours, table[column].to_numpy(float))
    return curves


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results", default=str(ROOT / "results/tables/all_groups_results.csv"))
    parser.add_argument("--config", default=str(ROOT / "scripts/config.yaml"))
    parser.add_argument("--output", default=str(ROOT / "results/tables/second_phase_yield.csv"))
    args = parser.parse_args()

    results = pd.read_csv(args.results)
    groups = yaml.safe_load(open(args.config))["groups"]
    curves = {g: load_curves(ROOT / spec["data_dir"]) for g, spec in groups.items()}

    rows, missing = [], []
    for row in results.itertuples(index=False):
        extra = dict.fromkeys(COLUMNS)
        if pd.notna(row.gompertz_a):
            curve = curves.get(row.group, {}).get(str(row.strain))
            if curve is None:
                missing.append(f"{row.group}:{row.strain}")
            else:
                extra = second_phase(*curve, row.gompertz_a, row.gompertz_mu,
                                     row.gompertz_lambda, row.truncation_time)
        rows.append(extra)

    out = pd.concat([results[KEPT].reset_index(drop=True), pd.DataFrame(rows, columns=COLUMNS)], axis=1)
    pd.testing.assert_frame_equal(out[KEPT], results[KEPT].reset_index(drop=True))
    out.to_csv(args.output, index=False)

    good = out[out.is_good & out.total_yield.notna()]
    print(f"wrote {args.output}: {len(out)} curves, {len(good)} accepted with a yield")
    print(good.yield_status.value_counts().to_string())
    for label, value in (("A", good.gompertz_a), ("total yield", good.total_yield)):
        share = value / good.max_od
        print(f"{label:>12} below 90% of max OD: {(share < 0.9).sum():2d}   "
              f"within 5%: {((share - 1).abs() <= 0.05).sum():2d}   of {len(good)}")
    if missing:
        print("no curve found for:", ", ".join(missing))
    return 0


if __name__ == "__main__":
    sys.exit(main())
