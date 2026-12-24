"""The 2025 plate curves (Groups 1-4) and the February 2026 human audit.

``data/raw/Group*/**/*_DATA.csv`` hold the blank-subtracted triplicate means
the pipeline fits.  ``results/tables/validation_audit.csv`` is one person's
check of the pipeline's GOOD/BAD call on 92 of them: 84 'correct', 1 'wrong',
7 'unsure'.  That gives 85 real curves with a human-confirmed label.  It is
not an independent label set: the auditor was shown the pipeline's call and
asked whether it was right, so it measures agreement with a confirmed
pipeline call, not accuracy against blind truth.

Group 2's blank well B1 grew to OD 1.9 (verified Nov 2026), so every Group 2
curve blanked against it is suspect and is reported separately.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
AUDIT = ROOT / 'results' / 'tables' / 'validation_audit.csv'
PIPELINE = ROOT / 'results' / 'tables' / 'all_groups_results.csv'

GROUP_DIRS = {'Group1': 'Group1/Group_1_DATA', 'Group2': 'Group 2/Group_2_DATA',
              'Group3': 'Group 3/Group_3_DATA', 'Group4': 'Group 4/Group4_DATA'}

#: Group whose blank is known to be contaminated.
SUSPECT_BLANK_GROUPS = ('Group2',)


def load_curves() -> pd.DataFrame:
    """One row per (group, media, strain) with its time and OD arrays."""
    rows = []
    for group, rel in GROUP_DIRS.items():
        for f in sorted((RAW / rel).glob('*_DATA.csv')):
            media = f.name[:-len('_DATA.csv')]
            df = pd.read_csv(f)
            t = df['TIME[H]'].to_numpy(float)
            for col in df.columns:
                if col == 'TIME[H]':
                    continue
                strain = col[len(media) + 1:]
                if strain.endswith('_blanked'):
                    strain = strain[:-len('_blanked')]
                rows.append(dict(group=group, media=media, strain=strain,
                                 curve=f'{media}-{strain}', time=t,
                                 od=df[col].to_numpy(float),
                                 suspect_blank=group in SUSPECT_BLANK_GROUPS))
    return pd.DataFrame(rows)


def load_audit() -> pd.DataFrame:
    """Audited curves with a human-confirmed label (unsure rows dropped)."""
    a = pd.read_csv(AUDIT)
    a = a[a['audit_result'].isin(['correct', 'wrong'])].copy()
    a['human_good'] = np.where(a['audit_result'] == 'correct', a['is_good'],
                               ~a['is_good'].astype(bool)).astype(bool)
    return a.rename(columns={'strain': 'curve', 'is_good': 'pipeline_good'})
