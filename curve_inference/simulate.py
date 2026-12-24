"""Draw a training / validation / test set from the synthetic simulator.

The prior is the simulator itself: every scenario is drawn equally often
(plus the artefact-free twins the simulator adds for artefact scenarios), so
"calibrated" below always means calibrated against this mixture.  Seeds are
content-addressed by the generator, ``(base_seed + block, scenario, i)``, so
the three splits and the seed-42 benchmark never share a curve.

    python -m curve_inference.simulate --split train --per-scenario 2500
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'synthetic_data'))

from curve_inference.encoding import resample  # noqa: E402
from curve_inference.labels import FAMILIES, family_of  # noqa: E402

SPLIT_SEEDS = {'train': 100_000, 'val': 200_000, 'test': 300_000}
BLOCK = 100   # curves per (scenario, seed) work unit


def _scenarios():
    from src import curve_scenarios
    return list(curve_scenarios.ALL_SCENARIOS)


def _work(args):
    scenario, seed, n = args
    warnings.filterwarnings('ignore')
    from src.data_generator import SyntheticGrowthCurveGenerator
    gen = SyntheticGrowthCurveGenerator(seed=seed)
    curves = gen.generate_from_scenario(scenario, n_curves=n, seed=seed)
    return [_row(c) for c in curves]


def _row(c):
    g, d, dt = resample(c.time, c.od600)
    t = c.truth
    return dict(od=g, duration=d, dt=dt, A=t['true_A'], mu=t['true_mu'],
                lam=t['true_lambda'], good=t['expected_class'] == 'GOOD',
                scenario=t['scenario'],
                family=family_of(t['scenario'], t['expected_class'], t['true_A']),
                scoring_mode=t.get('scoring_mode', 'standard'),
                twin=bool(c.metadata.get('is_twin')))


def rows_to_arrays(rows, scenarios):
    sidx = {s: i for i, s in enumerate(scenarios)}
    fidx = {f: i for i, f in enumerate(FAMILIES)}
    return dict(
        od=np.stack([r['od'] for r in rows]).astype(np.float32),
        duration=np.array([r['duration'] for r in rows], np.float32),
        dt=np.array([r['dt'] for r in rows], np.float32),
        A=np.array([r['A'] for r in rows], float),
        mu=np.array([r['mu'] for r in rows], float),
        lam=np.array([r['lam'] for r in rows], float),
        good=np.array([r['good'] for r in rows], bool),
        scenario=np.array([sidx[r['scenario']] for r in rows], np.int16),
        family=np.array([fidx[r['family']] for r in rows], np.int8),
        scoring_mode=np.array([r['scoring_mode'] for r in rows]),
        twin=np.array([r['twin'] for r in rows], bool),
        scenario_names=np.array(scenarios),
        family_names=np.array(FAMILIES),
    )


def simulate(split: str, per_scenario: int, workers: int = 4):
    scenarios = _scenarios()
    base = SPLIT_SEEDS[split]
    jobs = []
    for s in scenarios:
        left, block = per_scenario, 0
        while left > 0:
            n = min(BLOCK, left)
            jobs.append((s, base + block, n))
            left -= n
            block += 1
    rows = []
    with Pool(workers) as pool:
        for part in pool.imap_unordered(_work, jobs, chunksize=4):
            rows.extend(part)
    # deterministic order whatever the pool did
    rows.sort(key=lambda r: (r['scenario'], r['A'] if np.isfinite(r['A']) else -1,
                             r['duration'], float(r['od'].sum())))
    return rows_to_arrays(rows, scenarios)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--split', choices=sorted(SPLIT_SEEDS), required=True)
    p.add_argument('--per-scenario', type=int, required=True)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--out', type=Path, default=ROOT / 'curve_inference' / 'data')
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    arr = simulate(a.split, a.per_scenario, a.workers)
    path = a.out / f'{a.split}.npz'
    np.savez_compressed(path, **arr)
    print(f'{path}: {len(arr["od"])} curves in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
