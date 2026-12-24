"""Fixed-length encoding of a curve with an arbitrary time grid.

Simulated runs last 16-150 h at 0.08-1 h resolution, real runs 24-100 h at
0.25-0.5 h.  The network sees OD on one absolute time grid (0-150 h every
0.5 h) plus a mask that marks where the run had ended, so rates stay in OD/h
and lags in hours whatever the run length.
"""
from __future__ import annotations

import numpy as np

GRID_DT_H = 0.5
GRID_MAX_H = 150.0
GRID = np.arange(0.0, GRID_MAX_H + 1e-9, GRID_DT_H)
N_GRID = len(GRID)

#: Channels the network sees.
CHANNELS = ('od', 'od_minus_start', 'mask')
N_CHANNELS = len(CHANNELS)
N_SCALARS = 2   # run duration / GRID_MAX_H, read interval in hours


def resample(time_h, od) -> tuple[np.ndarray, float, float]:
    """OD on :data:`GRID` (0 after the run ends), the run duration, the read interval."""
    t = np.asarray(time_h, dtype=float)
    y = np.asarray(od, dtype=float)
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    order = np.argsort(t)
    t, y = t[order], y[order]
    if len(t) < 2:
        raise ValueError('a curve needs at least two finite points')
    duration = float(min(t[-1], GRID_MAX_H))
    dt = float(np.median(np.diff(t)))
    grid_y = np.zeros(N_GRID, dtype=np.float32)
    inside = GRID <= duration + 1e-9
    grid_y[inside] = np.interp(GRID[inside], t, y)
    return grid_y, duration, dt


def features(grid_od: np.ndarray, duration: np.ndarray, dt: np.ndarray):
    """Network input from resampled curves.

    ``grid_od`` is (N, N_GRID); returns x (N, N_CHANNELS, N_GRID) and
    scalars (N, N_SCALARS), both float32.
    """
    grid_od = np.atleast_2d(np.asarray(grid_od, dtype=np.float32))
    duration = np.atleast_1d(np.asarray(duration, dtype=np.float32))
    dt = np.atleast_1d(np.asarray(dt, dtype=np.float32))
    mask = (GRID[None, :] <= duration[:, None] + 1e-6).astype(np.float32)
    start = np.median(grid_od[:, :4], axis=1, keepdims=True)
    x = np.stack([grid_od, (grid_od - start) * mask, mask], axis=1)
    s = np.stack([duration / GRID_MAX_H, dt], axis=1).astype(np.float32)
    return x.astype(np.float32), s


def encode(time_h, od):
    """One curve -> (x of shape (1, C, L), scalars of shape (1, 2))."""
    g, d, dt = resample(time_h, od)
    return features(g[None, :], np.array([d]), np.array([dt]))
