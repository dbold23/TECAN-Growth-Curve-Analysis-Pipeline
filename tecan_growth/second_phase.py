"""
Total yield for curves that keep growing after the fitted growth window.

The Gompertz fit describes the first, fast growth phase: its asymptote A sits
at the OD the culture had reached when the growth window closed. Many cultures
then climb slowly for tens of hours more, so A falls short of the OD they
actually reached. This module leaves that fit untouched and fits a second
Gompertz to what it leaves over, up to the highest OD reached:

    total_yield = A + second_phase_a

Nothing here feeds back into the fit, the gates or the verdict, so A, mu and
lambda are exactly what they were. The output is extra columns only.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
from scipy.optimize import curve_fit

SMOOTHING_WINDOW = 5        # points, same rolling mean the truncation step uses
BUFFER_POINTS = 3           # points kept after the highest OD, as in truncation
MIN_GAP_OD = 0.02           # below this the curve is treated as one phase
MIN_HOURS_AFTER_CUT = 1.0   # a second phase needs data after the growth window
MIN_PHASE_REACHED = 0.90    # share of second_phase_a the data must reach
MAX_A_OVER_REACHED = 1.10   # A above this multiple of the OD reached is extrapolated

ONE_PHASE = "one phase"
TWO_PHASES = "two phases"
STILL_RISING = "second phase still rising"
PLATEAU_NOT_REACHED = "plateau not reached"

COLUMNS = ["od_reached", "time_of_od_reached", "second_phase_a", "second_phase_mu",
           "second_phase_lambda", "total_yield", "total_yield_r_squared", "yield_status"]


def _gompertz(t, a, mu, lam):
    with np.errstate(over="ignore"):
        return a * np.exp(-np.exp(mu * np.e / a * (lam - t) + 1.0))


def _r_squared(y, fitted) -> Optional[float]:
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return None if ss_tot <= 0 else 1.0 - float(((y - fitted) ** 2).sum()) / ss_tot


def second_phase(time, od, a: float, mu: float, lam: float, cut_time: float) -> Dict[str, Any]:
    """Estimate the yield a culture reached beyond its fitted growth window.

    Parameters
    ----------
    time, od : the whole blank-subtracted curve, not only the growth window.
    a, mu, lam : the Gompertz fit of the growth window. Never modified.
    cut_time : hour at which the growth window closed.

    Returns a dict with the keys in ``COLUMNS``. ``total_yield`` is
    ``a + second_phase_a`` when a second phase is found and its plateau lies
    inside the data, and the OD reached when the model would have to
    extrapolate (``yield_status`` says which).
    """
    out: Dict[str, Any] = dict.fromkeys(COLUMNS)
    t = np.asarray(time, dtype=float)
    y = np.asarray(od, dtype=float)
    keep = np.isfinite(t) & np.isfinite(y)
    t, y = t[keep], y[keep]
    if len(t) < SMOOTHING_WINDOW or not all(np.isfinite([a, mu, lam, cut_time])) or a <= 0 or mu <= 0:
        return out

    kernel = np.ones(SMOOTHING_WINDOW) / SMOOTHING_WINDOW
    padded = np.pad(y, SMOOTHING_WINDOW // 2, mode="edge")
    smooth = np.convolve(padded, kernel, mode="valid")
    peak = int(smooth.argmax())
    reached = float(smooth[peak])
    end = min(peak + BUFFER_POINTS, len(t) - 1)
    t, y = t[: end + 1], y[: end + 1]
    first = _gompertz(t, a, mu, lam)
    out.update(od_reached=reached, time_of_od_reached=float(t[min(peak, end)]),
               second_phase_a=0.0, total_yield=float(a),
               total_yield_r_squared=_r_squared(y, first), yield_status=ONE_PHASE)

    if a > MAX_A_OVER_REACHED * reached:
        # the culture was still growing at the cut, so A is beyond anything measured
        out.update(total_yield=reached, total_yield_r_squared=None, yield_status=PLATEAU_NOT_REACHED)
        return out

    gap = reached - a
    hours_after = float(t[-1] - cut_time)
    if gap <= MIN_GAP_OD or hours_after < MIN_HOURS_AFTER_CUT:
        return out

    try:
        p, _ = curve_fit(_gompertz, t, y - first,
                         p0=[gap, gap / hours_after, min(max(cut_time, 0.0), t[-1])],
                         bounds=([0.0, 0.0, 0.0], [5.0, 5.0, float(t[-1])]), maxfev=40000)
    except (RuntimeError, ValueError):
        out.update(total_yield=reached, total_yield_r_squared=None, yield_status=STILL_RISING)
        return out

    a2, mu2, lam2 = (float(v) for v in p)
    out.update(second_phase_a=a2, second_phase_mu=mu2, second_phase_lambda=lam2)
    if a2 <= 0 or _gompertz(t[-1], a2, mu2, lam2) < MIN_PHASE_REACHED * a2:
        # the second phase had not levelled off when the data ended: do not extrapolate
        out.update(total_yield=reached, total_yield_r_squared=None, yield_status=STILL_RISING)
        return out

    out.update(total_yield=float(a + a2),
               total_yield_r_squared=_r_squared(y, first + _gompertz(t, a2, mu2, lam2)),
               yield_status=TWO_PHASES)
    return out
