"""
How much of a growth number is strain, run date and well?

Two steps, kept separate so each can be checked on its own:

1. **Per-well measures** (:func:`well_metrics`). Every well is reduced to a
   handful of numbers without averaging replicates first:

   * ``gain``      observed maximum blanked OD minus the starting OD (OD units)
   * ``max_slope`` steepest straight-line slope over a 2 h window (OD/h)
   * ``lag``       time where the tangent at the steepest point meets the
     starting OD (h); only for wells that grow (``gain >= min_gain``)
   * ``auc``       area under the blanked OD curve above the starting OD, over a
     fixed window (OD*h)
   * ``gompertz_A``, ``gompertz_mu``, ``gompertz_lambda`` from a Zwietering
     Gompertz fit (with an offset) to the well up to its first peak. ``mu`` is
     an OD/h slope, not a specific growth rate. ``A`` is the asymptote of the
     fitted window, so the observed ``gain`` is always carried beside it.

   The first four are model-free, so a curve shape that Gompertz describes
   badly does not leak into them.

2. **A crossed random-effects model** (:class:`CrossedREML`), fitted by
   restricted maximum likelihood to one measure in one medium::

       y = mu + a[strain] + v[date] + u[strain, date] + r[plate row] + e[well]

   ``a`` is the strain's lasting difference, ``v`` a shift shared by every well
   on a run date, ``u`` a strain-specific day-to-day wobble, ``r`` a plate-row
   (position) effect and ``e`` the well-to-well residual. Day-to-day variance
   is ``var(v) + var(u)``. The model has five variances and one mean:
   deliberately small, because larger
   Bayesian fits in this project did not converge. Intervals come from a
   parametric bootstrap (:func:`bootstrap`); their real coverage on this exact
   design is measured by :func:`coverage_study` rather than assumed.

Operator, year, strain set and read interval change together between the 2018,
2022 and 2025 plates, so no operator effect is modelled. Day-to-day variation
here means within one operator's run series.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit, minimize

# =============================================================================
# Per-well measures
# =============================================================================

#: numpy 2 renamed trapz; requirements still allow numpy 1.24
_trapezoid = getattr(np, "trapezoid", None) or np.trapz

#: Wells whose observed gain is below this are treated as not growing: lag and
#: Gompertz are left empty for them (a tangent on a flat line means nothing).
MIN_GAIN = 0.05


def gompertz(t, y0, A, mu, lam):
    """Zwietering (1990) Gompertz with an offset; mu is the maximum slope in OD/h."""
    A = np.maximum(A, 1e-9)
    return y0 + A * np.exp(-np.exp(mu * np.e / A * (lam - t) + 1.0))


def _rolling_slope(t: np.ndarray, y: np.ndarray, width_h: float):
    """Least-squares slope and centre value in each window of ``width_h`` hours."""
    dt = np.median(np.diff(t))
    k = max(3, int(round(width_h / dt)) + 1)
    if len(t) < k:
        return np.array([]), np.array([]), np.array([])
    slopes, centres_t, centres_y = [], [], []
    for i in range(len(t) - k + 1):
        tt, yy = t[i:i + k], y[i:i + k]
        ok = np.isfinite(yy)
        if ok.sum() < 3:
            slopes.append(np.nan); centres_t.append(np.nan); centres_y.append(np.nan)
            continue
        b, a = np.polyfit(tt[ok], yy[ok], 1)
        tc = tt[ok].mean()
        slopes.append(b); centres_t.append(tc); centres_y.append(a + b * tc)
    return np.array(slopes), np.array(centres_t), np.array(centres_y)


def _smooth(y: np.ndarray, k: int = 5) -> np.ndarray:
    """Centred running median; ends use the available points."""
    out = np.empty_like(y)
    h = k // 2
    for i in range(len(y)):
        out[i] = np.nanmedian(y[max(0, i - h): i + h + 1])
    return out


def fit_gompertz_well(t: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """Gompertz fit up to the first peak of the smoothed curve (plus 2 h)."""
    nan = {"gompertz_A": np.nan, "gompertz_mu": np.nan, "gompertz_lambda": np.nan,
           "gompertz_rmse": np.nan, "gompertz_ok": False}
    ok = np.isfinite(y)
    t, y = t[ok], y[ok]
    if len(t) < 8:
        return nan
    ys = _smooth(y)
    peak = int(np.argmax(ys))
    end = min(len(t), int(np.searchsorted(t, t[peak] + 2.0)) + 1)
    tt, yy = t[:end], y[:end]
    if len(tt) < 8:
        return nan
    y0 = float(np.median(yy[:3]))
    A0 = max(float(ys[:end].max() - y0), 1e-3)
    sl, tc, _ = _rolling_slope(tt, yy, 2.0)
    if sl.size and np.isfinite(sl).any():
        j = int(np.nanargmax(sl))
        mu0 = max(float(sl[j]), 1e-4)
        lam0 = float(np.clip(tc[j] - A0 / (np.e * mu0) * 1.0, 0.0, tt[-1]))
    else:
        mu0, lam0 = A0 / max(tt[-1], 1.0), tt[-1] / 3
    try:
        p, _ = curve_fit(gompertz, tt, yy, p0=[y0, A0, mu0, lam0],
                         bounds=([-0.5, 1e-4, 1e-5, -5.0], [1.0, 5.0, 5.0, tt[-1] + 5.0]),
                         maxfev=20000)
    except (RuntimeError, ValueError):
        return nan
    rmse = float(np.sqrt(np.mean((gompertz(tt, *p) - yy) ** 2)))
    return {"gompertz_A": float(p[1]), "gompertz_mu": float(p[2]), "gompertz_lambda": float(p[3]),
            "gompertz_rmse": rmse, "gompertz_ok": True}


def well_metrics(t: np.ndarray, od: np.ndarray, auc_window_h: Optional[float] = None,
                 slope_window_h: float = 2.0, min_gain: float = MIN_GAIN,
                 fit_gompertz: bool = True) -> Dict[str, float]:
    """
    Model-free measures (and optionally Gompertz) for one blanked well.

    ``od`` must be blank-subtracted but not clipped at zero. ``auc_window_h``
    caps the AUC window so plates of different lengths stay comparable.
    """
    t = np.asarray(t, float)
    od = np.asarray(od, float)
    ok = np.isfinite(od) & np.isfinite(t)
    t, od = t[ok], od[ok]
    od0 = float(np.median(od[:3]))
    ys = _smooth(od)
    gain = float(np.nanmax(ys) - od0)
    t_peak = float(t[int(np.nanargmax(ys))])
    sl, tc, yc = _rolling_slope(t, od, slope_window_h)
    if sl.size and np.isfinite(sl).any():
        j = int(np.nanargmax(sl))
        max_slope, t_slope, y_slope = float(sl[j]), float(tc[j]), float(yc[j])
    else:
        max_slope = t_slope = y_slope = np.nan
    lag = np.nan
    if gain >= min_gain and max_slope > 0:
        lag = float(np.clip(t_slope - (y_slope - od0) / max_slope, 0.0, t[-1]))
    w = t <= auc_window_h + 1e-9 if auc_window_h is not None else np.ones_like(t, bool)
    auc = float(_trapezoid(od[w] - od0, t[w])) if w.sum() > 1 else np.nan
    out = {"od0": od0, "gain": gain, "t_peak": t_peak, "max_slope": max_slope,
           "t_max_slope": t_slope, "lag": lag, "auc": auc, "grows": gain >= min_gain}
    if fit_gompertz:
        if gain >= min_gain:
            out.update(fit_gompertz_well(t, od))
        else:
            out.update({"gompertz_A": np.nan, "gompertz_mu": np.nan, "gompertz_lambda": np.nan,
                        "gompertz_rmse": np.nan, "gompertz_ok": False})
    return out


def well_table(bundles, auc_window_h: float = 47.5, exclude: Optional[Dict[str, Sequence[str]]] = None,
               fit_gompertz: bool = True) -> pd.DataFrame:
    """
    One row per sample well over the given :class:`~tecan_growth.catalog.PlateBundle` s.

    ``exclude`` maps plate_id -> wells to leave out entirely (samples or
    blanks), e.g. QC flags. Blank subtraction uses each plate's own blank map,
    without clipping at zero.
    """
    rows = []
    for b in bundles:
        ex = list((exclude or {}).get(b.plate_id, []))
        p = b.preprocess(clip_negative=False, exclude_wells=ex or None)
        key = b.key.table.set_index("well")
        for (well, cid), g in p.replicates.groupby(["well", "curve_id"], sort=False):
            g = g.sort_values("time_h")
            m = well_metrics(g.time_h.to_numpy(), g.od_blanked.to_numpy(), auc_window_h=auc_window_h,
                             fit_gompertz=fit_gompertz)
            code = key.loc[well, "media_code"] if "media_code" in key.columns else None
            rows.append({"plate_id": b.plate_id, "group": b.group, "year": b.year, "date": b.date,
                         "operator": b.operator, "well": well, "media": g.media.iloc[0],
                         "media_code": code if isinstance(code, str) else None,
                         "strain": g.strain.iloc[0], **m})
    df = pd.DataFrame(rows)
    df["condition"] = df.strain + "|" + df.media
    return df


# =============================================================================
# Crossed random-effects model, REML
# =============================================================================

DEFAULT_FACTORS = ("strain", "date", "strain_date", "row")
DAY_COMPONENTS = ("date", "strain_date")


def add_design_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``row``, ``col`` and ``strain_date`` columns used as model factors."""
    out = df.copy()
    out["row"] = out.well.str[0]
    out["col"] = out.well.str[1:].astype(int)
    out["strain_date"] = out.strain.astype(str) + "@" + out.date.astype(str)
    return out


@dataclass
class REMLFit:
    var: Dict[str, float]           # variance per component, residual last as 'well'
    mean: float                     # GLS grand mean
    loglik: float                   # restricted log-likelihood
    n: int
    n_levels: Dict[str, int]
    converged: bool

    @property
    def components(self) -> List[str]:
        return list(self.var)

    @property
    def sd(self) -> Dict[str, float]:
        return {k: float(np.sqrt(max(v, 0.0))) for k, v in self.var.items()}

    @property
    def total(self) -> float:
        return float(sum(self.var.values()))

    def fractions(self) -> Dict[str, float]:
        tot = self.total
        return {k: (v / tot if tot > 0 else np.nan) for k, v in self.var.items()}

    @property
    def day_var(self) -> float:
        return float(sum(self.var.get(k, 0.0) for k in DAY_COMPONENTS))

    @property
    def day_to_well_sd_ratio(self) -> float:
        """sqrt(day-to-day variance / well-to-well residual variance)."""
        return float(np.sqrt(self.day_var / self.var["well"])) if self.var["well"] > 0 else np.inf


class CrossedREML:
    """
    REML for ``y = mu + sum_k Z_k b_k + e`` with independent normal effects per factor.

    ``factors`` are column names of crossed (or nested) random effects; the
    residual is called ``well``. Dense matrices: fine for the few hundred wells
    per medium these plates have. Variances are optimised on a log scale
    relative to var(y) from several starts; a component that sits on the lower
    bound is reported as exactly 0.
    """

    def __init__(self, df: pd.DataFrame, y: str, factors: Sequence[str] = DEFAULT_FACTORS):
        self.factors = [f for f in factors if f in df.columns]
        d = df[[y, *self.factors]].dropna()
        # a factor with one level, or one level per observation, is not estimable
        self.factors = [f for f in self.factors if 1 < d[f].nunique() < len(d)]
        self.df = d
        self.y = d[y].to_numpy(float)
        self.n = len(self.y)
        self.Z = {}
        for f in self.factors:
            codes = pd.factorize(d[f])[0]
            Z = np.zeros((self.n, codes.max() + 1))
            Z[np.arange(self.n), codes] = 1.0
            self.Z[f] = Z
        self.ZZ = {k: Z @ Z.T for k, Z in self.Z.items()}
        self.components = [*self.factors, "well"]
        self.X = np.ones((self.n, 1))

    def _V(self, var: Dict[str, float]) -> np.ndarray:
        V = var["well"] * np.eye(self.n)
        for k in self.factors:
            V = V + var[k] * self.ZZ[k]
        return V

    def _neg2ll(self, theta: np.ndarray, y: np.ndarray, scale: float):
        """-2 x restricted log-likelihood and its gradient in theta = log(var/scale)."""
        var = dict(zip(self.components, scale * np.exp(theta)))
        V = self._V(var)
        try:
            L = np.linalg.cholesky(V)
        except np.linalg.LinAlgError:
            return 1e300, np.zeros_like(theta)
        Vi = np.linalg.inv(V)
        Vi1 = Vi.sum(axis=1)                     # X is a column of ones
        s1 = Vi1.sum()
        P = Vi - np.outer(Vi1, Vi1) / s1
        Py = P @ y
        val = float(2 * np.log(np.diag(L)).sum() + np.log(s1) + y @ Py)
        grad = np.empty_like(theta)
        for j, c in enumerate(self.components):
            if c == "well":
                tr, quad = np.trace(P), Py @ Py
            else:
                tr, quad = float((P * self.ZZ[c]).sum()), float((self.Z[c].T @ Py) @ (self.Z[c].T @ Py))
            grad[j] = var[c] * (tr - quad)
        return val, grad

    def fit(self, y: Optional[np.ndarray] = None, start: Optional[Dict[str, float]] = None) -> REMLFit:
        """REML fit; ``start`` (variances) adds a warm start, used by the bootstrap."""
        y = self.y if y is None else y
        scale = float(np.var(y)) or 1.0
        k = len(self.components)
        lo, hi = np.log(1e-8), np.log(10.0)
        starts = [np.full(k, np.log(1.0 / k))]
        if start is not None:
            starts.append(np.clip(np.log(np.maximum([start[c] for c in self.components], 1e-6 * scale) / scale), lo, hi))
        else:
            for j in range(k):      # one start leaning on each component
                s = np.full(k, np.log(0.1 / k)); s[j] = np.log(0.7); starts.append(s)
        best = None
        for s in starts:
            r = minimize(self._neg2ll, s, args=(y, scale), jac=True, method="L-BFGS-B", bounds=[(lo, hi)] * k)
            if best is None or r.fun < best.fun:
                best = r
        v = scale * np.exp(best.x)
        v[best.x <= lo + 1e-2] = 0.0
        var = dict(zip(self.components, map(float, v)))
        V = self._V({c: max(val, 1e-12 * scale) for c, val in var.items()})
        Vi1 = np.linalg.solve(V, np.ones(self.n))
        mean = float(Vi1 @ y / Vi1.sum())
        return REMLFit(var=var, mean=mean, loglik=-0.5 * float(best.fun), n=self.n,
                       n_levels={c: Z.shape[1] for c, Z in self.Z.items()}, converged=bool(best.success))

    def simulate(self, var: Dict[str, float], mean: float, rng: np.random.Generator) -> np.ndarray:
        y = mean + rng.normal(0, np.sqrt(var["well"]), self.n)
        for c in self.factors:
            Z = self.Z[c]
            y = y + Z @ rng.normal(0, np.sqrt(var[c]), Z.shape[1])
        return y


def _summaries(fit: REMLFit) -> Dict[str, float]:
    fr = fit.fractions()
    out = {f"sd_{k}": s for k, s in fit.sd.items()}
    out.update({f"frac_{k}": f for k, f in fr.items()})
    out["sd_day"] = float(np.sqrt(fit.day_var))
    out["frac_day"] = float(sum(fr.get(k, 0.0) for k in DAY_COMPONENTS))
    out["day_to_well_sd_ratio"] = fit.day_to_well_sd_ratio
    return out


def bootstrap(model: CrossedREML, fit: REMLFit, n_boot: int = 300, seed: int = 0,
              level: float = 0.95) -> pd.DataFrame:
    """Parametric-bootstrap percentile intervals for SDs, fractions and the day/well ratio."""
    rng = np.random.default_rng(seed)
    draws = [_summaries(model.fit(model.simulate(fit.var, fit.mean, rng), start=fit.var)) for _ in range(n_boot)]
    d = pd.DataFrame(draws)
    a = (1 - level) / 2
    est = pd.Series(_summaries(fit))
    return pd.DataFrame({"estimate": est, "lo": d.quantile(a), "hi": d.quantile(1 - a)}).loc[est.index]


def coverage_rows(model: CrossedREML, true_var: Dict[str, float], n_sim: int, n_boot: int,
                  seed: int, level: float = 0.95) -> pd.DataFrame:
    """Raw per-simulation rows of :func:`coverage_study` (split it across processes with this)."""
    rng = np.random.default_rng(seed)
    truth = _summaries(REMLFit(var=dict(true_var), mean=0.0, loglik=0.0, n=model.n, n_levels={}, converged=True))
    rows = []
    for i in range(n_sim):
        f = model.fit(model.simulate(true_var, 0.0, rng))
        ci = bootstrap(model, f, n_boot=n_boot, seed=int(rng.integers(1 << 31)), level=level)
        for q, r in ci.iterrows():
            rows.append({"sim": f"{seed}-{i}", "quantity": q, "truth": truth[q], "estimate": r.estimate,
                         "covered": bool(r.lo - 1e-9 <= truth[q] <= r.hi + 1e-9), "width": r.hi - r.lo})
    return pd.DataFrame(rows)


def summarize_coverage(rows: pd.DataFrame) -> pd.DataFrame:
    return rows.groupby("quantity").agg(truth=("truth", "first"), mean_estimate=("estimate", "mean"),
                                        median_estimate=("estimate", "median"), coverage=("covered", "mean"),
                                        mean_width=("width", "mean"), n_sim=("sim", "nunique"))


def coverage_study(model: CrossedREML, true_var: Dict[str, float], n_sim: int = 100, n_boot: int = 100,
                   seed: int = 1, level: float = 0.95) -> pd.DataFrame:
    """
    Simulate this exact design with known variances, fit, bootstrap, and count
    how often each interval holds the truth. Returns bias and coverage per quantity.
    """
    return summarize_coverage(coverage_rows(model, true_var, n_sim, n_boot, seed, level))


# =============================================================================
# Per-condition intervals that include day-to-day variation
# =============================================================================

def condition_intervals(df: pd.DataFrame, y: str, fit: REMLFit, strain: str = "strain",
                        date: str = "date", level: float = 0.95) -> pd.DataFrame:
    """
    For each strain: mean over its wells, the naive SE a one-plate triplicate
    gives (well SD / sqrt(n)), and the SE that also carries day-to-day variance
    (``var(v)+var(u)`` per date, averaged over the dates it was run on). Also a
    prediction interval for one new run's triplicate mean.
    """
    from scipy.stats import norm
    z = norm.ppf(0.5 + level / 2)
    # within-plate variance of one well: residual plus position (row) effect
    vd, vw = fit.day_var, fit.var["well"] + fit.var.get("row", 0.0)
    rows = []
    for s, g in df.dropna(subset=[y]).groupby(strain):
        n_dates = g[date].nunique()
        per_date = g.groupby(date)[y].size()
        # var of the mean of date-means, each date-mean = day effect + mean of its wells
        var_honest = float(np.mean(vd + vw / per_date) / n_dates)
        sd_wells = float(g[y].std(ddof=1)) if len(g) > 1 else np.nan
        se_naive = sd_wells / np.sqrt(len(g)) if len(g) > 1 else np.nan
        mean = float(g.groupby(date)[y].mean().mean())
        se = float(np.sqrt(var_honest))
        pred_sd = float(np.sqrt(vd + vw / 3))
        rows.append({strain: s, "n_wells": len(g), "n_dates": n_dates, "mean": mean,
                     "se_naive": se_naive, "se_with_day": se, "lo": mean - z * se, "hi": mean + z * se,
                     "next_run_lo": mean - z * np.sqrt(se ** 2 + pred_sd ** 2),
                     "next_run_hi": mean + z * np.sqrt(se ** 2 + pred_sd ** 2)})
    return pd.DataFrame(rows)
