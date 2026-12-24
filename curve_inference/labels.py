"""Targets: parameter transform, failure families, scenario index."""
from __future__ import annotations

import numpy as np

PARAM_NAMES = ('A', 'mu', 'lambda')

#: Smallest truth amplitude for which (A, mu, lambda) are trained on.  Below
#: it the curve has no growth phase worth parametrising and the parameter
#: head is not asked for an answer (P(GOOD) and the family still are).
MIN_TRUE_A = 0.005

#: BAD scenarios grouped by why they are BAD.  Every GOOD scenario is
#: family 'good'.  'plate_context' are the faults whose evidence is in other
#: wells (the blank, the sibling replicates); a model that sees one averaged
#: curve is not expected to catch them, and the benchmark scores the
#: per-curve pipeline 0 % on them for the same reason.
BAD_FAMILIES = {
    'no_growth': (
        'flat_no_growth', 'all_zero', 'minimal_growth', 'pesticide_only',
        'fit_failure', 'clipped_baseline', 'negative_drift',
        'haldane_total_inhibition', 'evaporation_drift'),
    'too_noisy': (
        'high_noise', 'borderline_noise', 'erratic', 'borderline_r2_bad',
        'noise_ladder_3', 'noise_ladder_4'),
    'contamination': ('contamination', 'contamination_offset'),
    'plate_context': (
        'replicate_outlier_high', 'replicate_dropout', 'contaminated_blank'),
}
FAMILIES = ('good',) + tuple(BAD_FAMILIES)


#: Amplitude below which an oracle-labelled BAD curve counts as no growth
#: (synthetic_data/src/truth.py LABEL_MIN_DELTA_OD).
ORACLE_MIN_DELTA_OD = 0.15


def family_of(scenario: str, expected_class: str, true_A: float = float('nan')) -> str:
    """Family of one curve.

    The label is per curve, not per scenario: scenarios with the simulator's
    oracle label rule can yield GOOD curves in a BAD scenario and the
    reverse.  A GOOD curve is always 'good'.  An oracle-labelled BAD curve
    from a GOOD scenario is 'no_growth' when its truth amplitude is under
    0.15 OD and 'too_noisy' otherwise, the two reasons the rule can fail it.
    """
    if expected_class == 'GOOD':
        return 'good'
    for fam, members in BAD_FAMILIES.items():
        if scenario in members:
            return fam
    if np.isfinite(true_A) and true_A >= ORACLE_MIN_DELTA_OD:
        return 'too_noisy'
    return 'no_growth'


def to_theta(A, mu, lam) -> np.ndarray:
    """(A, mu, lambda) -> log space, the space the posterior lives in."""
    return np.log(np.stack([np.asarray(A, float), np.asarray(mu, float),
                            np.asarray(lam, float)], axis=-1))


def from_theta(theta) -> np.ndarray:
    return np.exp(np.asarray(theta))


def theta_defined(A, mu, lam) -> np.ndarray:
    A, mu, lam = (np.asarray(v, float) for v in (A, mu, lam))
    return (np.isfinite(A) & np.isfinite(mu) & np.isfinite(lam)
            & (A >= MIN_TRUE_A) & (mu > 0) & (lam > 0))
