"""Calibration and stress tests for a trained CurveNet.

    python -m curve_inference.evaluate                 # everything
    python -m curve_inference.evaluate --heldout models/curve_inference/curvenet_heldout.pt

Writes ``results/curve_inference/report.json`` and figures beside it.

Checks
------
1. Simulation-based calibration (Talts et al. 2018): the rank of each true
   parameter among posterior samples must be uniform over held-out
   simulations.  Reported as a chi-square test per parameter and a histogram.
2. Expected coverage (Hermans et al. 2022, "A trust crisis in simulation-
   based inference?"): for each credibility level, the fraction of true
   values inside the central marginal interval and inside the joint
   highest-density region.  A calibrated posterior lies on the diagonal; below
   it is overconfident.
3. The same coverage per scenario, because a posterior can be calibrated on
   average over the prior and badly wrong for one kind of curve.
4. Classification: accuracy, balanced accuracy, Brier score and expected
   calibration error of P(GOOD); family confusion matrix.
5. Head-to-head with the pipeline on the published seed-42 benchmark
   (``synthetic_data/benchmark/v2``): same 1139 curves, same headline subset
   of 960, and the pipeline's own fit +/- 1.96 SE intervals.
6. Real 2025 wells against the February 2026 human audit, with Group 2 kept
   apart because its blank is contaminated.
7. (``--heldout``) a model trained without some scenarios, scored on them.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

from curve_inference.encoding import features, resample
from curve_inference.labels import PARAM_NAMES, from_theta
from curve_inference.predict import CurveInference
from curve_inference.train import DATA, DEFAULT_OUT, load_split

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results' / 'curve_inference'
LEVELS = np.round(np.linspace(0.05, 0.95, 19), 2)
N_SAMPLES = 1000
SBC_SAMPLES = 199     # ranks 0..199 -> 20 bins of 10
BLUE, ORANGE, GREY, INK = '#257de0', '#f47230', '#9c9c9c', '#191919'


# --------------------------------------------------------------------- core
@torch.no_grad()
def posterior_stats(ci: CurveInference, x, s, theta_true, bs=1024, seed=0):
    """Per curve: SBC ranks, marginal and joint-HPD coverage, point estimates."""
    torch.manual_seed(seed)
    m = ci.model
    n = len(x)
    ranks = np.zeros((n, 3), int)
    marg_cov = np.zeros((n, 3, len(LEVELS)), bool)
    hpd_level = np.zeros(n)            # smallest HPD level containing truth
    median = np.zeros((n, 3))
    width90 = np.zeros((n, 3))
    std = ci.std.numpy()
    mean = ci.mean.numpy()
    for i in range(0, n, bs):
        sl = slice(i, i + bs)
        o = m(torch.as_tensor(x[sl]), torch.as_tensor(s[sl]))
        q = m.posterior(o['mdn'])
        z = q.sample((N_SAMPLES,))                       # (S, B, 3) standardized
        zt = torch.as_tensor((theta_true[sl] - mean) / std, dtype=z.dtype)
        zs = z[:SBC_SAMPLES]
        ranks[sl] = (zs < zt[None]).sum(0).numpy()
        lo = torch.quantile(z, torch.as_tensor((1 - LEVELS) / 2, dtype=z.dtype), dim=0)
        hi = torch.quantile(z, torch.as_tensor((1 + LEVELS) / 2, dtype=z.dtype), dim=0)
        inside = (zt[None] >= lo) & (zt[None] <= hi)     # (L, B, 3)
        marg_cov[sl] = inside.permute(1, 2, 0).numpy()
        lp_s = q.log_prob(z)                             # (S, B)
        lp_t = q.log_prob(zt)                            # (B,)
        hpd_level[sl] = (lp_s > lp_t[None]).float().mean(0).numpy()
        th = z.numpy() * std + mean
        median[sl] = np.exp(np.median(th, 0))
        q05, q95 = np.quantile(th, [0.05, 0.95], axis=0)
        width90[sl] = np.exp(q95) - np.exp(q05)
    joint_cov = hpd_level[:, None] <= LEVELS[None, :]
    return dict(ranks=ranks, marg_cov=marg_cov, joint_cov=joint_cov,
                median=median, width90=width90)


def sbc_summary(ranks):
    out = {}
    for j, name in enumerate(PARAM_NAMES):
        counts = np.bincount(ranks[:, j] // 10, minlength=20)[:20]
        chi2, p = stats.chisquare(counts)
        out[name] = dict(chi2=float(chi2), p_value=float(p),
                         max_bin_ratio=float(counts.max() / counts.mean()),
                         min_bin_ratio=float(counts.min() / counts.mean()),
                         counts=counts.tolist())
    return out


def coverage_summary(st, mask=None):
    mc = st['marg_cov'] if mask is None else st['marg_cov'][mask]
    jc = st['joint_cov'] if mask is None else st['joint_cov'][mask]
    res = {'n': int(len(mc)), 'levels': LEVELS.tolist(),
           'joint': jc.mean(0).round(4).tolist()}
    for j, name in enumerate(PARAM_NAMES):
        res[name] = mc[:, j, :].mean(0).round(4).tolist()
    return res


def at(level, cov):
    return float(np.interp(level, LEVELS, cov))


def classification_summary(p_good, good, fam_pred=None, fam_true=None,
                           family_names=None):
    pred = p_good >= 0.5
    tp = int((pred & good).sum()); tn = int((~pred & ~good).sum())
    fp = int((pred & ~good).sum()); fn = int((~pred & good).sum())
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1)
    bins = np.linspace(0, 1, 11)
    idx = np.clip(np.digitize(p_good, bins) - 1, 0, 9)
    ece, rel = 0.0, []
    for b in range(10):
        sel = idx == b
        if sel.any():
            conf, acc = p_good[sel].mean(), good[sel].mean()
            ece += sel.mean() * abs(conf - acc)
            rel.append([float(conf), float(acc), int(sel.sum())])
    out = dict(n=int(len(good)), accuracy=float((pred == good).mean()),
               balanced_accuracy=float((sens + spec) / 2), sensitivity=sens,
               specificity=spec, TP=tp, TN=tn, FP=fp, FN=fn,
               brier=float(np.mean((p_good - good) ** 2)), ece=float(ece),
               reliability=rel)
    if fam_pred is not None:
        k = len(family_names)
        cm = np.zeros((k, k), int)
        np.add.at(cm, (fam_true, fam_pred), 1)
        out['family_accuracy'] = float((fam_pred == fam_true).mean())
        out['family_confusion'] = {'rows_true_cols_pred': list(family_names),
                                   'matrix': cm.tolist()}
    return out


@torch.no_grad()
def classify(ci, x, s, bs=4096):
    pg, pf, ps, ood = [], [], [], []
    for i in range(0, len(x), bs):
        r = ci.raw(x[i:i + bs], s[i:i + bs], n_samples=1)
        pg.append(r['p_good']); pf.append(r['p_family']); ps.append(r['p_scenario'])
        ood.append(r['ood_flag'])
    return (np.concatenate(pg), np.concatenate(pf), np.concatenate(ps),
            np.concatenate(ood))


# ------------------------------------------------------------- test split
def eval_test(ci, split):
    raw = split['raw']
    ok = split['theta_ok']
    st = posterior_stats(ci, split['x'][ok], split['s'][ok], split['theta'][ok])
    names = raw['scenario_names']
    sc = raw['scenario'][ok]
    per_scen = {}
    truth = from_theta(split['theta'][ok])
    for k, name in enumerate(names):
        sel = sc == k
        if sel.sum() < 20:
            continue
        cov = coverage_summary(st, sel)
        relerr = np.abs(st['median'][sel] / truth[sel] - 1)
        per_scen[str(name)] = dict(
            n=int(sel.sum()),
            cov90={p: round(at(0.9, cov[p]), 3) for p in PARAM_NAMES},
            cov90_joint=round(at(0.9, cov['joint']), 3),
            median_relerr={p: float(np.median(relerr[:, j]).round(4))
                           for j, p in enumerate(PARAM_NAMES)},
            median_width90_rel={p: float(np.median(st['width90'][sel][:, j] / truth[sel][:, j]).round(4))
                                for j, p in enumerate(PARAM_NAMES)})
    pg, pf, _, ood = classify(ci, split['x'], split['s'])
    good = raw['good']
    cls = classification_summary(pg, good, pf.argmax(1), raw['family'],
                                 list(raw['family_names']))
    relerr = np.abs(st['median'] / truth - 1)
    return dict(
        n_curves=int(len(good)), n_with_parameters=int(ok.sum()),
        sbc=sbc_summary(st['ranks']), coverage=coverage_summary(st),
        median_relerr={p: float(np.median(relerr[:, j])) for j, p in enumerate(PARAM_NAMES)},
        per_scenario=per_scen, classification=cls,
        ood_flag_rate=float(ood.mean())), st


# --------------------------------------------------------------- benchmark
def benchmark_curves():
    """Regenerate the seed-42 benchmark and align it to the pipeline's per_curve.csv."""
    sys.path.insert(0, str(ROOT / 'synthetic_data'))
    warnings.filterwarnings('ignore')
    from src.curve_scenarios import get_comprehensive_test_config
    from src.data_generator import SyntheticGrowthCurveGenerator
    gen = SyntheticGrowthCurveGenerator(seed=42)
    df = gen.generate_comprehensive_test_set(config=get_comprehensive_test_config(),
                                             seed=42, verbose=False)
    pc = pd.read_csv(ROOT / 'synthetic_data' / 'benchmark' / 'v2' / 'per_curve.csv')
    if len(df) != len(pc):
        raise RuntimeError(f'benchmark has {len(pc)} rows, regeneration {len(df)}')
    a = df['true_A'].to_numpy(float)
    b = pc['true_A'].to_numpy(float)
    both = np.isfinite(a) & np.isfinite(b)
    if not np.allclose(a[both], b[both], rtol=1e-6, atol=1e-9) or \
            not (df['scenario'].to_numpy() == pc['scenario'].to_numpy()).all():
        raise RuntimeError('regenerated benchmark does not match per_curve.csv')
    return df, pc


def eval_benchmark(ci):
    df, pc = benchmark_curves()
    enc = [resample(t, y) for t, y in zip(df['time'], df['od600'])]
    x, s = features(np.stack([e[0] for e in enc]), np.array([e[1] for e in enc]),
                    np.array([e[2] for e in enc]))
    pg, pf, _, ood = classify(ci, x, s)
    good = (df['expected_class'] == 'GOOD').to_numpy()
    headline = ~pc['scoring_mode'].isin(['a_not_identifiable', 'preprocessing_blind']).to_numpy()
    pipe_pred = pc['pred_is_good'].astype(bool).to_numpy()
    res = {'n': int(len(df)), 'n_headline': int(headline.sum())}
    res['ours_headline'] = classification_summary(pg[headline], good[headline])
    res['ours_all'] = classification_summary(pg, good)
    res['pipeline_headline_accuracy'] = float((pipe_pred[headline] == good[headline]).mean())
    res['pipeline_all_accuracy'] = float((pipe_pred == good).mean())
    # per scenario agreement, both methods
    per = {}
    for name in pd.unique(df['scenario']):
        sel = (df['scenario'] == name).to_numpy()
        per[str(name)] = dict(n=int(sel.sum()),
                              ours=float(((pg[sel] >= .5) == good[sel]).mean()),
                              pipeline=float((pipe_pred[sel] == good[sel]).mean()))
    res['per_scenario_accuracy'] = per
    # parameters: our 95 % interval vs the pipeline's fit +/- 1.96 SE
    from curve_inference.labels import theta_defined, to_theta
    A, mu, lam = (df[c].to_numpy(float) for c in ('true_A', 'true_mu', 'true_lambda'))
    ok = theta_defined(A, mu, lam)
    th = to_theta(np.where(ok, A, 1), np.where(ok, mu, 1), np.where(ok, lam, 1))
    st = posterior_stats(ci, x[ok], s[ok], th[ok])
    idx95 = int(np.argmin(np.abs(LEVELS - 0.95)))
    params = {}
    for j, (p, col) in enumerate(zip(PARAM_NAMES, ('A', 'mu', 'lambda'))):
        fit = pc[f'fit_{col}'].to_numpy(float)[ok]
        se = pc[f'se_{col}'].to_numpy(float)[ok]
        tru = pc[f'true_{col}'].to_numpy(float)[ok]
        fitted = np.isfinite(fit) & np.isfinite(se) & (se > 0)
        pipe_cov = np.abs(fit - tru) <= 1.96 * se
        ours_cov = st['marg_cov'][:, j, idx95]
        ours_err = np.abs(st['median'][:, j] / tru - 1)
        pipe_err = np.abs(fit / tru - 1)
        params[p] = dict(
            n_pipeline_fitted=int(fitted.sum()),
            pipeline_cov95=float(pipe_cov[fitted].mean()),
            ours_cov95_same_curves=float(ours_cov[fitted].mean()),
            ours_cov95_all=float(ours_cov.mean()),
            pipeline_median_relerr=float(np.median(pipe_err[fitted])),
            ours_median_relerr_same_curves=float(np.median(ours_err[fitted])))
    res['parameters_95'] = params
    res['ood_flag_rate'] = float(ood.mean())
    return res


# --------------------------------------------------------------- real data
def eval_real(ci):
    from curve_inference.real_data import PIPELINE, load_audit, load_curves
    curves = load_curves()
    preds = ci.predict_many(list(zip(curves['time'], curves['od'])))
    P = pd.DataFrame(preds)
    tab = pd.concat([curves.drop(columns=['time', 'od']).reset_index(drop=True), P], axis=1)
    audit = load_audit()[['curve', 'group', 'pipeline_good', 'human_good', 'audit_result']]
    audit = audit.rename(columns={'pipeline_good': 'feb2026_pipeline_good'})
    tab = tab.merge(audit, on=['curve', 'group'], how='left')
    pipe = pd.read_csv(PIPELINE).rename(columns={'strain': 'curve'})
    tab = tab.merge(pipe[['curve', 'group', 'is_good', 'gompertz_a', 'gompertz_mu',
                          'gompertz_lambda']], on=['curve', 'group'], how='left')
    tab['ours_good'] = tab['p_good'] >= 0.5
    tab['max_od'] = [float(np.nanmax(y)) for y in curves['od']]
    lab = tab['human_good'].notna()
    res = {'n_curves': int(len(tab)), 'n_human_labelled': int(lab.sum()),
           'ood_flag_rate': float(tab['out_of_distribution'].mean())}
    for name, sel in (('all_labelled', lab),
                      ('labelled_clean_blank', lab & ~tab['suspect_blank']),
                      ('labelled_group2_suspect_blank', lab & tab['suspect_blank'])):
        h = tab.loc[sel, 'human_good'].astype(bool).to_numpy()
        o = tab.loc[sel, 'ours_good'].to_numpy()
        cur = tab.loc[sel, 'is_good'].astype(bool).to_numpy()
        feb = tab.loc[sel, 'feb2026_pipeline_good'].astype(bool).to_numpy()
        res[name] = dict(n=int(sel.sum()), human_good=int(h.sum()),
                         ours_agree=float((o == h).mean()) if sel.any() else None,
                         ours_n_disagree=int((o != h).sum()),
                         ours_disagree_human_good_ours_bad=int((h & ~o).sum()),
                         current_pipeline_agree=float((cur == h).mean()) if sel.any() else None,
                         current_pipeline_n_disagree=int((cur != h).sum()),
                         feb2026_pipeline_agree=float((feb == h).mean()) if sel.any() else None)
    gp = tab['is_good'].astype(bool)
    both = gp & tab['ours_good']
    res['mu_ratio_ours_over_pipeline_median'] = float(
        np.median(tab.loc[both, 'mu_q500'] / tab.loc[both, 'gompertz_mu']))
    res['A_ratio_ours_over_pipeline_median'] = float(
        np.median(tab.loc[both, 'A_q500'] / tab.loc[both, 'gompertz_a']))
    keep = ['group', 'curve', 'suspect_blank', 'max_od', 'audit_result', 'human_good',
            'feb2026_pipeline_good', 'is_good', 'p_good', 'family', 'closest_scenario', 'ood_score',
            'out_of_distribution', 'A_q050', 'A_q500', 'A_q950', 'mu_q050',
            'mu_q500', 'mu_q950', 'lambda_q050', 'lambda_q500', 'lambda_q950',
            'gompertz_a', 'gompertz_mu', 'gompertz_lambda']
    tab = tab[keep].rename(columns={'is_good': 'pipeline_good'})
    return res, tab


# ------------------------------------------------------------------ heldout
def eval_heldout(path):
    ci = CurveInference.load(path)
    held = ci.ckpt['exclude_scenarios']
    split = load_split(DATA / 'test.npz')
    names = list(split['raw']['scenario_names'])
    in_held = np.isin(split['raw']['scenario'], [names.index(h) for h in held])
    ok = split['theta_ok']
    st = posterior_stats(ci, split['x'][ok], split['s'][ok], split['theta'][ok])
    pg, pf, _, ood = classify(ci, split['x'], split['s'])
    good = split['raw']['good']
    res = {'held_out_scenarios': held}
    for name, sel in (('seen', ~in_held), ('held_out', in_held)):
        cov = coverage_summary(st, sel[ok])
        res[name] = dict(
            cov90={p: round(at(0.9, cov[p]), 3) for p in PARAM_NAMES},
            cov90_joint=round(at(0.9, cov['joint']), 3),
            classification=classification_summary(pg[sel], good[sel]),
            ood_flag_rate=float(ood[sel].mean()))
    per = {}
    for h in held:
        sel = split['raw']['scenario'] == names.index(h)
        cov = coverage_summary(st, sel[ok]) if sel[ok].sum() else None
        per[h] = dict(n=int(sel.sum()),
                      accuracy=float(((pg[sel] >= .5) == good[sel]).mean()),
                      mean_confidence=float(np.mean(np.maximum(pg[sel], 1 - pg[sel]))),
                      ood_flag_rate=float(ood[sel].mean()),
                      cov90_joint=round(at(0.9, cov['joint']), 3) if cov else None)
    res['per_held_out_scenario'] = per
    return res


# ------------------------------------------------------------------ figures
def figures(test_res, st, bench, heldout, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.edgecolor': GREY,
                         'axes.labelcolor': INK, 'xtick.color': INK,
                         'ytick.color': INK})
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
    for j, name in enumerate(PARAM_NAMES):
        ax = axes[j]
        counts = np.array(test_res['sbc'][name]['counts'])
        n = counts.sum()
        lo, hi = stats.binom.ppf([0.005, 0.995], n, 1 / 20)
        ax.axhspan(lo, hi, color=GREY, alpha=0.25, lw=0)
        ax.bar(np.arange(20), counts, width=0.85, color=BLUE)
        ax.set_title(f'Rank of true {name}', loc='left')
        ax.set_xlabel('rank bin (of 20)')
        ax.set_yticks([])
    ax = axes[3]
    cov = test_res['coverage']
    ax.plot([0, 1], [0, 1], color=GREY, lw=1, ls='--')
    ax.plot(LEVELS, cov['joint'], color=INK, lw=2, label='joint')
    ax.plot(LEVELS, cov['A'], color=BLUE, lw=2, label='A')
    ax.plot(LEVELS, cov['mu'], color=ORANGE, lw=2, label='mu')
    ax.plot(LEVELS, cov['lambda'], color='#00b894', lw=2, label='lambda')
    ax.set_xlabel('credibility level'); ax.set_ylabel('empirical coverage')
    ax.set_title('Expected coverage', loc='left')
    ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"Calibration on {test_res['n_with_parameters']:,} held-out simulated "
                 'curves with a growth phase (grey band: 99 % range for a uniform '
                 'histogram)', x=0.01,
                 ha='left', fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(out / 'calibration.png', dpi=200)
    plt.close(fig)

    # per-scenario joint coverage, sorted
    ps = test_res['per_scenario']
    items = sorted(ps.items(), key=lambda kv: kv[1]['cov90_joint'])
    fig, ax = plt.subplots(figsize=(7, 9))
    y = np.arange(len(items))
    vals = [v['cov90_joint'] for _, v in items]
    ax.axvline(0.9, color=GREY, ls='--', lw=1)
    ax.hlines(y, 0, vals, color=GREY, lw=1)
    ax.plot(vals, y, 'o', color=BLUE, ms=4)
    ax.set_yticks(y); ax.set_yticklabels([k for k, _ in items], fontsize=6.5)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel('coverage of the joint 90 % credible region')
    ax.set_title('Per-scenario calibration (target 0.90)', loc='left')
    fig.tight_layout()
    fig.savefig(out / 'per_scenario_coverage.png', dpi=200)
    plt.close(fig)

    # reliability of P(GOOD)
    rel = np.array(test_res['classification']['reliability'])
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.plot([0, 1], [0, 1], color=GREY, ls='--', lw=1)
    ax.plot(rel[:, 0], rel[:, 1], 'o-', color=BLUE, lw=2, ms=5)
    ax.set_xlabel('predicted P(GOOD)'); ax.set_ylabel('observed fraction GOOD')
    ax.set_title(f"Reliability (ECE {test_res['classification']['ece']:.3f})", loc='left')
    fig.tight_layout()
    fig.savefig(out / 'reliability.png', dpi=200)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=DEFAULT_OUT)
    p.add_argument('--heldout', type=Path, default=None)
    p.add_argument('--out', type=Path, default=OUT)
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    ci = CurveInference.load(a.model)
    report = {'model': a.model.name}
    test_res, st = eval_test(ci, load_split(DATA / 'test.npz'))
    report['test'] = test_res
    print('test done', flush=True)
    report['benchmark_v2'] = bench = eval_benchmark(ci)
    print('benchmark done', flush=True)
    real, tab = eval_real(ci)
    report['real_2025'] = real
    tab.to_csv(a.out / 'real_2025_predictions.csv', index=False, float_format='%.4g')
    heldout = None
    if a.heldout:
        report['heldout'] = heldout = eval_heldout(a.heldout)
    report['training_history'] = ci.ckpt['history']
    (a.out / 'report.json').write_text(json.dumps(report, indent=1))
    figures(test_res, st, bench, heldout, a.out)
    print(json.dumps({k: report[k] for k in report if k not in (
        'training_history',)}, indent=1)[:6000])


if __name__ == '__main__':
    main()
