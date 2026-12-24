"""Train :class:`model.CurveNet` on a simulated split.

    python -m curve_inference.train --epochs 30
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from curve_inference.encoding import features
from curve_inference.labels import theta_defined, to_theta
from curve_inference.model import CurveNet, count_parameters

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'curve_inference' / 'data'
DEFAULT_OUT = ROOT / 'models' / 'curve_inference' / 'curvenet.pt'


def load_split(path, exclude_scenarios=()):
    d = dict(np.load(path, allow_pickle=False))
    names = list(d['scenario_names'])
    if exclude_scenarios:
        drop = np.isin(d['scenario'], [names.index(s) for s in exclude_scenarios])
        for k, v in list(d.items()):
            if k not in ('scenario_names', 'family_names') and len(v) == len(drop):
                d[k] = v[~drop]
    x, s = features(d['od'], d['duration'], d['dt'])
    ok = theta_defined(d['A'], d['mu'], d['lam'])
    theta = np.where(ok[:, None], to_theta(np.where(ok, d['A'], 1),
                                           np.where(ok, d['mu'], 1),
                                           np.where(ok, d['lam'], 1)), 0.0)
    return dict(raw=d, x=x, s=s, theta=theta.astype(np.float32), theta_ok=ok,
                good=d['good'].astype(np.float32),
                family=d['family'].astype(np.int64),
                scenario=d['scenario'].astype(np.int64))


def tensors(split, idx=None):
    keys = ('x', 's', 'theta', 'theta_ok', 'good', 'family', 'scenario')
    out = {}
    for k in keys:
        v = split[k] if idx is None else split[k][idx]
        out[k] = torch.as_tensor(v)
    return out


def losses(model, batch, theta_mean, theta_std):
    o = model(batch['x'], batch['s'])
    ok = batch['theta_ok']
    if ok.any():
        q = model.posterior(o['mdn'][ok])
        t = (batch['theta'][ok] - theta_mean) / theta_std
        nll = -q.log_prob(t).mean()
    else:
        nll = o['mdn'].sum() * 0.0
    bce = nn.functional.binary_cross_entropy_with_logits(o['good'], batch['good'])
    ce_f = nn.functional.cross_entropy(o['family'], batch['family'])
    ce_s = nn.functional.cross_entropy(o['scenario'], batch['scenario'])
    total = nll + bce + ce_f + 0.5 * ce_s
    return total, dict(nll=float(nll.detach()), bce=float(bce.detach()), ce_family=float(ce_f.detach()),
                       ce_scenario=float(ce_s.detach()))


@torch.no_grad()
def evaluate(model, split, theta_mean, theta_std, bs=2048):
    model.eval()
    n = len(split['x'])
    agg, w = {}, 0
    for i in range(0, n, bs):
        b = tensors(split, slice(i, i + bs))
        _, parts = losses(model, b, theta_mean, theta_std)
        m = len(b['x'])
        for k, v in parts.items():
            agg[k] = agg.get(k, 0.0) + v * m
        w += m
    return {k: v / w for k, v in agg.items()}


@torch.no_grad()
def fit_ood(model, split, n_families, bs=2048):
    """Class-conditional Gaussian on the embedding (shared covariance)."""
    model.eval()
    embs = []
    for i in range(0, len(split['x']), bs):
        b = tensors(split, slice(i, i + bs))
        embs.append(model.embedding(b['x'], b['s']))
    E = torch.cat(embs).double()
    fam = torch.as_tensor(split['family'])
    means = torch.stack([E[fam == f].mean(0) for f in range(n_families)])
    centred = E - means[fam]
    cov = centred.T @ centred / len(E)
    cov = cov + 1e-3 * torch.eye(cov.shape[0], dtype=cov.dtype) * cov.diagonal().mean()
    return means.float(), torch.linalg.inv(cov).float()


def mahalanobis(emb, fam_pred, means, prec):
    d = emb - means[fam_pred]
    return torch.einsum('bi,ij,bj->b', d, prec, d).sqrt()


def train(epochs=30, bs=512, lr=2e-3, out=DEFAULT_OUT, exclude_scenarios=(),
          threads=4, seed=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(threads)
    tr = load_split(DATA / 'train.npz', exclude_scenarios)
    va = load_split(DATA / 'val.npz', exclude_scenarios)
    theta_mean = torch.as_tensor(tr['theta'][tr['theta_ok']].mean(0))
    theta_std = torch.as_tensor(tr['theta'][tr['theta_ok']].std(0))
    n_fam = len(tr['raw']['family_names'])
    n_sc = len(tr['raw']['scenario_names'])
    model = CurveNet(n_fam, n_sc)
    print(f'{count_parameters(model)} parameters, {len(tr["x"])} training curves')
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * (len(tr['x']) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    history, best, best_state = [], np.inf, None
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        perm = np.random.permutation(len(tr['x']))
        for i in range(len(perm) // bs):
            b = tensors(tr, perm[i * bs:(i + 1) * bs])
            loss, _ = losses(model, b, theta_mean, theta_std)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
        v = evaluate(model, va, theta_mean, theta_std)
        v['epoch'] = ep + 1
        v['seconds'] = time.time() - t0
        history.append(v)
        score = v['nll'] + v['bce'] + v['ce_family']
        print(json.dumps({k: round(x, 4) if isinstance(x, float) else x
                          for k, x in v.items()}), flush=True)
        if score < best:
            best = score
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    means, prec = fit_ood(model, tr, n_fam)
    model.eval()
    with torch.no_grad():
        vb = tensors(va)
        o = model(vb['x'], vb['s'])
        d = mahalanobis(o['emb'], o['family'].argmax(1), means, prec)
    ood_threshold = float(np.quantile(d.numpy(), 0.99))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=model.state_dict(), theta_mean=theta_mean,
                    theta_std=theta_std, n_families=n_fam, n_scenarios=n_sc,
                    family_names=list(tr['raw']['family_names']),
                    scenario_names=list(tr['raw']['scenario_names']),
                    ood_means=means, ood_prec=prec, ood_threshold=ood_threshold,
                    exclude_scenarios=list(exclude_scenarios),
                    history=history), out)
    print(f'saved {out}')
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--lr', type=float, default=2e-3)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    p.add_argument('--exclude', nargs='*', default=(),
                   help='scenarios left out of training (held-out stress test)')
    a = p.parse_args(argv)
    train(a.epochs, a.batch_size, a.lr, a.out, tuple(a.exclude))


if __name__ == '__main__':
    main()
