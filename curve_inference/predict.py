"""Apply a trained CurveNet to one curve or many.

    from curve_inference.predict import CurveInference
    ci = CurveInference.load()
    out = ci.predict(time_h, od)          # one curve -> dict
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from curve_inference.encoding import features, resample
from curve_inference.labels import PARAM_NAMES
from curve_inference.model import CurveNet
from curve_inference.train import DEFAULT_OUT, mahalanobis

QUANTILES = (0.025, 0.05, 0.25, 0.5, 0.75, 0.95, 0.975)


class CurveInference:
    def __init__(self, ckpt: dict):
        self.ckpt = ckpt
        self.model = CurveNet(ckpt['n_families'], ckpt['n_scenarios'])
        self.model.load_state_dict(ckpt['state'])
        self.model.eval()
        self.mean = ckpt['theta_mean']
        self.std = ckpt['theta_std']
        self.families = ckpt['family_names']
        self.scenarios = ckpt['scenario_names']

    @classmethod
    def load(cls, path: Path | str = DEFAULT_OUT) -> 'CurveInference':
        return cls(torch.load(path, map_location='cpu', weights_only=False))

    @torch.no_grad()
    def raw(self, x, s, n_samples: int = 1000, seed: int = 0):
        """Batch inference on encoded inputs.

        Returns posterior samples of (A, mu, lambda) in natural units with
        shape (n_samples, N, 3), plus the classification outputs.
        """
        x, s = torch.as_tensor(x), torch.as_tensor(s)
        o = self.model(x, s)
        q = self.model.posterior(o['mdn'])
        torch.manual_seed(seed)
        z = q.sample((n_samples,))
        theta = z * self.std + self.mean
        fam = o['family'].softmax(-1)
        ood = mahalanobis(o['emb'], fam.argmax(-1), self.ckpt['ood_means'],
                          self.ckpt['ood_prec'])
        return dict(samples=theta.exp().numpy(),
                    log_q=q, p_good=torch.sigmoid(o['good']).numpy(),
                    p_family=fam.numpy(),
                    p_scenario=o['scenario'].softmax(-1).numpy(),
                    ood_score=ood.numpy(),
                    ood_flag=(ood > self.ckpt['ood_threshold']).numpy())

    def predict_many(self, curves, n_samples: int = 1000):
        """``curves`` is a list of (time_h, od).  Returns a list of dicts."""
        enc = [resample(t, y) for t, y in curves]
        x, s = features(np.stack([e[0] for e in enc]),
                        np.array([e[1] for e in enc]), np.array([e[2] for e in enc]))
        r = self.raw(x, s, n_samples)
        out = []
        for i in range(len(curves)):
            d = {'p_good': float(r['p_good'][i]),
                 'family': self.families[int(r['p_family'][i].argmax())],
                 'p_family': dict(zip(self.families, map(float, r['p_family'][i]))),
                 'closest_scenario': self.scenarios[int(r['p_scenario'][i].argmax())],
                 'ood_score': float(r['ood_score'][i]),
                 'out_of_distribution': bool(r['ood_flag'][i])}
            for j, name in enumerate(PARAM_NAMES):
                qs = np.quantile(r['samples'][:, i, j], QUANTILES)
                for qv, val in zip(QUANTILES, qs):
                    d[f'{name}_q{int(round(qv * 1000)):03d}'] = float(val)
            out.append(d)
        return out

    def predict(self, time_h, od, n_samples: int = 1000) -> dict:
        return self.predict_many([(time_h, od)], n_samples)[0]
