"""The network: a 1-D CNN embedding with four heads.

* ``mdn``: a K-component mixture of full-covariance Gaussians over the
  standardized log-parameters, i.e. q(theta | curve).  Trained by maximum
  likelihood on simulated (curve, theta) pairs this is neural posterior
  estimation; the mixture can represent skewed, correlated and two-peaked
  posteriors, which a single Gaussian cannot.
* ``good``: logit of P(GOOD).
* ``family``: logits over :data:`labels.FAMILIES`.
* ``scenario``: logits over the simulator's scenarios (auxiliary; it gives
  the embedding a finer target and names the closest scenario).
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.distributions import Categorical, MixtureSameFamily, MultivariateNormal

from curve_inference.encoding import N_CHANNELS, N_SCALARS

D_THETA = 3


class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out, k, stride):
        super().__init__()
        self.conv = nn.Conv1d(c_in, c_out, k, stride=stride, padding=k // 2)
        self.norm = nn.GroupNorm(8, c_out)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class CurveNet(nn.Module):
    def __init__(self, n_families: int, n_scenarios: int, n_components: int = 8,
                 width: int = 64, emb: int = 128):
        super().__init__()
        w = width
        self.features = nn.Sequential(
            ConvBlock(N_CHANNELS, w // 2, 7, 1),
            ConvBlock(w // 2, w, 5, 2),
            ConvBlock(w, w, 5, 1),
            ConvBlock(w, 2 * w, 5, 2),
            ConvBlock(2 * w, 2 * w, 3, 1),
            ConvBlock(2 * w, 2 * w, 3, 2),
            ConvBlock(2 * w, 2 * w, 3, 2),
        )
        self.embed = nn.Sequential(
            nn.Linear(4 * w + N_SCALARS, 256), nn.GELU(),
            nn.Linear(256, emb), nn.GELU())
        self.K = n_components
        n_tril = D_THETA * (D_THETA + 1) // 2
        self.mdn = nn.Sequential(nn.Linear(emb, 256), nn.GELU(),
                                 nn.Linear(256, self.K * (1 + D_THETA + n_tril)))
        self.good = nn.Linear(emb, 1)
        self.family = nn.Linear(emb, n_families)
        self.scenario = nn.Linear(emb, n_scenarios)
        self.register_buffer('tril_idx', torch.tril_indices(D_THETA, D_THETA))

    def embedding(self, x, s):
        h = self.features(x)
        # masked pooling: only positions inside the run
        m = nn.functional.interpolate(x[:, 2:3], size=h.shape[-1], mode='nearest')
        n = m.sum(-1).clamp_min(1.0)
        mean = (h * m).sum(-1) / n
        mx = (h + (m - 1) * 1e4).amax(-1)
        return self.embed(torch.cat([mean, mx, s], dim=1))

    def forward(self, x, s):
        e = self.embedding(x, s)
        return dict(emb=e, mdn=self.mdn(e), good=self.good(e).squeeze(-1),
                    family=self.family(e), scenario=self.scenario(e))

    def posterior(self, mdn_out) -> MixtureSameFamily:
        """q(theta_std | curve) from the raw ``mdn`` head output."""
        B, K, D = mdn_out.shape[0], self.K, D_THETA
        n_tril = D * (D + 1) // 2
        p = mdn_out.view(B, K, 1 + D + n_tril)
        logits, mean, tril_v = p[..., 0], p[..., 1:1 + D], p[..., 1 + D:]
        L = torch.zeros(B, K, D, D, device=mdn_out.device, dtype=mdn_out.dtype)
        L[..., self.tril_idx[0], self.tril_idx[1]] = tril_v
        diag = torch.diagonal(L, dim1=-2, dim2=-1)
        L = L - torch.diag_embed(diag) + torch.diag_embed(
            nn.functional.softplus(diag) + 1e-3)
        return MixtureSameFamily(Categorical(logits=logits),
                                 MultivariateNormal(mean, scale_tril=L))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
