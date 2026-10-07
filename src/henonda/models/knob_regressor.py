"""Knob regressor: MLP from the configuration knobs to angular DA at the K horizons.

This is the "current approach" test: it sees only the design knobs (tunes,
log(1 + eps), number of elements, summed sextupole and octupole strengths,
beam-beam surrogate parameters) and the angle, optionally the seed index,
and regresses the tracked angular DA(t_k) in normalised units. No tracking
feature enters.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
from torch import nn

from henonda.aggregate import connected_da


def knob_matrix(pairs: pd.DataFrame, pair_ids, angles, with_seed: bool) -> np.ndarray:
    """Knob features for each (pair, angle) line."""
    p = pairs.set_index("pair_id").loc[list(pair_ids)]
    cols = [
        p.qx.to_numpy(), p.qy.to_numpy(), np.log10(1 + p.eps.to_numpy()),
        p.n_elements.to_numpy(float),
        np.array([float(np.sum(s)) for s in p.sextupole]),
        np.array([float(np.sum(m)) for m in p.octupole_mu]),
        p.bb_tune_shift.to_numpy(), p.bb_separation.to_numpy(),
        np.asarray(angles, float),
    ]
    if with_seed:
        cols.append(p.seed_index.to_numpy(float))
    return np.column_stack(cols).astype(np.float32)


def tracked_angular_da(lines) -> np.ndarray:
    """Tracked connected DA (L, K) from the survival labels (early losses count as lost)."""
    s = lines.surv * (~lines.early_lost)[..., None]
    return np.stack([connected_da(lines.r, s[..., k]) for k in range(s.shape[-1])], axis=-1)


class KnobRegressor:
    def __init__(self, hidden: int = 64, epochs: int = 300, lr: float = 3e-3, seed: int = 0):
        self.hidden, self.epochs, self.lr, self.seed = hidden, epochs, lr, seed

    def fit(self, x, y, x_val=None, y_val=None):
        torch.manual_seed(self.seed)
        self.mu, self.sd = x.mean(0), x.std(0)
        # near-constant knobs in the training split are only centred (as in henonda.dataset)
        self.sd = np.where(self.sd > 1e-6 * (1 + np.abs(self.mu)), self.sd, 1.0)
        self.ymu, self.ysd = y.mean(0), y.std(0) + 1e-9
        xt = torch.as_tensor(self._scale(x), dtype=torch.float32)
        yt = torch.as_tensor((y - self.ymu) / self.ysd, dtype=torch.float32)
        self.net = nn.Sequential(nn.Linear(x.shape[1], self.hidden), nn.GELU(),
                                 nn.Linear(self.hidden, self.hidden), nn.GELU(),
                                 nn.Linear(self.hidden, y.shape[1]))
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        best, best_state = math.inf, None
        for _ in range(self.epochs):
            self.net.train()
            loss = (self.net(xt) - yt).pow(2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            score = loss.item() if x_val is None or not len(x_val) else self._mse(x_val, y_val)
            if score < best:
                best = score
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
        self.net.load_state_dict(best_state)
        self.net.eval()
        return self

    def _scale(self, x):
        return np.clip((x - self.mu) / self.sd, -10.0, 10.0)

    def _mse(self, x, y):
        return float(np.mean(((self.predict(x) - y) / self.ysd) ** 2))

    def predict(self, x) -> np.ndarray:
        with torch.no_grad():
            out = self.net(torch.as_tensor(self._scale(x), dtype=torch.float32)).numpy()
        return out * self.ysd + self.ymu
