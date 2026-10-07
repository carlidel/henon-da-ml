"""Survival network: orbit and map encoders, FiLM, radial transformer, hazard head.

One sample is a radial line (pair, angle) of R orbits sorted by radius. The
orbit encoder embeds every orbit; the map encoder turns the pair's map
features into FiLM parameters (gamma, beta) that modulate the orbit
embeddings; a 2-layer transformer mixes the orbits along the line (orbits
lost before the feature horizon are masked out of the attention); a linear
head gives K discrete-time hazard logits per orbit, h_k = sigmoid(logit_k) =
P(T in bin k | T >= e_k).

Loss = L_surv + lambda_da L_DA: the discrete-time negative log-likelihood of
the right-censored bins, plus the squared error of the connected-region
angular DA at every horizon (normalised by the outermost radius).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class MLP(nn.Sequential):
    def __init__(self, n_in: int, n_hidden: int, n_out: int, dropout: float = 0.0):
        super().__init__(nn.Linear(n_in, n_hidden), nn.GELU(), nn.Dropout(dropout),
                         nn.Linear(n_hidden, n_out))


class SurvivalNet(nn.Module):
    def __init__(self, f_orbit: int, f_map: int, n_radii: int, n_horizons: int, d: int = 64,
                 heads: int = 4, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.orbit = MLP(f_orbit, d, d, dropout)
        self.map = MLP(f_map, d, 2 * d, dropout)
        self.pos = nn.Parameter(torch.zeros(n_radii, d))
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True,
                                           norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(d, n_horizons)

    def forward(self, x_orbit, x_map, valid):
        """x_orbit (B, R, F), x_map (B, G), valid (B, R) bool -> logits (B, R, K)."""
        h = self.orbit(x_orbit)
        gamma, beta = self.map(x_map).chunk(2, dim=-1)
        h = h * (1 + gamma[:, None, :]) + beta[:, None, :] + self.pos[None, : h.shape[1]]
        pad = ~valid
        pad = pad & ~pad.all(dim=1, keepdim=True)  # never mask a whole line
        h = self.transformer(h, src_key_padding_mask=pad)
        return self.head(h)


# ---------------------------------------------------------------- losses
def survival_nll(logits, bin_index, valid):
    """Mean discrete-time NLL over valid orbits.

    Event in bin b < K: -sum_{j<b} log(1 - h_j) - log h_b; censored (b = K):
    -sum_{j<K} log(1 - h_j).
    """
    k = logits.shape[-1]
    ks = torch.arange(k, device=logits.device)
    b = bin_index.clamp(min=0)[..., None]
    log_h = F.logsigmoid(logits)
    log_1mh = F.logsigmoid(-logits)
    nll = -((ks < b) * log_1mh).sum(-1) - ((ks == b) * log_h).sum(-1)
    v = valid.to(logits.dtype)
    return (nll * v).sum() / v.sum().clamp(min=1)


def survival_from_logits(logits):
    """S_k = prod_{j<=k} (1 - h_j), same shape as logits."""
    return torch.exp(torch.cumsum(F.logsigmoid(-logits), dim=-1))


def connected_da_torch(r, surv):
    """Connected-region DA along the radius axis (dim 1): r (B, R), surv (B, R, K) -> (B, K)."""
    dr = torch.diff(r, dim=1, prepend=torch.zeros_like(r[:, :1]))
    return (dr[..., None] * torch.cumprod(surv, dim=1)).sum(dim=1)


def da_loss(logits, valid, r, surv_true):
    """Mean squared error of the angular DA at every horizon, normalised by r_max."""
    s_pred = survival_from_logits(logits) * valid[..., None]
    s_true = surv_true * valid[..., None]
    scale = r[:, -1:].clamp(min=1e-12)
    return ((connected_da_torch(r, s_pred) - connected_da_torch(r, s_true)) / scale).pow(2).mean()


# ---------------------------------------------------------------- training
@dataclass
class TrainConfig:
    epochs: int = 40
    lr: float = 3e-4
    weight_decay: float = 1e-2
    batch_lines: int = 64
    lambda_da: float = 0.1
    d_model: int = 64
    heads: int = 4
    layers: int = 2
    dropout: float = 0.1
    seed: int = 0

    @classmethod
    def from_study(cls, cfg, seed: int = 0) -> TrainConfig:
        t = cfg.train
        return cls(epochs=t.net_epochs, lr=t.net_lr, weight_decay=t.net_weight_decay,
                   batch_lines=t.net_batch_lines, lambda_da=t.net_lambda_da, d_model=t.net_d_model,
                   heads=t.net_heads, layers=t.net_layers, dropout=t.net_dropout, seed=seed)


def device_for(context: str = "cpu") -> str:
    """CUDA when the study runs on the GPU context and PyTorch has CUDA."""
    return "cuda" if context == "cupy" and torch.cuda.is_available() else "cpu"


def tensors(lines, device="cpu"):
    """Torch tensors of a :class:`henonda.dataset.Lines`."""
    valid = ~lines.early_lost
    out = {
        "x_orbit": torch.as_tensor(lines.x_orbit, dtype=torch.float32),
        "x_map": torch.as_tensor(lines.x_map, dtype=torch.float32),
        "valid": torch.as_tensor(valid),
        "bin": torch.as_tensor(lines.bin_index, dtype=torch.long),
        "r": torch.as_tensor(lines.r, dtype=torch.float32),
        "surv": torch.as_tensor(lines.surv, dtype=torch.float32),
    }
    return {k: v.to(device) for k, v in out.items()}


def loss_on(model, batch, lambda_da):
    logits = model(batch["x_orbit"], batch["x_map"], batch["valid"])
    ls = survival_nll(logits, batch["bin"], batch["valid"])
    ld = da_loss(logits, batch["valid"].float(), batch["r"], batch["surv"])
    return ls + lambda_da * ld, ls, ld


def train_member(train, val, tc: TrainConfig, log=None, device="cpu"):
    """Train one network; keeps the weights of the best validation epoch."""
    torch.manual_seed(tc.seed)
    gen = np.random.default_rng(tc.seed)
    tr = tensors(train, device)
    va = tensors(val, device) if val is not None and len(val) else None
    n, n_r, f = tr["x_orbit"].shape
    model = SurvivalNet(f, tr["x_map"].shape[1], n_r, tr["surv"].shape[-1], tc.d_model, tc.heads,
                        tc.layers, tc.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    steps_per_epoch = max(1, math.ceil(n / tc.batch_lines))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc.epochs * steps_per_epoch)
    best, best_state, history = math.inf, None, []
    for epoch in range(tc.epochs):
        model.train()
        perm = gen.permutation(n)
        for s in range(steps_per_epoch):
            idx = torch.as_tensor(perm[s * tc.batch_lines:(s + 1) * tc.batch_lines], device=device)
            batch = {k: v[idx] for k, v in tr.items()}
            loss, _, _ = loss_on(model, batch, tc.lambda_da)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            tr_loss = loss_on(model, tr, tc.lambda_da)[0].item()
            va_loss = loss_on(model, va, tc.lambda_da)[0].item() if va is not None else tr_loss
        history.append({"epoch": epoch, "train": tr_loss, "val": va_loss})
        if log:
            log(f"epoch {epoch}: train {tr_loss:.4f} val {va_loss:.4f}")
        if va_loss < best:
            best = va_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    return model, history


def predict_logits(model, lines, batch: int = 4096) -> np.ndarray:
    device = next(model.parameters()).device
    out = []
    for i in range(0, len(lines), batch):
        t = tensors(lines.subset(slice(i, i + batch)), device)
        with torch.no_grad():
            out.append(model(t["x_orbit"], t["x_map"], t["valid"]).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0,) + lines.surv.shape[1:])


def train_ensemble(train, val, cfg, log=None):
    members, histories = [], []
    device = device_for(cfg.context)
    for m in range(cfg.train.net_ensemble):
        model, hist = train_member(train, val, TrainConfig.from_study(cfg, seed=cfg.train.seed + m),
                                   log=log, device=device)
        members.append(model)
        histories.append(hist)
    return members, histories


def ensemble_logits(members, lines) -> np.ndarray:
    """Mean of the members' hazard logits, (L, R, K)."""
    return np.mean([predict_logits(m, lines) for m in members], axis=0)
