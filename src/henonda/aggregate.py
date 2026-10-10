"""Connected-region DA(alpha, N), temperature scaling and conformal intervals."""

from __future__ import annotations

import numpy as np


def connected_da(r: np.ndarray, surv: np.ndarray, how: str = "product") -> np.ndarray:
    """Expected connected-region DA along radial lines.

    ``r`` (..., R) radii sorted ascending along the last axis; ``surv`` (..., R)
    survival probabilities (or 0/1 indicators). DA = sum_j (r_j - r_{j-1}) C_j
    with r_0 = 0, where C_j is the probability that the orbits up to j all
    survive: prod_{i<=j} S_i if they survive independently (``how="product"``),
    min_{i<=j} S_i if they are nested, an outer orbit surviving only when the
    inner ones do (``how="runmin"``). For indicators both give the radius of the
    last orbit of the connected surviving region (0 if the innermost is lost).
    With probabilities the product compounds every small doubt along the line
    and is biased low.
    """
    r = np.asarray(r, dtype=float)
    dr = np.diff(r, axis=-1, prepend=0.0)
    s = np.asarray(surv, dtype=float)
    if how == "product":
        c = np.cumprod(s, axis=-1)
    elif how == "runmin":
        c = np.minimum.accumulate(s, axis=-1)
    else:
        raise ValueError(f"unknown DA read-out {how!r}")
    return np.sum(dr * c, axis=-1)


def survives(lost_turn: np.ndarray, horizon) -> np.ndarray:
    """Survival indicator at ``horizon`` for loss turns (-1 = alive at the end)."""
    lt = np.asarray(lost_turn)
    return (lt < 0) | (lt >= horizon)


def tracked_da_curve(r_grid: np.ndarray, lost_grid: np.ndarray, horizons) -> tuple:
    """Tracked angular and pair DA at each horizon.

    ``r_grid``, ``lost_grid``: (n_angles, n_radii), radius-sorted per angle.
    Returns (da_angle (H, n_angles), da_pair (H,)); pair DA is the mean over angles.
    """
    da = np.array([connected_da(r_grid, survives(lost_grid, h)) for h in horizons])
    return da, da.mean(axis=1)


# ---------------------------------------------------------------- model-based DA
def angular_da(r: np.ndarray, surv: np.ndarray, early_lost: np.ndarray,
               how: str = "product") -> np.ndarray:
    """Predicted connected angular DA (L, K) from per-orbit survival (L, R, K);
    orbits lost before the feature horizon are known to be lost (S = 0)."""
    s = np.where(np.asarray(early_lost)[..., None], 0.0, surv)
    return np.stack([connected_da(r, s[..., k], how) for k in range(s.shape[-1])], axis=-1)


# ---------------------------------------------------------------- temperature scaling
def _sigmoid(x):
    return 0.5 * (1 + np.tanh(0.5 * x))


def fit_temperatures(logits: np.ndarray, bin_index: np.ndarray, valid: np.ndarray,
                     bounds=(0.05, 20.0)) -> np.ndarray:
    """Temperature T_k per horizon minimising the hazard NLL of the orbits at
    risk in bin k (bin_index >= k), with event = (bin_index == k).

    ``logits`` (N, K), ``bin_index`` (N,) with K = censored, ``valid`` (N,).
    A bin without both outcomes keeps T = 1.
    """
    from scipy.optimize import minimize_scalar

    logits = np.asarray(logits, float)[valid]
    b = np.asarray(bin_index)[valid]
    k_all = logits.shape[1]
    temps = np.ones(k_all)
    for k in range(k_all):
        risk = b >= k
        y = (b[risk] == k).astype(float)
        if risk.sum() == 0 or y.min() == y.max():
            continue
        z = logits[risk, k]

        def nll(log_t, z=z, y=y):
            p = np.clip(_sigmoid(z / np.exp(log_t)), 1e-12, 1 - 1e-12)
            return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

        res = minimize_scalar(nll, bounds=np.log(bounds), method="bounded")
        temps[k] = float(np.exp(res.x))
    return temps


def survival_from_logits(logits: np.ndarray) -> np.ndarray:
    """S_k = prod_{j<=k} (1 - sigmoid(logit_j))."""
    return np.exp(np.cumsum(np.log(np.clip(1 - _sigmoid(logits), 1e-300, 1)), axis=-1))


# ---------------------------------------------------------------- conformal
def conformal_quantile(residuals: np.ndarray, alpha: float) -> float:
    """Split-conformal quantile: the ceil((n + 1)(1 - alpha))-th smallest
    absolute residual; +inf when the calibration set is too small."""
    r = np.sort(np.abs(np.asarray(residuals, float)))
    n = len(r)
    rank = int(np.ceil((n + 1) * (1 - alpha)))
    return float(r[rank - 1]) if 1 <= rank <= n else float("inf")


def conformal_interval(pred: np.ndarray, q: float) -> tuple[np.ndarray, np.ndarray]:
    pred = np.asarray(pred, float)
    return np.maximum(pred - q, 0.0), pred + q
