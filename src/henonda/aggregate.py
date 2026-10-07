"""Connected-region DA(alpha, N), temperature scaling and conformal intervals."""

from __future__ import annotations

import numpy as np


def connected_da(r: np.ndarray, surv: np.ndarray) -> np.ndarray:
    """Expected connected-region DA along radial lines.

    ``r`` (..., R) radii sorted ascending along the last axis; ``surv`` (..., R)
    survival probabilities (or 0/1 indicators). DA = sum_j (r_j - r_{j-1})
    prod_{i<=j} S_i with r_0 = 0: for indicators it is the radius of the last
    orbit of the connected surviving region (0 if the innermost is lost).
    """
    r = np.asarray(r, dtype=float)
    dr = np.diff(r, axis=-1, prepend=0.0)
    return np.sum(dr * np.cumprod(np.asarray(surv, dtype=float), axis=-1), axis=-1)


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
