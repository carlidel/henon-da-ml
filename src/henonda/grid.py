"""Initial-condition grid: coarse scan, edge detection and radial band.

Initial conditions are (x, 0, y, 0) with x = r cos(alpha), y = r sin(alpha) in
normalised coordinates, alpha_k = (k + 1/2)(pi/2)/n_angles.

* Coarse scan: radii r_j = r_max j / n, j = 1..n, tracked ``coarse_turns``.
  The edge r_e(alpha) is the smallest radius lost before ``coarse_turns``
  (r_max if none is lost; ``edge_found`` is then False).
* Band: ``band_n_radii`` radii evenly spaced in [0.5, 1.05] r_e plus
  ``deep_n_radii`` evenly spaced in [0.1, 0.45] r_e, sorted by radius.
"""

from __future__ import annotations

import numpy as np

from henonda.config import StudyConfig


def angles(n: int) -> np.ndarray:
    return (np.arange(n) + 0.5) * (np.pi / 2) / n


def coarse_radii(n: int, r_max: float) -> np.ndarray:
    return r_max * np.arange(1, n + 1) / n


def detect_edge(radii: np.ndarray, lost_turn: np.ndarray, n_turns: int, r_max: float):
    """Edge per angle from a loss map.

    ``lost_turn`` has shape (n_angles, n_radii): loss turn, or -1 if alive
    after ``n_turns``. Returns (r_edge (n_angles,), edge_found (n_angles,)).
    """
    lost = (lost_turn >= 0) & (lost_turn < n_turns)
    found = lost.any(axis=1)
    first = np.argmax(lost, axis=1)
    r_edge = np.where(found, np.asarray(radii)[first], r_max)
    return r_edge, found


def band_fractions(cfg: StudyConfig) -> tuple[np.ndarray, np.ndarray]:
    """(fractions of r_e for every band orbit, is_deep flag), radius-sorted."""
    g = cfg.grid
    deep = np.linspace(*g.deep_range, g.deep_n_radii) if g.deep_n_radii else np.zeros(0)
    band = np.linspace(*g.band_range, g.band_n_radii)
    frac = np.concatenate([deep, band])
    is_deep = np.concatenate([np.ones(len(deep), bool), np.zeros(len(band), bool)])
    order = np.argsort(frac, kind="stable")
    return frac[order], is_deep[order]


def band_grid(cfg: StudyConfig, r_edge: np.ndarray) -> dict:
    """Band orbits of one pair, ordered by angle then radius.

    Returns arrays of length n_angles * n_per_angle: ``angle_index``,
    ``radius_index``, ``alpha``, ``r``, ``r_over_edge``, ``is_deep``,
    ``x0``, ``y0``.
    """
    alpha = angles(cfg.grid.n_angles)
    frac, is_deep = band_fractions(cfg)
    na, nr = len(alpha), len(frac)
    ai, ri = np.meshgrid(np.arange(na), np.arange(nr), indexing="ij")
    r = np.asarray(r_edge)[:, None] * frac[None, :]
    a = alpha[:, None] * np.ones((1, nr))
    return {
        "angle_index": ai.ravel().astype(np.int64),
        "radius_index": ri.ravel().astype(np.int64),
        "alpha": a.ravel(),
        "r": r.ravel(),
        "r_over_edge": np.tile(frac, na),
        "is_deep": np.tile(is_deep, na),
        "x0": (r * np.cos(a)).ravel(),
        "y0": (r * np.sin(a)).ravel(),
    }


def coarse_scan(cfg: StudyConfig, line, context=None) -> dict:
    """Track the coarse grid on ``line`` and detect the edge per angle."""
    from henonda.track import track_plain

    g = cfg.grid
    alpha = angles(g.n_angles)
    radii = coarse_radii(g.coarse_n_radii, g.coarse_r_max)
    rr, aa = np.meshgrid(radii, alpha)  # (n_angles, n_radii)
    res = track_plain(line, (rr * np.cos(aa)).ravel(), (rr * np.sin(aa)).ravel(),
                      cfg.tracking.coarse_turns, context=context)
    lost_turn = res["lost_turn"].reshape(rr.shape)
    r_edge, found = detect_edge(radii, lost_turn, cfg.tracking.coarse_turns, g.coarse_r_max)
    return {"alpha": alpha, "radii": radii, "lost_turn": lost_turn, "r_edge": r_edge,
            "edge_found": found, "n_turns": np.int64(cfg.tracking.coarse_turns)}
