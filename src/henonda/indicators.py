"""Wrappers of xtrack.chaos and orbit statistics (stage 4).

``run_indicators`` computes every indicator of ``xt.chaos.compute_indicators``
on the band orbits of one pair (4 ghosts, eps = 1e-8, renormalisation every
10 turns, in-line Birkhoff FMA with the tune monitor first in the line).
``orbit_statistics`` tracks the same orbits on a plain line with a
``ParticlesMonitor`` every ``monitor_every`` turns.

Columns use sample indices, not turn numbers, so presets with different
horizons share one schema: ``*_s{i}`` at ``tracking.sample_turns[i]`` and
``rem_h{i}`` at ``tracking.rem_turns[i]``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from henonda.config import StudyConfig
from henonda.mapfeat import nearest_resonance

# Finite-difference floor of the ghost method at eps = 1e-8 (docs/xtrack_chaos.md):
# values below are noise and are floored before taking log10 (henonda.dataset).
FLOORS = {"sali": 1e-6, "gali2": 1e-6, "gali3": 1e-12, "gali4": 1e-18}


def indicator_line(specs, spectrum, n_particles: int, cfg: StudyConfig, context=None):
    import xtrack as xt

    from henonda.lattice import build_line

    monitor = xt.chaos.BirkhoffTuneMonitor(num_particles=n_particles,
                                           window=cfg.tracking.fma_window, _context=context)
    return build_line(specs, spectrum, context=context, loss_radius=cfg.grid.loss_radius,
                      prepend=[monitor])


def compute(cfg: StudyConfig, line, x0, y0, context=None):
    """The direct ``xt.chaos.compute_indicators`` call used by the study."""
    import xtrack as xt

    t = cfg.tracking
    particles = xt.Particles(x=np.asarray(x0, float), y=np.asarray(y0, float), _context=context)
    return xt.chaos.compute_indicators(
        line, particles, num_turns=t.feature_turns, sample_turns=t.sample_turns,
        indicators=("fli", "sali", "gali", "rem", "fma"), n_ghosts=t.n_ghosts,
        displacement=t.displacement, renorm_every=t.renorm_every, rem_turns=t.rem_turns,
        fma_window=t.fma_window,
    )


def lyapunov_slope(log_growth: np.ndarray, sample_turns) -> np.ndarray:
    """Least-squares slope of max-over-ghosts log growth vs turn across the samples."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows of lost orbits
        lg = np.nanmax(log_growth, axis=2) if log_growth.ndim == 3 else log_growth
    t = np.asarray(sample_turns, float)
    tc = t - t.mean()
    with np.errstate(invalid="ignore"):
        return np.sum(tc[:, None] * (lg - lg.mean(axis=0)), axis=0) / np.sum(tc * tc)


def indicator_columns(res, cfg: StudyConfig) -> dict:
    """Flatten a ChaosIndicators result into per-orbit columns."""
    out = {"ind_lost_turn": np.asarray(res.lost_at_turn, dtype=np.int64)}
    for i in range(len(res.sample_turns)):
        out[f"valid_s{i}"] = np.asarray(res.valid[i], dtype=bool)
        out[f"fli_s{i}"] = res.fli[i]
        out[f"fli_n_s{i}"] = res.lyapunov[i]
        out[f"fli_birkhoff_s{i}"] = res.fli_birkhoff[i]
        out[f"sali_s{i}"] = res.sali[i]
        for k in sorted(res.gali):
            out[f"gali{k}_s{i}"] = res.gali[k][i]
    out["lyap_slope"] = lyapunov_slope(res.log_growth, res.sample_turns)
    for i in range(len(res.rem_turns)):
        out[f"rem_h{i}"] = res.rem[i]
    for name in ("qx", "qy", "qx2", "qy2", "tune_diffusion"):
        out[name] = np.asarray(getattr(res, name), dtype=float)
    out["fma_valid"] = np.asarray(res.fma_valid, dtype=bool)
    dist, order = nearest_resonance(out["qx"], out["qy"], max_order=10)
    out["res_dist"] = dist
    out["res_order"] = order.astype(np.int64)
    return out


def orbit_statistics(cfg: StudyConfig, specs, spectrum, x0, y0, context=None) -> dict:
    """Amplitude excursion and action fluctuation from a ParticlesMonitor every
    ``monitor_every`` turns over ``feature_turns`` (records after a loss are masked)."""
    import xtrack as xt

    from henonda.lattice import build_line
    from henonda.track import _to_host

    t = cfg.tracking
    n = len(x0)
    mon = xt.ParticlesMonitor(start_at_turn=0, stop_at_turn=1,
                              n_repetitions=t.feature_turns // t.monitor_every,
                              repetition_period=t.monitor_every, num_particles=n,
                              _context=context)
    line = build_line(specs, spectrum, context=context, loss_radius=cfg.grid.loss_radius,
                      prepend=[mon])
    p = xt.Particles(x=np.asarray(x0, float), y=np.asarray(y0, float), _context=context)
    line.track(p, num_turns=t.feature_turns)

    def rec(name):  # (n, records)
        return np.asarray(_to_host(context, getattr(mon, name)))[:, :, 0].T

    alive = rec("state") > 0
    x, px, y, py = rec("x"), rec("px"), rec("y"), rec("py")
    return stats_from_records(x, px, y, py, alive)


def stats_from_records(x, px, y, py, alive) -> dict:
    """Orbit statistics from records of shape (n_orbits, n_records)."""
    jx = 0.5 * (x * x + px * px)
    jy = 0.5 * (y * y + py * py)
    rho = np.sqrt(2 * (jx + jy))
    m = alive.astype(float)
    cnt = m.sum(axis=1)

    def masked(a, fn, fill):
        return fn(np.where(alive, a, fill), axis=1)

    with np.errstate(invalid="ignore", divide="ignore"):
        mean_x = (jx * m).sum(1) / cnt
        mean_y = (jy * m).sum(1) / cnt
        std_x = np.sqrt(((jx - mean_x[:, None]) ** 2 * m).sum(1) / cnt)
        std_y = np.sqrt(((jy - mean_y[:, None]) ** 2 * m).sum(1) / cnt)
        out = {
            "stat_rho_max_ratio": masked(rho, np.max, -np.inf) / rho[:, 0],
            "stat_jx_relstd": std_x / mean_x,
            "stat_jy_relstd": std_y / mean_y,
            "stat_jx_maxmin": masked(jx, np.max, -np.inf) / masked(jx, np.min, np.inf),
            "stat_jy_maxmin": masked(jy, np.max, -np.inf) / masked(jy, np.min, np.inf),
            "stat_n_records": cnt.astype(np.int64),
        }
    return out


def orbit_table(cfg: StudyConfig, pair_id: str, grid: dict, ind: dict, stats: dict) -> pd.DataFrame:
    """orbits/{pair}.parquet: one row per band orbit."""
    df = pd.DataFrame({
        "pair_id": pair_id,
        "orbit_index": np.arange(len(grid["r"]), dtype=np.int64),
        "angle_index": grid["angle_index"], "radius_index": grid["radius_index"],
        "alpha": grid["alpha"], "r": grid["r"], "r_over_edge": grid["r_over_edge"],
        "is_deep": grid["is_deep"], "x0": grid["x0"], "y0": grid["y0"],
        "jx0": 0.5 * grid["x0"] ** 2, "jy0": 0.5 * grid["y0"] ** 2,
    })
    for k, v in {**ind, **stats}.items():
        df[k] = v
    return df


def run_stage(cfg: StudyConfig, pair_id: str, specs, spectrum, grid: dict,
              context=None) -> pd.DataFrame:
    """Stage 4 for one pair: indicators + orbit statistics -> orbit table."""
    n = len(grid["x0"])
    line = indicator_line(specs, spectrum, n, cfg, context=context)
    res = compute(cfg, line, grid["x0"], grid["y0"], context=context)
    ind = indicator_columns(res, cfg)
    stats = orbit_statistics(cfg, specs, spectrum, grid["x0"], grid["y0"], context=context)
    return orbit_table(cfg, pair_id, grid, ind, stats)
