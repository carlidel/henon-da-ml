"""Chunked tracking with checkpoints, labels, replicas and long runs.

A modulated map depends on the absolute turn, so every chunk restarts from the
checkpointed particles with their ``at_turn`` intact: a resumed run is
bit-identical to an uninterrupted one (tested). Only alive particles are
tracked; each chunk ends with an atomic checkpoint ``ckpt.npz`` holding the
full state, the turn reached and a run key; a later call with the same key
resumes from it. Checkpoints are removed when the run completes.

Label conventions: ``lost_turn`` is xtrack's ``at_turn`` of a lost particle
(the 0-based turn in which it was lost = completed turns), -1 if alive at the
horizon. Survival times are right-censored: ``time = lost_turn`` and
``event = True`` when lost, ``time = horizon`` and ``event = False`` otherwise.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np

from henonda.aggregate import survives, tracked_da_curve
from henonda.config import StudyConfig
from henonda.io import read_npz, write_npz

log = logging.getLogger(__name__)

STATE_FIELDS = ("particle_id", "x", "px", "y", "py", "zeta", "delta", "state", "at_turn")


def _to_host(ctx, arr):
    # A multi-frame ParticlesMonitor on a GPU context already returns host arrays
    if ctx is None or isinstance(arr, np.ndarray):
        return np.asarray(arr)
    return ctx.nparray_from_context_array(arr)


def particles_state(p) -> dict:
    """Host copies of the fields needed to resume tracking, ordered by particle_id."""
    ctx = p._context
    pid = _to_host(ctx, p.particle_id)
    order = np.argsort(pid, kind="stable")
    return {name: _to_host(ctx, getattr(p, name))[order].copy() for name in STATE_FIELDS}


def lost_turn_from_state(state: dict) -> np.ndarray:
    """at_turn of lost particles (the turn in which they were lost), -1 if alive."""
    return np.where(state["state"] > 0, -1, state["at_turn"]).astype(np.int64)


def initial_state(x0, y0, px0=None, py0=None, at_turn: int = 0) -> dict:
    x0 = np.asarray(x0, dtype=float)
    n = len(x0)
    zero = np.zeros(n)
    return {
        "particle_id": np.arange(n, dtype=np.int64),
        "x": x0.copy(),
        "px": zero.copy() if px0 is None else np.asarray(px0, float).copy(),
        "y": np.asarray(y0, dtype=float).copy(),
        "py": zero.copy() if py0 is None else np.asarray(py0, float).copy(),
        "zeta": zero.copy(),
        "delta": zero.copy(),
        "state": np.ones(n, dtype=np.int64),
        "at_turn": np.full(n, at_turn, dtype=np.int64),
    }


def _make_particles(state: dict, idx: np.ndarray, context):
    import xtrack as xt

    return xt.Particles(_context=context, **{k: state[k][idx] for k in STATE_FIELDS})


def track_state(line, state: dict, num_turns: int, context=None) -> dict:
    """Track the alive particles of ``state`` for ``num_turns``; returns the new state."""
    out = {k: v.copy() for k, v in state.items()}
    alive = np.flatnonzero(state["state"] > 0)
    if len(alive) == 0 or num_turns <= 0:
        return out
    p = _make_particles(state, alive, context)
    line.track(p, num_turns=int(num_turns))
    new = particles_state(p)
    pos = np.searchsorted(state["particle_id"], new["particle_id"])
    for k in STATE_FIELDS:
        out[k][pos] = new[k]
    return out


def current_turn(state: dict) -> int | None:
    alive = state["state"] > 0
    if not alive.any():
        return None
    turns = np.unique(state["at_turn"][alive])
    if len(turns) != 1:
        raise ValueError(f"alive particles at different turns: {turns[:5]}")
    return int(turns[0])


def run_chunked(line, state: dict, target_turn: int, chunk_turns: int, ckpt_dir=None,
                run_key: str = "", context=None) -> dict:
    """Track until ``target_turn`` in chunks, checkpointing after each chunk.

    Every chunk logs the turn reached, the surviving orbits, the throughput
    and an ETA. The checkpoint also stores the turn the run started from and
    the wall time spent so far, so ``henonda status`` can estimate the time
    left of an interrupted or running job.
    """
    import time

    from henonda.progress import Progress, fmt_duration

    ckpt = Path(ckpt_dir) / "ckpt.npz" if ckpt_dir is not None else None
    first_turn = current_turn(state)
    spent = 0.0
    if ckpt is not None and ckpt.exists():
        data = read_npz(ckpt)
        if str(data.get("run_key", "")) == run_key and int(data["target_turn"]) == target_turn:
            state = {k: data[k] for k in STATE_FIELDS}
            first_turn = int(data.get("first_turn", first_turn or 0))
            spent = float(data.get("elapsed_s", 0.0))
            log.info("%s: resuming from checkpoint at turn %s / %s (%s already spent)", run_key,
                     current_turn(state), target_turn, fmt_duration(spent))
        else:
            log.warning("%s: ignoring a checkpoint of another run (%s)", run_key,
                        str(data.get("run_key", "")))
    turn0 = current_turn(state)
    if turn0 is None or turn0 >= target_turn:
        log.info("%s: nothing to track (turn %s, target %s)", run_key, turn0, target_turn)
    else:
        n_total = len(state["state"])
        prog = Progress(run_key or "tracking", target_turn - (first_turn or 0), unit="turns",
                        logger=log, every_s=0.0, start=turn0 - (first_turn or 0))
        t_start = time.time()
        while True:
            turn = current_turn(state)
            if turn is None or turn >= target_turn:
                break
            n = min(chunk_turns, target_turn - turn)
            alive_before = int((state["state"] > 0).sum())
            t0 = time.time()
            state = track_state(line, state, n, context=context)
            dt = time.time() - t0
            alive = int((state["state"] > 0).sum())
            if ckpt is not None:
                write_npz(ckpt, {**state, "run_key": np.array(run_key), "target_turn": target_turn,
                                 "first_turn": first_turn or 0,
                                 "elapsed_s": spent + time.time() - t_start})
            reached = current_turn(state)
            prog.update((reached if reached is not None else target_turn) - (first_turn or 0),
                        extra=f"alive {alive}/{n_total}, chunk {fmt_duration(dt)} "
                              f"({alive_before * n / max(dt, 1e-9):.3g} orbit-turns/s)", force=True)
            if alive == 0:
                log.info("%s: every orbit lost at turn %s", run_key, reached)
                break
    if ckpt is not None and ckpt.exists():
        ckpt.unlink()
    return state


def track_plain(line, x0, y0, num_turns: int, context=None, at_turn: int = 0) -> dict:
    """Track (x0, 0, y0, 0) for ``num_turns`` in one call; host state and loss turns."""
    st = track_state(line, initial_state(x0, y0, at_turn=at_turn), num_turns, context=context)
    st["lost_turn"] = lost_turn_from_state(st)
    return st


def censor(lost_turn: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """(time, event) of right-censored survival at ``horizon``."""
    lt = np.asarray(lost_turn)
    event = (lt >= 0) & (lt < horizon)
    time = np.where(event, lt, horizon).astype(np.int64)
    return time, event


# ---------------------------------------------------------------- horizons
def survival_edges(cfg: StudyConfig) -> np.ndarray:
    """n_bins + 1 log-spaced bin edges from feature_turns to label_turns."""
    t = cfg.tracking
    e = np.logspace(math.log10(t.feature_turns), math.log10(t.label_turns), cfg.dataset.n_bins + 1)
    return np.round(e).astype(np.int64)


def da_horizons(cfg: StudyConfig, max_turn: int) -> np.ndarray:
    """Turns at which tracked DA(N) is reported, up to ``max_turn``.

    Union of the indicator sample turns, the survival bin edges, a 6 per
    decade log grid continuing past label_turns, the time-head targets and
    ``max_turn`` itself.
    """
    t = cfg.tracking
    turns = set(int(v) for v in t.sample_turns) | set(int(v) for v in survival_edges(cfg))
    k = 1
    while True:
        v = int(round(10 ** (math.log10(t.label_turns) + k / 6)))
        if v > max_turn:
            break
        turns.add(v)
        k += 1
    turns |= {int(v) for v in cfg.timehead.target_turns if v <= max_turn}
    turns.add(int(max_turn))
    return np.array(sorted(v for v in turns if v <= max_turn), dtype=np.int64)


# ---------------------------------------------------------------- stages
def _grid_shape(grid: dict) -> tuple[int, int]:
    na = int(grid["angle_index"].max()) + 1
    return na, len(grid["angle_index"]) // na


def _da(grid: dict, lost_turn: np.ndarray, horizons) -> tuple:
    shape = _grid_shape(grid)
    return tracked_da_curve(grid["r"].reshape(shape), lost_turn.reshape(shape), horizons)


def run_labels(cfg: StudyConfig, line, grid: dict, ckpt_dir=None, run_key: str = "",
               context=None) -> dict:
    """Stage 5: band orbits from turn 0 to label_turns in label_chunks chunks."""
    t = cfg.tracking
    state = initial_state(grid["x0"], grid["y0"])
    state = run_chunked(line, state, t.label_turns, t.label_turns // t.label_chunks,
                        ckpt_dir=ckpt_dir, run_key=run_key, context=context)
    lost = lost_turn_from_state(state)
    time, event = censor(lost, t.label_turns)
    horizons = da_horizons(cfg, t.label_turns)
    da_angle, da_pair = _da(grid, lost, horizons)
    return {
        **{f"grid_{k}": v for k, v in grid.items()},
        "lost_turn": lost, "time": time, "event": event,
        "horizon": np.int64(t.label_turns),
        "da_turns": horizons, "da_angle": da_angle, "da_pair": da_pair,
        **{f"final_{k}": v for k, v in state.items()},
    }


def boundary_distance(grid: dict, lost_turn: np.ndarray, horizon: int, r_edge) -> np.ndarray:
    """|r - b(alpha)| / r_e(alpha), b = midpoint between the last orbit of the
    connected surviving region and the next radius (per angle)."""
    na, nr = _grid_shape(grid)
    r = grid["r"].reshape(na, nr)
    s = survives(lost_turn, horizon).reshape(na, nr)
    n_conn = np.argmin(np.concatenate([s, np.zeros((na, 1), bool)], axis=1), axis=1)
    rp = np.concatenate([np.zeros((na, 1)), r, r[:, -1:]], axis=1)
    b = np.where(n_conn == nr, r[:, -1], 0.5 * (rp[np.arange(na), n_conn] + rp[np.arange(na), n_conn + 1]))
    return (np.abs(r - b[:, None]) / np.asarray(r_edge)[:, None]).ravel()


def run_replicas(cfg: StudyConfig, line, grid: dict, labels: dict, r_edge, ckpt_dir=None,
                 run_key: str = "", context=None) -> dict:
    """Stage 6: copies of the orbits nearest the DA boundary, displaced by
    (c + 1) * rel_displacement relative in x, tracked to label_turns."""
    rc, t = cfg.replicas, cfg.tracking
    dist = boundary_distance(grid, labels["lost_turn"], t.label_turns, r_edge)
    n_orb = len(dist)
    k = rc.n_orbits if rc.n_orbits is not None else max(1, round(rc.fraction * n_orb))
    chosen = np.sort(np.argsort(dist, kind="stable")[: min(k, n_orb)])
    copies = np.arange(rc.copies)
    x0 = (grid["x0"][chosen][:, None] * (1 + (copies[None, :] + 1) * rc.rel_displacement)).ravel()
    y0 = np.repeat(grid["y0"][chosen], rc.copies)
    state = run_chunked(line, initial_state(x0, y0), t.label_turns,
                        t.label_turns // t.label_chunks, ckpt_dir=ckpt_dir, run_key=run_key,
                        context=context)
    lost = lost_turn_from_state(state).reshape(len(chosen), rc.copies)
    return {"orbit_index": chosen.astype(np.int64), "copy_rel_displacement":
            (copies + 1) * rc.rel_displacement, "lost_turn": lost,
            "original_lost_turn": labels["lost_turn"][chosen],
            "horizon": np.int64(t.label_turns), "boundary_distance": dist[chosen]}


def run_continuation(cfg: StudyConfig, line, grid: dict, prev: dict, target_turn: int,
                     chunk_turns: int, ckpt_dir=None, run_key: str = "", context=None) -> dict:
    """Stages 7 and 8: survivors of ``prev`` continue to ``target_turn``."""
    state = {k: prev[f"final_{k}"] for k in STATE_FIELDS}
    state = run_chunked(line, state, target_turn, chunk_turns, ckpt_dir=ckpt_dir,
                        run_key=run_key, context=context)
    lost = lost_turn_from_state(state)
    time, event = censor(lost, target_turn)
    horizons = da_horizons(cfg, target_turn)
    da_angle, da_pair = _da(grid, lost, horizons)
    return {"lost_turn": lost, "time": time, "event": event, "horizon": np.int64(target_turn),
            "da_turns": horizons, "da_angle": da_angle, "da_pair": da_pair,
            **{f"final_{k}": v for k, v in state.items()}}


def grid_from_labels(labels: dict) -> dict:
    return {k[5:]: v for k, v in labels.items() if k.startswith("grid_")}


def ckpt_root(cfg: StudyConfig) -> Path:
    return cfg.results_dir / "ckpt"
