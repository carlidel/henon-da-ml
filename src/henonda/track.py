"""Chunked tracking with checkpoints, labels, replicas and long runs."""

from __future__ import annotations

import numpy as np


def _to_host(ctx, arr):
    return ctx.nparray_from_context_array(arr) if ctx is not None else np.asarray(arr)


def particles_state(p) -> dict:
    """Host copies of the fields needed to resume tracking, ordered by particle_id."""
    ctx = p._context
    pid = _to_host(ctx, p.particle_id)
    order = np.argsort(pid, kind="stable")
    out = {}
    for name in ("particle_id", "x", "px", "y", "py", "zeta", "delta", "state", "at_turn",
                 "at_element", "s"):
        out[name] = _to_host(ctx, getattr(p, name))[order].copy()
    return out


def lost_turn_from_state(state: dict) -> np.ndarray:
    """at_turn of lost particles (the turn in which they were lost), -1 if alive."""
    return np.where(state["state"] > 0, -1, state["at_turn"]).astype(np.int64)


def track_plain(line, x0, y0, num_turns: int, context=None, at_turn: int = 0) -> dict:
    """Track (x0, 0, y0, 0) for ``num_turns``; returns the host state and loss turns."""
    import xtrack as xt

    p = xt.Particles(x=np.asarray(x0, float), y=np.asarray(y0, float),
                     at_turn=at_turn, _context=context)
    line.track(p, num_turns=int(num_turns))
    st = particles_state(p)
    st["lost_turn"] = lost_turn_from_state(st)
    return st
