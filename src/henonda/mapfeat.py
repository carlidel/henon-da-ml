"""Map features: tunes, resonance distances, amplitude detuning and first-order RDTs.

Conventions (normalised coordinates, beta = 1 at every kick):

* ``a = x - i px = sqrt(2 Jx) exp(i psi_x)``, ``b = y - i py``; the linear
  rotation of ``xt.Henonmap`` advances ``psi`` by ``+omega`` per element.
* A thin kick ``dpx = Re G``, ``dpy = -Im G`` derives from the potential
  ``V = -Re sum_n c_n z^(n+1) / (n+1)!``, expanded as
  ``V = sum v_jklm a^j abar^k b^l bbar^m``.
* First-order resonance driving terms of the one-turn map,
  ``f_jklm = sum_w v_jklm^(w) exp(i[(j-k) phi_x,w + (l-m) phi_y,w]) /
  (1 - exp(i[(j-k) Omega_x + (l-m) Omega_y]))``, with ``phi_w`` the phase
  advance from the start of the turn to kick ``w`` and ``Omega`` the one-turn
  phase advance. At small amplitude the spectrum of ``a(n)`` holds a line at
  ``(j-k+1) Qx + (l-m) Qy`` of amplitude
  ``2 k |f_jklm| (2Jx)^((j+k-1)/2) (2Jy)^((l+m)/2)`` (from the ``abar``
  derivative of each monomial; checked against tracking in the tests). nafflib
  reports these lines at the opposite frequency. ``|f_jklm| = |f_kjml|``.

Features are computed on the unmodulated map (eps enters as its own feature).
The amplitude detuning is fitted on NAFF tunes of small-amplitude orbits
tracked with the NumPy oracle.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd

from henonda.lattice import build_oracle, linear_tunes
from henonda.oracle import HenonOp, KickOp

RDT_ORDERS = (3, 4, 5)
RES_ORDERS = tuple(range(3, 11))


# ---------------------------------------------------------------- resonances
def _resonance_lines(max_order: int):
    """(m, n, order) with m >= 0, one of each +-(m, n) pair, 1 <= |m|+|n| <= max_order."""
    out = []
    for order in range(1, max_order + 1):
        for m in range(0, order + 1):
            n = order - m
            for sn in ((1, -1) if n else (1,)):
                if m == 0 and sn == -1:
                    continue
                out.append((m, sn * n, order))
    return out


def resonance_distance_by_order(qx, qy, orders=RES_ORDERS) -> dict[int, np.ndarray]:
    """Euclidean distance in the tune plane to the nearest resonance
    ``m qx + n qy = p`` of each order ``|m| + |n|``."""
    qx = np.asarray(qx, dtype=float)
    qy = np.asarray(qy, dtype=float)
    out = {o: np.full(qx.shape, np.inf) for o in orders}
    for m, n, order in _resonance_lines(max(orders)):
        if order not in out:
            continue
        v = m * qx + n * qy
        d = np.abs(v - np.round(v)) / math.hypot(m, n)
        out[order] = np.minimum(out[order], d)
    return out


def nearest_resonance(qx, qy, max_order: int = 10):
    """Distance to the nearest resonance of order <= max_order, and its order."""
    qx = np.asarray(qx, dtype=float)
    qy = np.asarray(qy, dtype=float)
    best = np.full(qx.shape, np.inf)
    best_order = np.zeros(qx.shape, dtype=np.int64)
    for m, n, order in _resonance_lines(max_order):
        v = m * qx + n * qy
        d = np.abs(v - np.round(v)) / math.hypot(m, n)
        better = d < best
        best = np.where(better, d, best)
        best_order = np.where(better, order, best_order)
    bad = ~(np.isfinite(qx) & np.isfinite(qy))
    return np.where(bad, np.nan, best), np.where(bad, 0, best_order)


# ---------------------------------------------------------------- RDTs
def rdt_keys(orders=RDT_ORDERS):
    """One (j, k, l, m) per conjugate pair {(j,k,l,m), (k,j,m,l)}; |f| is equal
    within a pair. Detuning terms (j = k and l = m) are excluded."""
    keys = []
    for p in orders:
        for key in itertools.product(range(p + 1), repeat=4):
            j, k, l, m = key
            if sum(key) == p and key > (k, j, m, l):
                keys.append(key)
    return keys


def _potential_coeffs(c: np.ndarray, orders=RDT_ORDERS) -> dict:
    """v_jklm of V = -Re sum_n c_n z^(n+1)/(n+1)! for total degree q in `orders`."""
    out = {}
    for q in orders:
        n = q - 1
        if n >= len(c) or c[n] == 0:
            continue
        cn = complex(c[n])
        for j, k, l, m in itertools.product(range(q + 1), repeat=4):
            if j + k + l + m != q:
                continue
            ph = 1j ** (l + m)
            val = -0.5 * (cn * ph + np.conj(cn) * np.conj(ph))
            val /= math.factorial(j) * math.factorial(k) * math.factorial(l) * math.factorial(m)
            val /= 2.0**q
            out[(j, k, l, m)] = out.get((j, k, l, m), 0.0) + val
    return out


def kicks_with_phases(specs):
    """[(KickOp, phi_x, phi_y)] and the one-turn phase advances, without modulation."""
    orc = build_oracle([{**s, "eps": 0.0} if s["kind"] == "henon" else s for s in specs], None,
                       np.inf)
    phx = phy = 0.0
    kicks = []
    for op in orc.ops:
        if isinstance(op, HenonOp):
            kicks.append((op._kick, phx, phy))
            phx += op.omega0_x
            phy += op.omega0_y
        else:
            kicks.append((op, phx, phy))
    return kicks, phx, phy


def first_order_rdts(specs, keys=None) -> dict:
    """Complex f_jklm of the one-turn map (see module docstring)."""
    keys = rdt_keys() if keys is None else keys
    kicks, wx, wy = kicks_with_phases(specs)
    lin = [k for k, _, _ in kicks if isinstance(k, KickOp) and len(k.c) > 1 and k.c[1] != 0]
    if lin:
        # linear terms of a kick (e.g. the beam-beam surrogate) shift the tunes:
        # use the one-turn tunes in the denominators
        qx, qy = linear_tunes(specs)
        wx, wy = 2 * np.pi * qx, 2 * np.pi * qy
    out = {key: 0j for key in keys}
    for kick, phx, phy in kicks:
        for key, v in _potential_coeffs(kick.c).items():
            if key in out:
                j, k, l, m = key
                out[key] += v * np.exp(1j * ((j - k) * phx + (l - m) * phy))
    for key in keys:
        j, k, l, m = key
        out[key] /= 1 - np.exp(1j * ((j - k) * wx + (l - m) * wy))
    return out


def rdt_line(key, qx, qy):
    """Frequency of the line driven by f_jklm in the spectrum of a = x - i px."""
    j, k, l, m = key
    return (j - k + 1) * qx + (l - m) * qy


def rdt_line_amplitude(key, f, jx2, jy2) -> float:
    """Predicted spectral amplitude in a(n) for 2Jx = jx2, 2Jy = jy2."""
    j, k, l, m = key
    return 2 * k * abs(f) * jx2 ** ((j + k - 1) / 2) * jy2 ** ((l + m) / 2)


# ---------------------------------------------------------------- tunes, detuning
def naff_tunes(x, px, y, py) -> tuple[np.ndarray, np.ndarray]:
    """Tunes of a = x - i px and b = y - i py (per particle, rows = particles), in [0, 1)."""
    import nafflib

    qx = np.array([nafflib.tune(xx, -pp, window_order=2) for xx, pp in zip(x, px)])
    qy = np.array([nafflib.tune(yy, -pp, window_order=2) for yy, pp in zip(y, py)])
    return np.mod(qx, 1.0), np.mod(qy, 1.0)


def _fold(q, ref):
    """Bring tunes in [0, 1) to the branch closest to `ref` (q or 1 - q)."""
    alt = 1.0 - q
    return np.where(np.abs(q - ref) <= np.abs(alt - ref), q, alt)


def fit_detuning(specs, amplitudes=(0.01, 0.02, 0.03), n_turns: int = 2048):
    """Fit Q(J) = Q0 + A J on NAFF tunes of small orbits (unmodulated map).

    Orbits start at (r cos a, 0, r sin a, 0) for a in {0+, pi/4, pi/2-} so both
    actions vary. Returns Q0 (2,), A (2, 2) with A[i, j] = dQ_i / dJ_j, and
    the RMS fit residual.
    """
    orc = build_oracle([{**s, "eps": 0.0} if s["kind"] == "henon" else s for s in specs], None,
                       np.inf)
    angles = np.array([0.05, np.pi / 4, np.pi / 2 - 0.05])
    rr, aa = np.meshgrid(np.asarray(amplitudes, float), angles)
    x0, y0 = (rr * np.cos(aa)).ravel(), (rr * np.sin(aa)).ravel()
    z0 = np.array([x0, 0 * x0, y0, 0 * y0])
    _, lost, rec = orc.track(z0, n_turns, record_every=1)
    good = lost < 0
    if good.sum() < 3:
        return np.full(2, np.nan), np.full((2, 2), np.nan), np.nan
    x, px, y, py = (rec[:, i, good].T for i in range(4))
    qx, qy = naff_tunes(x, px, y, py)
    q0x, q0y = linear_tunes(specs)
    qx, qy = _fold(qx, q0x), _fold(qy, q0y)
    jx = 0.5 * np.mean(x**2 + px**2, axis=1)
    jy = 0.5 * np.mean(y**2 + py**2, axis=1)
    design = np.column_stack([np.ones_like(jx), jx, jy])
    coef_x, *_ = np.linalg.lstsq(design, qx, rcond=None)
    coef_y, *_ = np.linalg.lstsq(design, qy, rcond=None)
    resid = np.concatenate([design @ coef_x - qx, design @ coef_y - qy])
    q0 = np.array([coef_x[0], coef_y[0]])
    amat = np.array([[coef_x[1], coef_x[2]], [coef_y[1], coef_y[2]]])
    return q0, amat, float(np.sqrt(np.mean(resid**2))) if len(resid) else np.nan


# ---------------------------------------------------------------- feature table
def rdt_column(key) -> str:
    return "mf_rdt_" + "".join(str(v) for v in key)


def map_features(specs, eps: float) -> dict:
    """One row of map features for a lattice (element specs of one pair)."""
    qx, qy = linear_tunes(specs)
    row = {"mf_qx": qx, "mf_qy": qy, "mf_eps": float(eps)}
    for order, d in resonance_distance_by_order(qx, qy).items():
        row[f"mf_res_dist_{order}"] = float(d)
    q0, amat, resid = fit_detuning(specs)
    row.update({
        "mf_detune_q0x": q0[0], "mf_detune_q0y": q0[1],
        "mf_detune_axx": amat[0, 0], "mf_detune_axy": amat[0, 1],
        "mf_detune_ayx": amat[1, 0], "mf_detune_ayy": amat[1, 1],
        "mf_detune_resid": resid,
    })
    for key, f in first_order_rdts(specs).items():
        row[rdt_column(key)] = float(abs(f))
    return row


def map_features_for_pairs(cfg, pairs: pd.DataFrame) -> pd.DataFrame:
    import logging

    from henonda.lattice import element_specs
    from henonda.progress import Progress

    prog = Progress("map features", len(pairs), unit="pairs", logger=logging.getLogger(__name__))
    rows = []
    for k, (_, r) in enumerate(pairs.iterrows()):
        rows.append({"pair_id": r.pair_id, **map_features(element_specs(cfg, r), r.eps)})
        prog.update(k + 1)
    return pd.DataFrame(rows)
