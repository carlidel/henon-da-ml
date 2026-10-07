"""NumPy reference of the modulated Hénon map and its tangent map.

A lattice is a list of thin operations applied in order once per turn, in
normalised coordinates z = (x, px, y, py) on momentum:

* :class:`HenonOp` -- ``xt.Henonmap``: kick, then rotation by the (possibly
  modulated) linear frequencies of the current turn;
* :class:`KickOp` -- a thin polynomial kick, used for ``xt.Multipole``.

Every kick is written as ``dpx = Re G(z)``, ``dpy = -Im G(z)`` with
``G(z) = sum_n c_n z^n / n!``, ``z = x + i y``. For ``xt.Henonmap`` the
coefficients are its real ``multipole_coeffs`` (``c_n = k_n``, n >= 2); for
``xt.Multipole`` they are ``c_n = -(knl_n + i ksl_n)`` (see docs/xtrack_api.md).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from henonda.modulation import ModulationSpectrum


def _poly(c: np.ndarray, z: np.ndarray, deriv: bool = False) -> np.ndarray:
    """sum_n c_n z^n / n! (or its derivative) by Horner's rule."""
    coeffs = [c[n] / math.factorial(n) for n in range(len(c))]
    if deriv:
        coeffs = [n * coeffs[n] for n in range(1, len(coeffs))]
    out = np.zeros_like(z, dtype=np.complex128)
    for cc in reversed(coeffs):
        out = out * z + cc
    return out


@dataclass
class KickOp:
    """Thin kick dpx = Re G, dpy = -Im G with complex coefficients c_n (index = n)."""

    c: np.ndarray

    @classmethod
    def from_multipole(cls, knl, ksl=None) -> KickOp:
        knl = np.asarray(knl, dtype=float)
        ksl = np.zeros_like(knl) if ksl is None else np.asarray(ksl, dtype=float)
        n = max(len(knl), len(ksl))
        kn = np.zeros(n)
        ks = np.zeros(n)
        kn[: len(knl)] = knl
        ks[: len(ksl)] = ksl
        return cls(-(kn + 1j * ks))

    def kick(self, x, y):
        g = _poly(self.c, x + 1j * y)
        return g.real, -g.imag

    def jacobian_terms(self, x, y):
        """a, b of G'(z) = a + i b; the kick Jacobian is [[a, -b], [-b, -a]]."""
        gp = _poly(self.c, x + 1j * y, deriv=True)
        return gp.real, gp.imag


@dataclass
class HenonOp:
    """``xt.Henonmap`` with ``norm=True``: kick by real k_n, then rotation."""

    omega0_x: float
    omega0_y: float
    multipole_coeffs: list[float]
    eps: float = 0.0
    spectrum: ModulationSpectrum | None = None
    start_turn: int = 0
    _kick: KickOp = field(init=False, repr=False)

    def __post_init__(self):
        c = np.zeros(len(self.multipole_coeffs) + 2, dtype=np.complex128)
        c[2:] = self.multipole_coeffs
        self._kick = KickOp(c)

    @property
    def modulated(self) -> bool:
        return self.spectrum is not None and self.eps != 0

    def omegas(self, turn):
        """(omega_x, omega_y) used at ``turn`` (array of turns)."""
        turn = np.asarray(turn)
        if not self.modulated:
            return (np.full(turn.shape, self.omega0_x), np.full(turn.shape, self.omega0_y))
        rip = self.spectrum.ripple(turn - self.start_turn)
        return self.omega0_x * (1 + self.eps * rip), self.omega0_y * (1 + self.eps * rip)

    def trig(self, turn):
        wx, wy = self.omegas(turn)
        return np.cos(wx), np.sin(wx), np.cos(wy), np.sin(wy)


class Oracle:
    """Tracks z = (x, px, y, py), shape (4, N), through a list of ops per turn."""

    def __init__(self, ops, loss_radius: float = np.inf):
        self.ops = list(ops)
        self.loss_radius = loss_radius

    def _apply(self, op, z, turn, jac=None):
        x, px, y, py = z
        if isinstance(op, HenonOp):
            fx, fy = op._kick.kick(x, y)
            if jac is not None:
                jac = _kick_jac(op._kick, x, y) @ jac
            cx, sx, cy, sy = op.trig(np.broadcast_to(turn, x.shape))
            pxk, pyk = px + fx, py + fy
            z = np.array([cx * x + sx * pxk, -sx * x + cx * pxk, cy * y + sy * pyk, -sy * y + cy * pyk])
            if jac is not None:
                rot = np.zeros(x.shape + (4, 4))
                rot[:, 0, 0], rot[:, 0, 1], rot[:, 1, 0], rot[:, 1, 1] = cx, sx, -sx, cx
                rot[:, 2, 2], rot[:, 2, 3], rot[:, 3, 2], rot[:, 3, 3] = cy, sy, -sy, cy
                jac = rot @ jac
            return z, jac
        if isinstance(op, KickOp):
            fx, fy = op.kick(x, y)
            if jac is not None:
                jac = _kick_jac(op, x, y) @ jac
            return np.array([x, px + fx, y, py + fy]), jac
        raise TypeError(type(op))

    def one_turn(self, z, turn, jac=None):
        for op in self.ops:
            z, jac = self._apply(op, z, turn, jac)
        return z, jac

    def track(self, z0, n_turns: int, start_turn: int = 0, record_every: int | None = None):
        """Track; returns final z (NaN once lost), loss turn per particle (-1 if
        alive; the at_turn xtrack reports) and the recorded turns if asked.

        A particle is lost at the end of turn t (``at_turn = t``, counting from
        0) when |x| or |y| exceeds ``loss_radius``, as ``xt.LimitRect`` at the
        end of the line.
        """
        z = np.array(z0, dtype=float).reshape(4, -1).copy()
        lost = np.full(z.shape[1], -1, dtype=np.int64)
        rec = []
        for t in range(start_turn, start_turn + n_turns):
            if record_every and (t - start_turn) % record_every == 0:
                rec.append(z.copy())
            alive = lost < 0
            if not alive.any():
                break
            with np.errstate(over="ignore", invalid="ignore"):
                zn, _ = self.one_turn(z[:, alive], t)
            z[:, alive] = zn
            out = alive.copy()
            # as xt.LimitRect: alive iff -r <= x <= r and -r <= y <= r (NaN is lost)
            out[alive] = ~((np.abs(zn[0]) <= self.loss_radius) & (np.abs(zn[2]) <= self.loss_radius))
            lost[out] = t
            z[:, out] = np.nan
        return (z, lost, np.array(rec)) if record_every else (z, lost)

    def track_tangent(self, z0, n_turns: int, start_turn: int = 0):
        """Final z and the product Jacobian dz_n/dz_0, shape (N, 4, 4)."""
        z = np.array(z0, dtype=float).reshape(4, -1).copy()
        jac = np.broadcast_to(np.eye(4), (z.shape[1], 4, 4)).copy()
        for t in range(start_turn, start_turn + n_turns):
            z, jac = self.one_turn(z, t, jac)
        return z, jac

    def fli(self, z0, sample_turns, v0=None, start_turn: int = 0):
        """FLI(n) = log |J_n v0| for unit v0 (default (1, 0, 0, 0)), at each sample turn."""
        z = np.array(z0, dtype=float).reshape(4, -1).copy()
        n = z.shape[1]
        v = np.tile(np.array([1.0, 0, 0, 0]) if v0 is None else np.asarray(v0, float), (n, 1))
        v = v / np.linalg.norm(v, axis=1, keepdims=True)
        logs = np.zeros(n)
        out = []
        sample_turns = sorted(sample_turns)
        t = start_turn
        for st in sample_turns:
            while t < start_turn + st:
                z, jac = self.one_turn(z, t, np.broadcast_to(np.eye(4), (n, 4, 4)).copy())
                v = np.einsum("nij,nj->ni", jac, v)
                norm = np.linalg.norm(v, axis=1)
                logs += np.log(norm)
                v = v / norm[:, None]
                t += 1
            out.append(logs.copy())
        return np.array(out)


def _kick_jac(kick: KickOp, x, y):
    a, b = kick.jacobian_terms(x, y)
    jac = np.broadcast_to(np.eye(4), x.shape + (4, 4)).copy()
    jac[:, 1, 0], jac[:, 1, 2] = a, -b
    jac[:, 3, 0], jac[:, 3, 2] = -b, -a
    return jac
