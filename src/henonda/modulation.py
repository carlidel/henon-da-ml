"""Tune-modulation tables (GST 1998 form) with exactly periodic frequencies.

    omega(n) = omega0 * (1 + eps * sum_k eps_k cos(Omega_k n))

xtrack takes per-turn sin/cos tables of length L that repeat with period L.
Each Omega_k is rounded to the nearest 2 pi m_k / L so that the tables are
exactly periodic; the rounding error is logged and returned. The cosines are
evaluated as cos(2 pi ((m_k n) mod L) / L) with integer arithmetic, so
entry n is accurate to round-off for every n.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModulationSpectrum:
    eps_k: tuple[float, ...]
    omega_k: tuple[float, ...]  # as given, rad/turn
    period: int  # L, turns
    m_k: tuple[int, ...] = field(init=False)
    omega_k_rounded: tuple[float, ...] = field(init=False)

    def __post_init__(self):
        if len(self.eps_k) != len(self.omega_k) or not self.eps_k:
            raise ValueError("eps_k and Omega_k must be non-empty and of equal length")
        if self.period < 1:
            raise ValueError("period must be positive")
        m_k = tuple(int(round(om * self.period / (2 * math.pi))) for om in self.omega_k)
        object.__setattr__(self, "m_k", m_k)
        object.__setattr__(
            self, "omega_k_rounded", tuple(2 * math.pi * m / self.period for m in m_k)
        )

    @classmethod
    def from_spec(cls, spec: dict) -> ModulationSpectrum:
        """From :func:`henonda.config.load_modulation_file` output."""
        out = cls(tuple(spec["eps_k"]), tuple(spec["Omega_k"]), int(spec["table_length_turns"]))
        out.log_rounding()
        return out

    def rounding_report(self) -> dict:
        abs_err = [r - o for r, o in zip(self.omega_k_rounded, self.omega_k)]
        rel_err = [a / o if o else 0.0 for a, o in zip(abs_err, self.omega_k)]
        return {
            "period_turns": self.period,
            "m_k": list(self.m_k),
            "Omega_k": list(self.omega_k),
            "Omega_k_rounded": list(self.omega_k_rounded),
            "abs_error": abs_err,
            "rel_error": rel_err,
            "max_abs_error": max(abs(a) for a in abs_err),
            "max_rel_error": max(abs(r) for r in rel_err),
        }

    def log_rounding(self) -> dict:
        rep = self.rounding_report()
        for k, (o, r, m, e) in enumerate(
            zip(self.omega_k, self.omega_k_rounded, self.m_k, rep["rel_error"])
        ):
            log.info(
                "Omega_%d = %.15g -> 2 pi %d / %d = %.15g (relative error %.3e)",
                k + 1, o, m, self.period, r, e,
            )
        return rep

    def ripple(self, turns=None) -> np.ndarray:
        """sum_k eps_k cos(Omega_k_rounded n) for ``turns`` (default 0..L-1)."""
        n = np.arange(self.period, dtype=np.int64) if turns is None else np.asarray(turns)
        n = np.mod(n.astype(np.int64), self.period)
        out = np.zeros(n.shape, dtype=np.float64)
        for e, m in zip(self.eps_k, self.m_k):
            phase = np.mod(n * m, self.period)  # exact integers (m * L < 2^63)
            out += e * np.cos((2 * np.pi / self.period) * phase)
        return out

    def omega(self, omega0: float, eps: float, turns=None) -> np.ndarray:
        """Per-turn angular frequency omega0 (1 + eps ripple(n))."""
        return omega0 * (1.0 + eps * self.ripple(turns))


def henon_tables(
    spectrum: ModulationSpectrum, omega0_x: float, omega0_y: float, eps: float, ripple=None
) -> dict:
    """Keyword arguments for ``xt.Henonmap`` (four sin/cos tables of length L)."""
    import xtrack as xt

    rip = spectrum.ripple() if ripple is None else ripple
    return xt.Henonmap.modulation_arrays(omega0_x * (1 + eps * rip), omega0_y * (1 + eps * rip))
