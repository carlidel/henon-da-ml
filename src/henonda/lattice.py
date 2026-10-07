"""Lattice builders for families A and B, error multipoles, beam-beam surrogate and loss boundary.

A pair (one row of ``pairs.parquet``) is turned into a list of element
descriptions (:func:`element_specs`), from which both the xtrack line
(:func:`build_line`) and the NumPy oracle (:func:`build_oracle`) are built,
so the two always describe the same lattice.

Line layout, in normalised coordinates (``norm=True``):

* family A: ``[monitor?] Henonmap, Multipole(errors), [Multipole(beam-beam)], LimitRect``
* family B: ``[monitor?] H_1, E_1, H_2, E_2, ..., H_M, E_M, LimitRect``

Henonmap coefficients are ``[k2, k3] = [s_i, 6 mu_i]`` (A: ``s = 2``). Each
element ``i`` of a chain rotates by ``frac_i * 2 pi Q`` and, when modulated,
owns tables with the same relative modulation ``(1 + eps ripple(n))``.
"""

from __future__ import annotations

import math

import numpy as np

from henonda import kernel_cache
from henonda.config import StudyConfig
from henonda.design import error_rng
from henonda.modulation import ModulationSpectrum
from henonda.oracle import HenonOp, KickOp, Oracle


kernel_cache.enable()


def make_context(name: str = "cpu", omp_threads: int = 1):
    import xobjects as xo

    if name == "cpu":
        return xo.ContextCpu(omp_num_threads=omp_threads) if omp_threads > 1 else xo.ContextCpu()
    if name == "cupy":
        return xo.ContextCupy()
    raise ValueError(f"unknown context {name!r}")


def spectrum_from_config(cfg: StudyConfig) -> ModulationSpectrum:
    return ModulationSpectrum.from_spec(cfg.modulation_spec())


def error_multipole(gen: np.random.Generator, sigma: float):
    """(knl, ksl) of the thin error kick: skew sextupole, skew octupole, normal decapole."""
    a_s3, a_s4, b_5 = sigma * gen.standard_normal(3)
    knl = [0.0, 0.0, 0.0, 0.0, float(b_5)]
    ksl = [0.0, 0.0, float(a_s3), float(a_s4), 0.0]
    return knl, ksl


def long_range_bb_multipole(tune_shift: float, separation: float, max_order: int):
    """Surrogate long-range beam-beam kick as ``xt.Multipole`` strengths.

    The field of a round beam at horizontal separation ``d`` (normalised
    units) far from its core (``|z - d| >> sigma``) pulls a particle towards it:
    ``dpx - i dpy = K / (d - z) = sum_n K z^n / d^(n+1)``. The dipole (n = 0,
    a closed-orbit offset assumed corrected) is dropped and the series is
    truncated at ``max_order``. The quadrupole term gives the linear tune
    shifts ``dQx = -K / (4 pi d^2)`` and ``dQy = +K / (4 pi d^2)``, so
    ``K = 4 pi d^2 tune_shift``. With ``dpx = Re G``, ``dpy = -Im G`` and
    ``G = sum c_n z^n / n!`` we have ``c_n = n! K / d^(n+1)``, i.e.
    ``knl_n = -n! K / d^(n+1)`` (docs/xtrack_api.md). Head-on effects are ignored.
    """
    d = float(separation)
    kk = 4 * math.pi * d * d * float(tune_shift)
    knl = [0.0] + [-math.factorial(n) * kk / d ** (n + 1) for n in range(1, max_order + 1)]
    return knl, [0.0] * len(knl)


def element_specs(cfg: StudyConfig, row) -> list[dict]:
    """Element descriptions of one pair (a ``pairs.parquet`` row or dict)."""
    get = row.__getitem__
    gen = error_rng(cfg, int(get("config_code")), int(get("seed_index")))
    qx, qy, eps = float(get("qx")), float(get("qy")), float(get("eps"))
    sext = list(get("sextupole"))
    mus = list(get("octupole_mu"))
    fx = list(get("phase_frac_x"))
    fy = list(get("phase_frac_y"))
    specs = []
    for ii in range(int(get("n_elements"))):
        specs.append({
            "kind": "henon",
            "omega0_x": 2 * math.pi * qx * fx[ii],
            "omega0_y": 2 * math.pi * qy * fy[ii],
            "coeffs": [float(sext[ii]), 6.0 * float(mus[ii])],
            "eps": eps,
        })
        knl, ksl = error_multipole(gen, cfg.space.error_sigma_rel * abs(sext[ii]))
        specs.append({"kind": "multipole", "knl": knl, "ksl": ksl, "name": f"err{ii}"})
    if float(get("bb_tune_shift")) > 0:
        knl, ksl = long_range_bb_multipole(
            get("bb_tune_shift"), get("bb_separation"), cfg.ood.bb_max_order
        )
        specs.append({"kind": "multipole", "knl": knl, "ksl": ksl, "name": "bb_lr"})
    return specs


def build_oracle(specs, spectrum: ModulationSpectrum | None, loss_radius: float) -> Oracle:
    ops = []
    for sp in specs:
        if sp["kind"] == "henon":
            ops.append(HenonOp(sp["omega0_x"], sp["omega0_y"], sp["coeffs"], eps=sp["eps"],
                               spectrum=spectrum))
        else:
            ops.append(KickOp.from_multipole(sp["knl"], sp["ksl"]))
    return Oracle(ops, loss_radius=loss_radius)


def xt_elements(specs, spectrum: ModulationSpectrum | None, loss_radius: float | None,
                context=None) -> tuple[list, list[str]]:
    """xtrack elements and names; modulated Henon maps get their own tables."""
    import xtrack as xt

    elements, names = [], []
    ripple = None
    for ii, sp in enumerate(specs):
        if sp["kind"] == "henon":
            kw = {}
            if sp["eps"] != 0 and spectrum is not None:
                if ripple is None:
                    ripple = spectrum.ripple()
                kw = xt.Henonmap.modulation_arrays(
                    sp["omega0_x"] * (1 + sp["eps"] * ripple),
                    sp["omega0_y"] * (1 + sp["eps"] * ripple),
                )
                kw["modulation_start_turn"] = 0
            elements.append(xt.Henonmap(omega_x=sp["omega0_x"], omega_y=sp["omega0_y"],
                                        multipole_coeffs=sp["coeffs"], norm=True,
                                        _context=context, **kw))
            names.append(f"henon{ii // 2}" if len(specs) > 1 else "henon")
        else:
            elements.append(xt.Multipole(knl=sp["knl"], ksl=sp["ksl"], _context=context))
            names.append(sp.get("name", f"mult{ii}"))
    if loss_radius is not None:
        r = float(loss_radius)
        elements.append(xt.LimitRect(min_x=-r, max_x=r, min_y=-r, max_y=r, _context=context))
        names.append("loss")
    return elements, names


def build_line(specs, spectrum: ModulationSpectrum | None, context=None,
               loss_radius: float | None = 100.0, prepend=()):
    """xt.Line with a tracker. ``prepend`` elements (e.g. a tune monitor or a
    ParticlesMonitor) go first, as ``xtrack.chaos`` requires for in-line FMA."""
    import xtrack as xt

    elements, names = xt_elements(specs, spectrum, loss_radius, context)
    pre = list(prepend)
    line = xt.Line(elements=pre + elements,
                   element_names=[f"pre{ii}" for ii in range(len(pre))] + names)
    line.build_tracker(_context=context, use_prebuilt_kernels=False)
    return line


def linear_one_turn_matrix(specs) -> np.ndarray:
    """4x4 linear one-turn matrix at the origin, without modulation."""
    orc = build_oracle([{**s, "eps": 0.0} if s["kind"] == "henon" else s for s in specs], None,
                       np.inf)
    _, jac = orc.track_tangent(np.zeros((4, 1)), 1)
    return jac[0]


def linear_tunes(specs) -> tuple[float, float]:
    """Tunes of the linear one-turn map (fractional part in [0, 0.5])."""
    m = linear_one_turn_matrix(specs)
    qx = math.acos(np.clip(0.5 * np.trace(m[:2, :2]), -1, 1)) / (2 * math.pi)
    qy = math.acos(np.clip(0.5 * np.trace(m[2:, 2:]), -1, 1)) / (2 * math.pi)
    return qx, qy
