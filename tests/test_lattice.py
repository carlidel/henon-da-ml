import math

import numpy as np
import pytest

from henonda.config import load_config, preset_path
from henonda.design import build_pairs
from henonda.lattice import (
    build_line,
    build_oracle,
    element_specs,
    linear_tunes,
    long_range_bb_multipole,
    spectrum_from_config,
)
from henonda.oracle import KickOp


@pytest.fixture(scope="module")
def cfg():
    return load_config(preset_path("smoke"))


@pytest.fixture(scope="module")
def spectrum(cfg):
    return spectrum_from_config(cfg)


@pytest.fixture(scope="module")
def pairs(cfg):
    return build_pairs(cfg)


def _row(pairs, **changes):
    row = pairs.iloc[0].to_dict()
    row.update(changes)
    return row


def _b_row(pairs, m, eps):
    gen = np.random.default_rng(m)
    return _row(pairs, family="B", n_elements=m, eps=eps, qx=0.21, qy=0.27,
                sextupole=list(2 * gen.uniform(0.5, 1.5, m) / math.sqrt(m)),
                octupole_mu=list(gen.uniform(-0.5, 0.5, m) / math.sqrt(m)),
                phase_frac_x=list(gen.dirichlet(np.ones(m))),
                phase_frac_y=list(gen.dirichlet(np.ones(m))), config_code=2_000_123)


def _cases(pairs):
    return {
        "A_eps0": _row(pairs, eps=0.0),
        "A_eps64": _row(pairs, eps=64.0),
        "B4_eps8": _b_row(pairs, 4, 8.0),
        "B8_eps64": _b_row(pairs, 8, 64.0),
        "A_bb": pairs[pairs.ood_family == "new_element"].iloc[0].to_dict(),
    }


@pytest.mark.parametrize("case", ["A_eps0", "A_eps64", "B4_eps8", "B8_eps64", "A_bb"])
def test_xtrack_matches_oracle_past_L(cfg, spectrum, pairs, case):
    """1e3 turns from at_turn = L - 400 (the tables wrap mid-run): agreement to 1e-13."""
    import xtrack as xt

    specs = element_specs(cfg, _cases(pairs)[case])
    line = build_line(specs, spectrum, loss_radius=cfg.grid.loss_radius)
    orc = build_oracle(specs, spectrum, cfg.grid.loss_radius)
    r = np.linspace(0.02, 0.12, 6)
    a = np.pi / 5
    x0, y0 = r * np.cos(a), r * np.sin(a)
    start = spectrum.period - 400
    p = xt.Particles(x=x0, y=y0, at_turn=start)
    line.track(p, num_turns=1000)
    p.sort(interleave_lost_particles=True)
    z, lost = orc.track(np.array([x0, 0 * x0, y0, 0 * y0]), 1000, start_turn=start)
    alive = lost < 0
    assert alive.all() and (p.state > 0).all()
    assert (p.at_turn == start + 1000).all()
    got = np.array([p.x, p.px, p.y, p.py])
    np.testing.assert_allclose(got, z, rtol=0, atol=1e-13)


def test_loss_turn_matches_oracle(cfg, spectrum, pairs):
    import xtrack as xt

    specs = element_specs(cfg, _cases(pairs)["B4_eps8"])
    line = build_line(specs, spectrum, loss_radius=cfg.grid.loss_radius)
    orc = build_oracle(specs, spectrum, cfg.grid.loss_radius)
    r = np.linspace(0.05, 1.0, 13)
    p = xt.Particles(x=r, y=0.5 * r)
    line.track(p, num_turns=300)
    p.sort(interleave_lost_particles=True)
    _, lost = orc.track(np.array([r, 0 * r, 0.5 * r, 0 * r]), 300)
    xt_lost = np.where(p.state > 0, -1, p.at_turn)
    assert (lost >= 0).any() and (lost < 0).any()
    np.testing.assert_array_equal(xt_lost, lost)


def test_multipole_sign_against_analytic_kick(cfg, pairs):
    """xt.Multipole errors and Henonmap kicks equal the analytic polynomials."""
    import xtrack as xt

    specs = element_specs(cfg, _row(pairs, eps=0.0))
    err = specs[1]
    x, y = np.array([0.31, -0.2]), np.array([0.17, 0.4])
    line = build_line([err], None, loss_radius=None)
    p = xt.Particles(x=x, y=y)
    line.track(p)
    a3, a4, b5 = err["ksl"][2], err["ksl"][3], err["knl"][4]
    z = x + 1j * y
    # MAD: dpx - i dpy... written out: dpx = -Re[(b5) z^4/4! + i a3 z^2/2 + i a4 z^3/6]
    g = b5 * z**4 / 24 + 1j * a3 * z**2 / 2 + 1j * a4 * z**3 / 6
    np.testing.assert_allclose(p.px, -g.real, rtol=1e-14)
    np.testing.assert_allclose(p.py, g.imag, rtol=1e-14)
    # Henon map with omega = 0: dpx = x^2 - y^2 + mu (x^3 - 3 x y^2), dpy = -2xy + mu (y^3 - 3x^2 y)
    mu = 0.37
    line = build_line([{"kind": "henon", "omega0_x": 0.0, "omega0_y": 0.0,
                        "coeffs": [2.0, 6 * mu], "eps": 0.0}], None, loss_radius=None)
    p = xt.Particles(x=x, y=y)
    line.track(p)
    np.testing.assert_allclose(p.px, x * x - y * y + mu * (x**3 - 3 * x * y * y), rtol=1e-14)
    np.testing.assert_allclose(p.py, -2 * x * y + mu * (y**3 - 3 * x * x * y), rtol=1e-14)


def test_bb_surrogate_is_truncated_long_range_kick():
    dq, d, order = 0.006, 2.0, 8
    knl, ksl = long_range_bb_multipole(dq, d, order)
    kk = 4 * math.pi * d * d * dq
    x, y = np.array([0.1, -0.05, 0.02]), np.array([0.03, 0.08, -0.1])
    fx, fy = KickOp.from_multipole(knl, ksl).kick(x, y)
    z = x + 1j * y
    exact = kk / (d - z) - kk / d  # attractive kick minus the dipole
    np.testing.assert_allclose(fx, exact.real, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(fy, -exact.imag, rtol=1e-8, atol=1e-12)
    # linear tune shifts -dq (x) and +dq (y) to first order
    specs = [{"kind": "henon", "omega0_x": 2 * math.pi * 0.21, "omega0_y": 2 * math.pi * 0.27,
              "coeffs": [0.0, 0.0], "eps": 0.0},
             {"kind": "multipole", "knl": knl, "ksl": ksl}]
    qx, qy = linear_tunes(specs)
    assert qx - 0.21 == pytest.approx(-dq, rel=0.05)
    assert qy - 0.27 == pytest.approx(dq, rel=0.05)


@pytest.mark.parametrize("m", [2, 4, 8])
def test_chain_linear_tunes(cfg, pairs, m):
    """A chain of M rotations with Dirichlet phase fractions has tunes (Qx, Qy)."""
    specs = element_specs(cfg, _b_row(pairs, m, 0.0))
    qx, qy = linear_tunes(specs)
    assert qx == pytest.approx(0.21, abs=1e-13) and qy == pytest.approx(0.27, abs=1e-13)


def test_chain_tunes_tracked(cfg, spectrum, pairs):
    """Tracked tunes of a tiny orbit in an 8-element chain (no modulation)."""
    import nafflib
    import xtrack as xt

    specs = element_specs(cfg, _b_row(pairs, 8, 0.0))
    from henonda.lattice import xt_elements
    elements, names = xt_elements(specs, spectrum, None)
    mon = xt.ParticlesMonitor(start_at_turn=0, stop_at_turn=2048, num_particles=1)
    line = xt.Line(elements=[mon] + elements, element_names=["mon"] + names)
    line.build_tracker(use_prebuilt_kernels=False)
    p = xt.Particles(x=[1e-5], y=[1e-5])
    line.track(p, num_turns=2048)
    qx = nafflib.tune(mon.x[0] - 1j * mon.px[0], window_order=2)
    qy = nafflib.tune(mon.y[0] - 1j * mon.py[0], window_order=2)
    assert abs(qx) == pytest.approx(0.21, abs=1e-6)
    assert abs(qy) == pytest.approx(0.27, abs=1e-6)


def test_errors_are_seeded(cfg, pairs):
    a = element_specs(cfg, _row(pairs, seed_index=0))
    b = element_specs(cfg, _row(pairs, seed_index=0))
    c = element_specs(cfg, _row(pairs, seed_index=1))
    assert a[1]["ksl"] == b[1]["ksl"] and a[1]["ksl"] != c[1]["ksl"]
