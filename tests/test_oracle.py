import logging
import math

import numpy as np
import pytest

from henonda.config import load_modulation_file
from henonda.modulation import ModulationSpectrum
from henonda.oracle import HenonOp, KickOp, Oracle

SPEC = load_modulation_file("configs/modulation_gst1998.yaml")


@pytest.fixture(scope="module")
def spectrum():
    return ModulationSpectrum.from_spec(SPEC)


def test_rounding_logged_and_small(spectrum, caplog):
    with caplog.at_level(logging.INFO, logger="henonda.modulation"):
        rep = spectrum.log_rounding()
    assert len([r for r in caplog.records if "relative error" in r.message]) == len(SPEC["eps_k"])
    L = SPEC["table_length_turns"]
    assert L == 1_000_000
    for om, omr, m in zip(spectrum.omega_k, spectrum.omega_k_rounded, spectrum.m_k):
        assert omr == pytest.approx(2 * math.pi * m / L, rel=1e-15)
        assert abs(omr - om) <= math.pi / L * (1 + 1e-12)
    assert rep["max_rel_error"] < 1e-3


@pytest.mark.parametrize("n", [0, 1, 2, 3, 868, 12_345, 999_999])
def test_table_matches_gst_formula(spectrum, n):
    """omega(n) = omega0 (1 + eps sum_k eps_k cos(Omega_k n)), by hand with math.cos."""
    omega0, eps = 2 * math.pi * 0.168, 32.0
    hand = omega0 * (1 + eps * sum(e * math.cos(om * n) for e, om in
                                   zip(spectrum.eps_k, spectrum.omega_k_rounded)))
    assert spectrum.omega(omega0, eps, [n])[0] == pytest.approx(hand, rel=1e-14, abs=1e-14)


def test_tables_periodic_past_L(spectrum):
    L = spectrum.period
    n = np.array([0, 1, 7, 868, L - 1])
    for k in (1, 2, 1000):
        np.testing.assert_array_equal(spectrum.ripple(n + k * L), spectrum.ripple(n))
    # negative turns wrap as in xtrack ((t - start) mod L)
    np.testing.assert_array_equal(spectrum.ripple(n - L), spectrum.ripple(n))


def test_rounded_vs_unrounded(spectrum):
    """Over a few turns the rounded spectrum equals the paper's to |dOmega| n."""
    n = np.arange(0, 2000)
    exact = sum(e * np.cos(om * n) for e, om in zip(spectrum.eps_k, spectrum.omega_k))
    bound = sum(e * abs(r - o) for e, o, r in
                zip(spectrum.eps_k, spectrum.omega_k, spectrum.omega_k_rounded)) * n + 1e-15
    assert np.all(np.abs(spectrum.ripple(n) - exact) <= bound)


def _hand_turn(x, px, y, py, wx, wy, mu, k2=2.0):
    # f_x = x^2 - y^2 + mu (x^3 - 3 x y^2), f_y = -2 x y + mu (y^3 - 3 x^2 y), for k = [2, 6 mu]
    k = k2 / 2
    fx = k * (x * x - y * y) + mu * (x**3 - 3 * x * y * y)
    fy = -2 * k * x * y + mu * (y**3 - 3 * x * x * y)
    pxk, pyk = px + fx, py + fy
    return (math.cos(wx) * x + math.sin(wx) * pxk, -math.sin(wx) * x + math.cos(wx) * pxk,
            math.cos(wy) * y + math.sin(wy) * pyk, -math.sin(wy) * y + math.cos(wy) * pyk)


@pytest.mark.parametrize("turn", [0, 5, 433, 999_999, 1_000_003])
def test_oracle_one_turn_by_hand(spectrum, turn):
    mu, eps, qx, qy = 0.3, 16.0, 0.168, 0.201
    op = HenonOp(2 * math.pi * qx, 2 * math.pi * qy, [2.0, 6 * mu], eps=eps, spectrum=spectrum)
    z0 = np.array([[0.11], [-0.02], [0.07], [0.03]])
    z1, _ = Oracle([op]).one_turn(z0, turn)
    rip = sum(e * math.cos(om * (turn % spectrum.period)) for e, om in
              zip(spectrum.eps_k, spectrum.omega_k_rounded))
    wx, wy = 2 * math.pi * qx * (1 + eps * rip), 2 * math.pi * qy * (1 + eps * rip)
    np.testing.assert_allclose(z1.ravel(), _hand_turn(*z0.ravel(), wx, wy, mu), rtol=1e-14, atol=1e-16)


def test_multipole_convention():
    """Matches xt.Multipole(knl=[0, 0, 1]) / (ksl=[0, 0, 1]) at (0.3, 0.2), docs/xtrack_api.md."""
    fx, fy = KickOp.from_multipole([0, 0, 1.0]).kick(np.array([0.3]), np.array([0.2]))
    assert (fx[0], fy[0]) == pytest.approx((-0.025, 0.06))
    fx, fy = KickOp.from_multipole([0, 0, 0], [0, 0, 1.0]).kick(np.array([0.3]), np.array([0.2]))
    assert (fx[0], fy[0]) == pytest.approx((0.06, 0.025))


def _lattice(spectrum):
    ops = [HenonOp(1.1, 1.3, [1.2, 0.5], eps=8, spectrum=spectrum),
           KickOp.from_multipole([0, 0, 0, 0, 0.1], [0, 0, 0.05, 0.02]),
           HenonOp(0.4, 0.2, [0.8, -0.3], eps=8, spectrum=spectrum)]
    return Oracle(ops)


def test_tangent_map_finite_difference(spectrum):
    orc = _lattice(spectrum)
    z0 = np.array([[0.1], [0.01], [0.08], [-0.02]])
    _, jac = orc.track_tangent(z0, 20, start_turn=999_990)
    h = 1e-7
    fd = np.zeros((4, 4))
    for j in range(4):
        dz = np.zeros((4, 1))
        dz[j] = h
        zp, _ = orc.track(z0 + dz, 20, start_turn=999_990)
        zm, _ = orc.track(z0 - dz, 20, start_turn=999_990)
        fd[:, j] = ((zp - zm) / (2 * h)).ravel()
    np.testing.assert_allclose(jac[0], fd, rtol=1e-6, atol=1e-7)


def test_tangent_map_symplectic(spectrum):
    orc = _lattice(spectrum)
    z0 = np.array([[0.1, 0.05], [0.0, 0.01], [0.08, 0.02], [0.0, 0.0]])
    _, jac = orc.track_tangent(z0, 50)
    om = np.zeros((4, 4))
    om[0, 1] = om[2, 3] = 1
    om[1, 0] = om[3, 2] = -1
    for J in jac:
        np.testing.assert_allclose(J.T @ om @ J, om, atol=1e-10)


def test_loss_turn():
    orc = Oracle([HenonOp(1.0, 1.2, [2.0])], loss_radius=1.0)
    z, lost = orc.track(np.array([[0.05, 5.0], [0, 0], [0.05, 0], [0, 0]]), 100)
    assert lost[0] == -1 and lost[1] == 0 and np.isnan(z[0, 1])
