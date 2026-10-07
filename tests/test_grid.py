import numpy as np
import pytest

from henonda.config import load_config, preset_path
from henonda.grid import angles, band_fractions, band_grid, coarse_radii, coarse_scan, detect_edge


@pytest.fixture(scope="module")
def cfg():
    return load_config(preset_path("smoke"))


def test_angles_and_radii():
    a = angles(22)
    assert a[0] == pytest.approx(0.5 * np.pi / 44) and a[-1] == pytest.approx(21.5 * np.pi / 44)
    r = coarse_radii(40, 1.0)
    assert r[0] == pytest.approx(0.025) and r[-1] == 1.0 and len(r) == 40


def test_edge_on_synthetic_loss_map():
    radii = coarse_radii(10, 1.0)
    n_turns = 100
    lost = -np.ones((5, 10), dtype=int)
    lost[0, 6:] = 3            # clean edge at 0.7
    lost[1, 4] = 50            # loss island at 0.5, survivors beyond: smallest lost radius wins
    lost[1, 8:] = 1
    lost[2, :] = 0             # everything lost: edge at the first radius
    lost[3, 9] = 100           # lost at turn 100 = not before n_turns -> no edge
    lost[4, 7] = 99            # lost at the last turn counts
    r_e, found = detect_edge(radii, lost, n_turns, 1.0)
    np.testing.assert_allclose(r_e, [0.7, 0.5, 0.1, 1.0, 0.8])
    np.testing.assert_array_equal(found, [True, True, True, False, True])


def test_band_grid(cfg):
    frac, deep = band_fractions(cfg)
    assert len(frac) == cfg.grid.band_n_radii + cfg.grid.deep_n_radii
    assert np.all(np.diff(frac) > 0)
    assert frac[0] == pytest.approx(0.1) and frac[-1] == pytest.approx(1.05)
    assert deep.sum() == cfg.grid.deep_n_radii
    r_e = np.array([0.4, 0.5, 0.6, 0.7])
    g = band_grid(cfg, r_e)
    n = len(frac)
    assert len(g["r"]) == 4 * n
    np.testing.assert_allclose(g["r"][n:2 * n], 0.5 * frac)
    np.testing.assert_allclose(np.hypot(g["x0"], g["y0"]), g["r"])
    full = load_config(preset_path("full"))
    assert len(band_fractions(full)[0]) == 60


def test_coarse_scan_runs(cfg):
    from henonda.design import build_pairs
    from henonda.lattice import build_line, element_specs, spectrum_from_config

    row = build_pairs(cfg).iloc[0]
    line = build_line(element_specs(cfg, row), spectrum_from_config(cfg))
    res = coarse_scan(cfg, line)
    assert res["lost_turn"].shape == (cfg.grid.n_angles, cfg.grid.coarse_n_radii)
    assert np.all(res["r_edge"] > 0) and np.all(res["r_edge"] <= cfg.grid.coarse_r_max)
    # monotone sanity: every radius below the edge survived
    for ia in range(cfg.grid.n_angles):
        below = res["radii"] < res["r_edge"][ia]
        assert np.all(res["lost_turn"][ia, below] < 0)
