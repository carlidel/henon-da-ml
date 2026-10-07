import numpy as np
import pytest

from henonda.config import load_config, preset_path
from henonda.design import build_pairs
from henonda.grid import band_grid
from henonda.indicators import (
    compute,
    indicator_columns,
    indicator_line,
    lyapunov_slope,
    run_stage,
    stats_from_records,
)
from henonda.lattice import build_oracle, element_specs, spectrum_from_config


@pytest.fixture(scope="module")
def cfg():
    return load_config(preset_path("smoke"))


@pytest.fixture(scope="module")
def setup(cfg):
    pairs = build_pairs(cfg)
    row = pairs[pairs.family == "B"].iloc[0].to_dict()
    row["eps"] = 32.0
    specs = element_specs(cfg, row)
    spectrum = spectrum_from_config(cfg)
    grid = band_grid(cfg, np.array([0.5, 0.45, 0.4, 0.5]))
    table = run_stage(cfg, row["pair_id"], specs, spectrum, grid)
    return specs, spectrum, grid, table


def test_matches_direct_xt_chaos_call(cfg, setup):
    """Every indicator column equals a direct xt.chaos.compute_indicators call."""
    import xtrack as xt

    specs, spectrum, grid, table = setup
    t = cfg.tracking
    line = indicator_line(specs, spectrum, len(grid["x0"]), cfg)
    res = xt.chaos.compute_indicators(
        line, xt.Particles(x=grid["x0"], y=grid["y0"]), num_turns=t.feature_turns,
        sample_turns=t.sample_turns, indicators=("fli", "sali", "gali", "rem", "fma"),
        n_ghosts=4, displacement=1e-8, renorm_every=10, rem_turns=t.rem_turns,
        fma_window=t.fma_window)
    np.testing.assert_array_equal(res.particle_id, np.arange(len(grid["x0"])))
    for i in range(len(t.sample_turns)):
        for col, arr in [("fli", res.fli), ("fli_n", res.lyapunov),
                         ("fli_birkhoff", res.fli_birkhoff), ("sali", res.sali)]:
            np.testing.assert_array_equal(table[f"{col}_s{i}"], arr[i], err_msg=col)
        for k in (2, 3, 4):
            np.testing.assert_array_equal(table[f"gali{k}_s{i}"], res.gali[k][i])
    for i in range(len(t.rem_turns)):
        np.testing.assert_array_equal(table[f"rem_h{i}"], res.rem[i])
    for name in ("qx", "qy", "tune_diffusion"):
        np.testing.assert_array_equal(table[name], getattr(res, name))
    np.testing.assert_array_equal(table["ind_lost_turn"], res.lost_at_turn)
    assert (table.ind_lost_turn >= 0).any() and (table.ind_lost_turn < 0).any()
    # lost orbits give NaN after their loss
    lost = table.ind_lost_turn.between(0, t.sample_turns[0] - 1)
    assert table.loc[lost, "fli_s0"].isna().all()


def test_rem_round_off_on_modulated_regular_orbit(cfg):
    import xtrack as xt

    spec = [{"kind": "henon", "omega0_x": 2 * np.pi * 0.168, "omega0_y": 2 * np.pi * 0.201,
             "coeffs": [2.0, 0.0], "eps": 64.0}]
    spectrum = spectrum_from_config(cfg)
    line = indicator_line(spec, spectrum, 3, cfg)
    res = compute(cfg, line, [0.02, 0.05, 0.1], [0.02, 0.04, 0.05])
    assert np.all(np.isfinite(res.rem))
    assert np.all(res.rem < 1e-12), res.rem
    assert np.all(np.isfinite(res.fli[-1])) and np.all(res.fli_birkhoff[-1] < 1e-2)
    del xt


def test_orbit_statistics_match_oracle(cfg, setup):
    specs, spectrum, grid, table = setup
    t = cfg.tracking
    orc = build_oracle(specs, spectrum, cfg.grid.loss_radius)
    z0 = np.array([grid["x0"], 0 * grid["x0"], grid["y0"], 0 * grid["y0"]])
    _, lost, rec = orc.track(z0, t.feature_turns, record_every=t.monitor_every)
    turns = np.arange(rec.shape[0]) * t.monitor_every
    alive = (lost[None, :] < 0) | (turns[:, None] <= lost[None, :])
    alive &= np.isfinite(rec[:, 0, :])
    stats = stats_from_records(*(rec[:, i, :].T for i in range(4)), alive.T)
    # regular orbits only (REM at round-off): on chaotic ones xtrack and the
    # oracle separate exponentially from round-off differences
    ok = (table.ind_lost_turn.to_numpy() < 0) & (table[f"rem_h{len(t.rem_turns) - 1}"] < 1e-11)
    assert ok.sum() >= 5
    for k, v in stats.items():
        np.testing.assert_allclose(table[k].to_numpy()[ok], v[ok], rtol=1e-9, err_msg=k)
    assert np.all(table.stat_rho_max_ratio[ok] >= 1)


def test_resonance_columns(setup):
    _, _, _, table = setup
    good = table.fma_valid
    assert (table.res_order[good] >= 1).all() and (table.res_order[good] <= 10).all()
    assert (table.res_dist[good] >= 0).all()


def test_lyapunov_slope():
    turns = np.array([100, 300, 1000])
    lg = np.zeros((3, 2, 4))
    lg[:, 0, :] = 0.01 * turns[:, None]          # chaotic: slope 0.01
    lg[:, 1, :] = np.log(turns)[:, None]         # regular: ~log growth
    s = lyapunov_slope(lg, turns)
    assert s[0] == pytest.approx(0.01) and s[1] < 0.01
