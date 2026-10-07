import numpy as np
import pytest

from henonda.aggregate import connected_da, tracked_da_curve
from henonda.config import load_config, preset_path
from henonda.design import build_pairs
from henonda.grid import band_grid
from henonda.lattice import build_line, element_specs, spectrum_from_config
from henonda.track import (
    STATE_FIELDS,
    censor,
    da_horizons,
    initial_state,
    run_chunked,
    run_continuation,
    run_labels,
    run_replicas,
    survival_edges,
    track_state,
)


@pytest.fixture(scope="module")
def cfg():
    return load_config(preset_path("smoke"))


@pytest.fixture(scope="module")
def spectrum(cfg):
    return spectrum_from_config(cfg)


def _line(cfg, spectrum, kind="B", eps=16.0):
    pairs = build_pairs(cfg)
    row = pairs[pairs.family == kind].iloc[0].to_dict()
    row["eps"] = eps
    return build_line(element_specs(cfg, row), spectrum, loss_radius=cfg.grid.loss_radius)


def _ics(n=40):
    r = np.linspace(0.05, 0.9, n)
    a = np.linspace(0.1, 1.4, n)
    return r * np.cos(a), r * np.sin(a)


def _assert_states_equal(a, b):
    for k in STATE_FIELDS:
        np.testing.assert_array_equal(a[k], b[k], err_msg=k)


@pytest.mark.parametrize("start", [0, 999_700])
def test_chunked_equals_unchunked(cfg, spectrum, tmp_path, start):
    """10 chunks of 100 turns with checkpoints = one call of 1000, bit for bit
    (also across the modulation period L = 10^6)."""
    line = _line(cfg, spectrum)
    x0, y0 = _ics()
    one = track_state(line, initial_state(x0, y0, at_turn=start), 1000)
    chunked = run_chunked(line, initial_state(x0, y0, at_turn=start), start + 1000, 100,
                          ckpt_dir=tmp_path, run_key="t")
    assert (one["state"] <= 0).any() and (one["state"] > 0).any()
    _assert_states_equal(one, chunked)
    assert not (tmp_path / "ckpt.npz").exists()  # removed on completion


def test_resume_after_interruption(cfg, spectrum, tmp_path, monkeypatch):
    import henonda.track as tr

    line = _line(cfg, spectrum)
    x0, y0 = _ics()
    ref = run_chunked(line, initial_state(x0, y0), 1000, 100)
    calls = {"n": 0}
    orig = tr.track_state

    def crashing(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 4:
            raise RuntimeError("simulated crash")
        return orig(*args, **kwargs)

    monkeypatch.setattr(tr, "track_state", crashing)
    with pytest.raises(RuntimeError):
        tr.run_chunked(line, initial_state(x0, y0), 1000, 100, ckpt_dir=tmp_path, run_key="k")
    assert (tmp_path / "ckpt.npz").exists()
    monkeypatch.setattr(tr, "track_state", orig)
    tracked = []
    monkeypatch.setattr(tr, "track_state",
                        lambda line, st, n, context=None: tracked.append(n) or orig(line, st, n))
    resumed = tr.run_chunked(line, initial_state(x0, y0), 1000, 100, ckpt_dir=tmp_path,
                             run_key="k")
    assert sum(tracked) == 700  # 3 chunks were already done
    _assert_states_equal(ref, resumed)
    # a checkpoint with another run key is ignored
    tr.write_npz(tmp_path / "ckpt.npz", {**ref, "run_key": np.array("other"),
                                         "target_turn": 1000})
    tracked.clear()
    tr.run_chunked(line, initial_state(x0, y0), 1000, 100, ckpt_dir=tmp_path, run_key="k")
    assert sum(tracked) == 1000


def test_censoring():
    lost = np.array([-1, 0, 5, 9_999, 10_000, 12_000])
    time, event = censor(lost, 10_000)
    np.testing.assert_array_equal(event, [False, True, True, True, False, False])
    np.testing.assert_array_equal(time, [10_000, 0, 5, 9_999, 10_000, 10_000])


def test_labels_long_gold_consistent(cfg, spectrum, tmp_path):
    """Labels then continuation = one long run; DA curves are monotone."""
    line = _line(cfg, spectrum, kind="A", eps=8.0)
    grid = band_grid(cfg, np.array([0.6, 0.5, 0.45, 0.55]))
    lab = run_labels(cfg, line, grid, ckpt_dir=tmp_path / "l", run_key="l")
    assert lab["event"].any() and (~lab["event"]).any()
    assert np.all(lab["time"][~lab["event"]] == cfg.tracking.label_turns)
    long = run_continuation(cfg, line, grid, lab, 30_000, 10_000, ckpt_dir=tmp_path / "c",
                            run_key="c")
    direct = track_state(line, initial_state(grid["x0"], grid["y0"]), 30_000)
    _assert_states_equal({k: long[f"final_{k}"] for k in STATE_FIELDS}, direct)
    # lost orbits keep their label-stage loss turn
    early = lab["event"]
    np.testing.assert_array_equal(long["lost_turn"][early], lab["lost_turn"][early])
    assert np.all(np.diff(long["da_pair"]) <= 0)
    assert long["da_turns"][-1] == 30_000
    rep = run_replicas(cfg, line, grid, lab, np.array([0.6, 0.5, 0.45, 0.55]))
    assert rep["lost_turn"].shape == (cfg.replicas.n_orbits, cfg.replicas.copies)


def test_connected_da_synthetic():
    r = np.array([[0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4], [0.1, 0.2, 0.3, 0.4]])
    s = np.array([[1, 1, 0, 1], [0, 1, 1, 1], [1, 1, 1, 1]])
    np.testing.assert_allclose(connected_da(r, s), [0.2, 0.0, 0.4])
    lost = np.array([[-1, -1, 50, -1], [-1, 200, -1, -1], [10, 10, 10, 10]])
    da, pair = tracked_da_curve(r[:3], lost, [20, 100, 1000])
    np.testing.assert_allclose(da[:, 0], [0.4, 0.2, 0.2])
    np.testing.assert_allclose(da[:, 1], [0.4, 0.4, 0.1])
    np.testing.assert_allclose(pair, da.mean(axis=1))


def test_horizons(cfg):
    e = survival_edges(cfg)
    assert len(e) == cfg.dataset.n_bins + 1 and e[0] == 1000 and e[-1] == 10_000
    full = load_config(preset_path("full"))
    ef = survival_edges(full)
    np.testing.assert_allclose(ef, np.round(10 ** (4 + np.arange(13) / 6)))
    h = da_horizons(full, 10**9)
    assert {1000, 3000, 10_000, 10**6, 10**7, 10**8, 10**9} <= set(h)
