import numpy as np
import pandas as pd
import pytest

from henonda.dataset import (
    DatasetLeakage,
    apply_transforms,
    bin_targets,
    build_lines,
    check_leakage,
    fit_transforms,
    orbit_frame,
    select_columns,
)

EDGES = np.array([10, 20, 40, 80])


def test_bins_and_censoring():
    time = np.array([10, 19, 20, 39, 40, 79, 80, 80])
    event = np.array([True, True, True, True, True, True, False, False])
    k, surv = bin_targets(time, event, EDGES)
    np.testing.assert_array_equal(k, [0, 0, 1, 1, 2, 2, 3, 3])
    np.testing.assert_array_equal(surv, [[0, 0, 0], [0, 0, 0], [1, 0, 0], [1, 0, 0],
                                         [1, 1, 0], [1, 1, 0], [1, 1, 1], [1, 1, 1]])
    # survival is monotone in k and consistent with the bin
    for kk, s in zip(k, surv):
        assert np.all(np.diff(s) <= 0) and s.sum() == kk
    with pytest.raises(ValueError):
        bin_targets(np.array([9]), np.array([True]), EDGES)


def test_log_bins_full_preset():
    from henonda.config import load_config, preset_path
    from henonda.track import survival_edges

    cfg = load_config(preset_path("full"))
    e = survival_edges(cfg)
    k, _ = bin_targets(np.array([10_000, 14_677, 14_678, 999_999, 10**6]),
                       np.array([True, True, True, True, False]), e)
    np.testing.assert_array_equal(k, [0, 0, 1, 11, 12])


def _synthetic(n=400, seed=0):
    gen = np.random.default_rng(seed)
    df = pd.DataFrame({
        "sali_s0": 10 ** gen.uniform(-9, 0, n),
        "fli_s0": gen.normal(5, 2, n),
        "rem_h0": 10 ** gen.uniform(-17, -2, n),
        "split": gen.choice(["train", "val", "test"], n),
    })
    df.loc[gen.choice(n, 30, replace=False), "fli_s0"] = np.nan
    return df


def test_transforms_log_floor_nan_mask_standardise():
    df = _synthetic()
    cols = ["sali_s0", "fli_s0", "rem_h0"]
    train = df[df.split == "train"]
    spec = fit_transforms(train, cols)
    assert spec["mask_columns"] == cols  # all nullable indicator columns
    assert fit_transforms(train.assign(r=1.0), ["r"])["mask_columns"] == []
    assert spec["log_floors"] == {"sali_s0": 1e-6, "rem_h0": 1e-17}
    x, m = apply_transforms(train, spec)
    assert x.dtype == np.float32 and m.shape == (len(train), 3)
    nan = train.fli_s0.isna().to_numpy()
    np.testing.assert_array_equal(m[:, 1], nan.astype(np.float32))
    assert m[:, [0, 2]].sum() == 0
    assert np.all(x[nan, 1] == 0)
    for j, col in enumerate(cols):
        ok = train[col].notna().to_numpy()
        assert abs(x[ok, j].mean()) < 1e-5 and abs(x[ok, j].std() - 1) < 1e-4
    # SALI below the finite-difference floor is clipped: all equal after transform
    low = train.sali_s0.to_numpy() < 1e-6
    assert low.any() and np.ptp(x[low, 0]) == 0
    # a near-constant training column is only centred, and values are clipped
    const = fit_transforms(pd.DataFrame({"fli_s0": [0.3, 0.3 + 1e-13]}), ["fli_s0"])
    assert const["std"] == [1.0]
    xc, _ = apply_transforms(pd.DataFrame({"fli_s0": [0.3, 1e6]}), const)
    assert xc[1, 0] == 10.0
    # statistics depend on the training split only
    other = df.copy()
    other.loc[other.split != "train", cols] *= 1000
    spec2 = fit_transforms(other[other.split == "train"], cols)
    assert spec2["mean"] == spec["mean"] and spec2["std"] == spec["std"]


def _labels(n, lost):
    lost = np.asarray(lost)
    event = (lost >= 0) & (lost < 80)
    return {"lost_turn": lost, "time": np.where(event, lost, 80), "event": event}


def test_orbit_frame_excludes_early_losses():
    orbits = pd.DataFrame({"pair_id": "A0000_s0", "orbit_index": np.arange(5),
                           "angle_index": 0, "radius_index": np.arange(5),
                           "r": np.linspace(0.1, 0.5, 5)})
    row = {"pair_id": "A0000_s0", "config_id": "A0000", "split": "train", "ood_family": "",
           "family": "A", "seed_index": 0}
    df = orbit_frame(row, orbits, _labels(5, [-1, 15, 9, 0, 50]), 10, EDGES)
    np.testing.assert_array_equal(df.early_lost, [False, False, True, True, False])
    np.testing.assert_array_equal(df.bin_index, [3, 0, -1, -1, 2])
    np.testing.assert_array_equal(df[["surv_0", "surv_1", "surv_2"]].to_numpy()[[0, 4]],
                                  [[1, 1, 1], [1, 1, 0]])


def test_leakage_checks():
    tg = pd.DataFrame({"config_id": ["A0", "A0", "B0"], "split": ["train", "test", "val"],
                       "early_lost": False})
    spec = {"orbit": {"columns": ["fli_s0"]}, "map": {"columns": ["mf_qx"]}}
    with pytest.raises(DatasetLeakage, match="two splits"):
        check_leakage(tg, spec)
    tg.loc[1, "split"] = "train"
    check_leakage(tg, spec)
    with pytest.raises(DatasetLeakage, match="forbidden"):
        check_leakage(tg, {"orbit": {"columns": ["seed_index"]}, "map": {"columns": []}})
    # statistics computed on a non-training split are detected
    df = _synthetic()
    df["early_lost"] = False
    bad_spec = {"orbit": fit_transforms(df[df.split == "val"], ["fli_s0"]), "map": {"columns": []},
                "n_train_orbits": int((df.split == "train").sum())}
    with pytest.raises(DatasetLeakage, match="training split"):
        check_leakage(df.assign(config_id="x").iloc[:0], bad_spec, df)


def test_feature_selection_excludes_knobs():
    cols = ["fli_s0", "fli_s1", "fli_n_s0", "qx", "eps", "seed_index", "mf_eps", "mf_rdt_3000",
            "r", "r_over_edge", "gali4_s2"]
    from henonda.dataset import MAP_FEATURE_PATTERNS, ORBIT_FEATURE_PATTERNS

    orb = select_columns(cols, ORBIT_FEATURE_PATTERNS)
    assert set(orb) == {"fli_s0", "fli_s1", "fli_n_s0", "qx", "r", "gali4_s2"}
    assert set(select_columns(cols, MAP_FEATURE_PATTERNS)) == {"mf_eps", "mf_rdt_3000"}


def test_build_lines_shapes():
    rows = []
    for p in ("A0000_s0", "B0000_s0"):
        for a in range(2):
            for r in range(3):
                rows.append({"pair_id": p, "config_id": p[:5], "split": "train", "ood_family": "",
                             "seed_index": 0, "angle_index": a, "radius_index": r, "r": 0.1 * (r + 1),
                             "fli_s0": float(r), "mf_qx": 0.2, "early_lost": r == 0,
                             "bin_index": -1 if r == 0 else 1, "surv_0": 1, "surv_1": 0,
                             "time": 15, "event": True})
    frame = pd.DataFrame(rows).sample(frac=1, random_state=0)
    spec = {"orbit": fit_transforms(frame, ["fli_s0"]), "map": fit_transforms(frame, ["mf_qx"]),
            "horizons": [20, 40]}
    lines = build_lines(frame, spec)
    assert len(lines) == 4 and lines.x_orbit.shape == (4, 3, 2) and lines.surv.shape == (4, 3, 2)
    np.testing.assert_allclose(lines.r[0], [0.1, 0.2, 0.3])
    assert lines.early_lost[:, 0].all() and not lines.early_lost[:, 1:].any()
