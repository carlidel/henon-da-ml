import numpy as np
import pandas as pd
import pytest

from henonda.config import load_config, preset_path
from henonda.design import (
    OOD_FAMILIES,
    SPLITS,
    LeakageError,
    build_pairs,
    check_leakage,
    heldout_violations,
    write_pairs,
)
from henonda.io import read_table


@pytest.fixture(scope="module", params=["smoke", "full"])
def cfg_df(request):
    cfg = load_config(preset_path(request.param))
    return cfg, build_pairs(cfg)


def test_same_config_same_pairs(tmp_path):
    cfg = load_config(preset_path("smoke"))
    a = write_pairs(cfg, tmp_path / "a.parquet")
    b = write_pairs(load_config(preset_path("smoke")), tmp_path / "b.parquet")
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(read_table(tmp_path / "a.parquet"), read_table(tmp_path / "b.parquet"))
    pd.testing.assert_frame_equal(read_table(tmp_path / "a.parquet"), a)


def test_global_seed_changes_pairs():
    a = build_pairs(load_config(preset_path("smoke")))
    b = build_pairs(load_config(preset_path("smoke"), overrides={"global_seed": 1}))
    assert not np.allclose(a.qx, b.qx)


def test_leakage_check_passes(cfg_df):
    cfg, df = cfg_df
    check_leakage(df, cfg.space.heldout_box)
    # every configuration keeps all its seeds in one split
    assert (df[df.split.isin(SPLITS)].groupby("config_id").split.nunique() == 1).all()
    assert set(df.split) == set(SPLITS) | {"ood"}


def test_leakage_detected(cfg_df):
    cfg, df = cfg_df
    bad = df.copy()
    ab = bad.index[bad.split == "train"]
    other = "test"
    bad.loc[ab[0], "split"] = other  # one seed of a training configuration moves to test
    with pytest.raises(LeakageError):
        check_leakage(bad)
    bad = df.copy()
    fresh = bad.index[bad.ood_family == "fresh_seeds"]
    bad.loc[fresh[0], "seed_index"] = 0  # fresh seed reuses a training realization
    bad.loc[fresh[0], "pair_id"] = "dup"
    with pytest.raises(LeakageError):
        check_leakage(bad)


def test_tunes_and_boxes(cfg_df):
    cfg, df = cfg_df
    lo, hi = cfg.space.tune_range
    a, b = cfg.space.heldout_box
    assert heldout_violations(df, cfg.space.heldout_box) == 0
    ab = df[df.split.isin(SPLITS)]
    assert ab.qx.between(lo, hi).all() and ab.qy.between(lo, hi).all()
    tb = df[df.ood_family == "tune_box"]
    assert tb.qx.between(a, b).all() and tb.qy.between(a, b).all()
    bad = df.copy()
    bad.loc[bad.index[0], ["qx", "qy"]] = 0.31
    with pytest.raises(LeakageError):
        check_leakage(bad, cfg.space.heldout_box)


def test_knob_rules(cfg_df):
    cfg, df = cfg_df
    a_rows = df[df.family == "A"]
    assert (a_rows.n_elements == 1).all()
    assert all(s == [cfg.space.sextupole] for s in a_rows.sextupole)
    b_rows = df[df.family == "B"]
    assert set(b_rows.n_elements) <= set(cfg.space.n_elements_b)
    for _, r in b_rows.iterrows():
        m = r.n_elements
        assert len(r.sextupole) == len(r.octupole_mu) == m
        assert np.isclose(sum(r.phase_frac_x), 1) and np.isclose(sum(r.phase_frac_y), 1)
        s = np.array(r.sextupole) * np.sqrt(m) / cfg.space.sextupole
        assert ((s >= 0.5) & (s <= 1.5)).all()
        assert (np.abs(np.array(r.octupole_mu)) * np.sqrt(m) <= 0.5).all()
    eps = df[df.split.isin(SPLITS)].eps
    assert ((eps == 0) | ((eps >= 1) & (eps <= 64))).all()
    sm = df[df.ood_family == "strong_mod"].eps
    assert sm.between(64, 128).all()
    ne = df[df.ood_family == "new_element"]
    assert ne.bb_tune_shift.between(*cfg.ood.bb_tune_shift_range).all()
    assert (df[df.ood_family != "new_element"].bb_tune_shift == 0).all()
    # configuration knobs shared by its seeds
    for _, grp in df.groupby("config_id"):
        assert grp.qx.nunique() == 1 and grp.eps.nunique() == 1


def test_counts_full():
    cfg = load_config(preset_path("full"))
    df = build_pairs(cfg)
    assert (df.split.isin(SPLITS)).sum() == 1600
    n_cfg = df[df.split.isin(SPLITS)].groupby("split").config_id.nunique()
    assert n_cfg.to_dict() == {"train": 280, "val": 40, "cal": 40, "test": 40}
    for fam in OOD_FAMILIES:
        assert (df.ood_family == fam).sum() == 52
    assert df["long"][df.split.isin(SPLITS)].sum() == 400
    assert df["long"][df.split == "ood"].all()
    gold = df[df.gold]
    assert len(gold) == 20 and gold["long"].all() and (gold.split == "test").all()
    assert (gold.eps == 0).sum() < 10  # stratified, not all eps = 0


def test_eps_zero_fraction_full():
    df = build_pairs(load_config(preset_path("full")))
    cfgs = df[df.split.isin(SPLITS)].drop_duplicates("config_id")
    assert 0.12 < (cfgs.eps == 0).mean() < 0.28
