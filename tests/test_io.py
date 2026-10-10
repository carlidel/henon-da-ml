from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from henonda import io, stages
from henonda.config import config_hash, load_config, preset_path
from henonda.io import SCHEMAS, SchemaError, schema_markdown, validate

DOC = Path(__file__).resolve().parents[1] / "docs" / "data_schema.md"


@pytest.fixture(scope="module")
def produced(tmp_path_factory):
    """Every per-pair artifact of one smoke pair (a gold pair, so long and gold run too)."""
    root = tmp_path_factory.mktemp("results")
    cfg = load_config(preset_path("smoke"), overrides={"results_root": str(root)})
    stages.design(cfg, stages.results_path(cfg, "pairs"))
    pairs = io.read_table(stages.results_path(cfg, "pairs"))
    gold = pairs[pairs.gold].pair_id.iloc[0]
    paths = stages.run_pair(cfg, gold)
    stages.modulation(cfg, stages.results_path(cfg, "modulation"))
    sub = pairs[pairs.pair_id.isin([gold, pairs.pair_id.iloc[0]])]
    sub_path = root / "sub_pairs.parquet"
    io.write_table(sub, sub_path, cfg, kind="pairs")
    stages.map_features(cfg, sub_path, stages.results_path(cfg, "map_features"))
    paths.update({k: stages.results_path(cfg, k) for k in ("pairs", "modulation", "map_features")})
    return cfg, paths


def test_every_artifact_validates_with_stamps(produced):
    cfg, paths = produced
    assert set(paths) == {"pairs", "modulation", "map_features", "coarse", "orbits", "labels",
                          "replicas", "long", "gold"}
    for kind, path in paths.items():
        prov = validate(path, kind)
        assert prov["config_hash"] == config_hash(cfg)
        assert prov["preset"] == "smoke" and prov["context"] == "cpu"
        assert prov["xtrack_commit"] != "unknown" and prov["study_commit"] != "unknown"
        assert prov["timestamp"].endswith("+00:00")


def test_validation_detects_problems(produced, tmp_path):
    cfg, paths = produced
    df = io.read_table(paths["orbits"])
    bad = tmp_path / "bad.parquet"
    io.write_table(df.drop(columns=["fli_s0"]), bad, cfg, kind="orbits")
    with pytest.raises(SchemaError, match="indices"):
        validate(bad, "orbits")
    io.write_table(df.drop(columns=["lyap_slope"]), bad, cfg, kind="orbits")
    with pytest.raises(SchemaError, match="missing"):
        validate(bad, "orbits")
    io.write_table(df.assign(extra=1), bad, cfg, kind="orbits")
    with pytest.raises(SchemaError, match="unexpected"):
        validate(bad, "orbits")
    io.write_table(df.assign(r=df.r.astype(str)), bad, cfg, kind="orbits")
    with pytest.raises(SchemaError, match="not float"):
        validate(bad, "orbits")
    df.to_parquet(bad)  # no stamp
    with pytest.raises(SchemaError, match="provenance"):
        validate(bad, "orbits")
    io.write_table(df, bad, cfg, kind="labels")  # wrong kind in the stamp
    with pytest.raises(SchemaError):
        validate(bad, "orbits")
    arr = io.read_npz(paths["labels"])
    arr.pop("_provenance")
    io.write_npz(tmp_path / "x.npz", arr)
    with pytest.raises(SchemaError, match="provenance"):
        validate(tmp_path / "x.npz", "labels")


def test_label_shapes(produced):
    cfg, paths = produced
    lab = io.read_npz(paths["labels"])
    n = cfg.grid.n_angles * (cfg.grid.band_n_radii + cfg.grid.deep_n_radii)
    assert lab["lost_turn"].shape == (n,) and lab["da_angle"].shape[1] == cfg.grid.n_angles
    orb = io.read_table(paths["orbits"])
    assert len(orb) == n and (orb.orbit_index == np.arange(n)).all()
    gold = io.read_npz(paths["gold"])
    assert gold["horizon"] == cfg.gold.turns
    assert np.all(np.diff(gold["da_pair"]) <= 1e-15)


def test_schema_doc_in_sync():
    assert DOC.read_text() == schema_markdown(), "run: henonda schema-doc > docs/data_schema.md"


def test_every_schema_documented():
    text = schema_markdown()
    for s in SCHEMAS.values():
        assert s.path in text
        for f in s.fields:
            assert f.desc


def test_pairs_roundtrip_types(tmp_path):
    cfg = load_config(preset_path("smoke"))
    from henonda.design import build_pairs

    df = build_pairs(cfg)
    io.write_table(df, tmp_path / "p.parquet", cfg, kind="pairs")
    back = io.read_table(tmp_path / "p.parquet")
    assert isinstance(back.sextupole.iloc[0], np.ndarray)
    pd.testing.assert_series_equal(back.qx, df.qx)


def test_reading_from_the_hdf5_archive(produced, tmp_path):
    """A results directory reduced to its archive gives back what the per-pair files held."""
    import shutil
    import sys

    pytest.importorskip("h5py")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workflow"))
    import pack_hdf5

    from henonda import archive

    cfg, all_paths = produced
    paths = {k: p for k, p in all_paths.items() if k in archive.STAGES}
    pair = paths["gold"].stem
    res = tmp_path / cfg.results_dir.name
    shutil.copytree(cfg.results_dir, res)
    before = {k: (io.read_table(res / p.relative_to(cfg.results_dir)) if k == "orbits"
                  else io.read_npz(res / p.relative_to(cfg.results_dir))) for k, p in paths.items()}
    assert pack_hdf5.main(["pack", str(res), str(tmp_path / "packed"), "--no-logs"]) == 0
    shutil.copy2(tmp_path / "packed" / f"{res.name}.h5", res / f"{res.name}.h5")
    for stage in archive.STAGES:
        shutil.rmtree(res / stage, ignore_errors=True)
    archive.close_all()
    for k, p in paths.items():
        path = res / p.relative_to(cfg.results_dir)
        assert not path.exists() and io.exists(path)
        if k == "orbits":
            after = io.read_table(path)
            assert list(after.columns) == list(before[k].columns)
            for c in after.columns:
                np.testing.assert_array_equal(after[c].to_numpy(), before[k][c].to_numpy())
            assert io.read_table_provenance(path)["kind"] == "orbits"
        else:
            after = io.read_npz(path)
            assert set(after) == set(before[k])
            for name in after:
                np.testing.assert_array_equal(after[name], before[k][name])
            io.validate(path, k)
    assert io.stage_pairs(res, "gold") == [pair]
    assert not io.exists(res / "gold" / "Z9999_s0.npz")
