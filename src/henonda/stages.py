"""One function per pipeline stage: read inputs, compute, write a stamped artifact.

These are what the Snakemake rules call (through ``henonda stage <name>``);
each is a pure function of the config and its input files, so any pair can
be regenerated alone.
"""

from __future__ import annotations

import functools
import logging
from pathlib import Path

from henonda import io
from henonda.config import StudyConfig, config_hash

log = logging.getLogger(__name__)


@functools.lru_cache(maxsize=4)
def _spectrum(cfg_json: str):
    from henonda.config import StudyConfig
    from henonda.lattice import spectrum_from_config

    return spectrum_from_config(StudyConfig.model_validate_json(cfg_json))


def spectrum(cfg: StudyConfig):
    return _spectrum(cfg.model_dump_json())


def context(cfg: StudyConfig):
    from henonda.lattice import make_context

    return make_context(cfg.context, cfg.compute.omp_threads)


def pair_row(pairs_path, pair_id: str) -> dict:
    df = io.read_table(pairs_path)
    rows = df[df.pair_id == pair_id]
    if len(rows) != 1:
        raise KeyError(f"pair {pair_id} not in {pairs_path}")
    return rows.iloc[0].to_dict()


def _line(cfg, row, ctx):
    from henonda.lattice import build_line, element_specs

    return build_line(element_specs(cfg, row), spectrum(cfg), context=ctx,
                      loss_radius=cfg.grid.loss_radius)


def _ckpt(cfg, stage, pair_id) -> tuple[Path, str]:
    return cfg.results_dir / "ckpt" / stage / pair_id, f"{config_hash(cfg)}:{stage}:{pair_id}"


# ---------------------------------------------------------------- stages
def design(cfg: StudyConfig, out) -> None:
    from henonda.design import build_pairs

    io.write_table(build_pairs(cfg), out, cfg, kind="pairs")


def modulation(cfg: StudyConfig, out) -> None:
    sp = spectrum(cfg)
    spec = cfg.modulation_spec()
    rep = sp.log_rounding()
    io.write_json(out, {**rep, "eps_k": list(spec["eps_k"]), "reference": spec["reference"]},
                  cfg, kind="modulation")


def map_features(cfg: StudyConfig, pairs_path, out) -> None:
    from henonda.mapfeat import map_features_for_pairs

    pairs = io.read_table(pairs_path)
    io.write_table(map_features_for_pairs(cfg, pairs), out, cfg, kind="map_features")


def coarse(cfg: StudyConfig, pairs_path, pair_id: str, out) -> None:
    from henonda.grid import coarse_scan

    ctx = context(cfg)
    res = coarse_scan(cfg, _line(cfg, pair_row(pairs_path, pair_id), ctx), context=ctx)
    io.write_npz(out, res, cfg, kind="coarse")


def _grid(cfg, coarse_path):
    from henonda.grid import band_grid

    return band_grid(cfg, io.read_npz(coarse_path)["r_edge"])


def orbits(cfg: StudyConfig, pairs_path, pair_id: str, coarse_path, out) -> None:
    from henonda.indicators import run_stage
    from henonda.lattice import element_specs

    ctx = context(cfg)
    row = pair_row(pairs_path, pair_id)
    table = run_stage(cfg, pair_id, element_specs(cfg, row), spectrum(cfg),
                      _grid(cfg, coarse_path), context=ctx)
    io.write_table(table, out, cfg, kind="orbits")


def labels(cfg: StudyConfig, pairs_path, pair_id: str, coarse_path, out) -> None:
    from henonda.track import run_labels

    ctx = context(cfg)
    ck, key = _ckpt(cfg, "labels", pair_id)
    res = run_labels(cfg, _line(cfg, pair_row(pairs_path, pair_id), ctx),
                     _grid(cfg, coarse_path), ckpt_dir=ck, run_key=key, context=ctx)
    io.write_npz(out, res, cfg, kind="labels")


def replicas(cfg: StudyConfig, pairs_path, pair_id: str, coarse_path, labels_path, out) -> None:
    from henonda.track import grid_from_labels, run_replicas

    ctx = context(cfg)
    lab = io.read_npz(labels_path)
    ck, key = _ckpt(cfg, "replicas", pair_id)
    res = run_replicas(cfg, _line(cfg, pair_row(pairs_path, pair_id), ctx), grid_from_labels(lab),
                       lab, io.read_npz(coarse_path)["r_edge"], ckpt_dir=ck, run_key=key,
                       context=ctx)
    io.write_npz(out, res, cfg, kind="replicas")


def continuation(cfg: StudyConfig, stage: str, pairs_path, pair_id: str, labels_path, prev_path,
                 out) -> None:
    """``stage`` = long (from labels) or gold (from long)."""
    from henonda.track import grid_from_labels, run_continuation

    ctx = context(cfg)
    lab = io.read_npz(labels_path)
    prev = io.read_npz(prev_path)
    target, chunk = ((cfg.long.turns, cfg.long.chunk_turns) if stage == "long"
                     else (cfg.gold.turns, cfg.gold.chunk_turns))
    ck, key = _ckpt(cfg, stage, pair_id)
    res = run_continuation(cfg, _line(cfg, pair_row(pairs_path, pair_id), ctx),
                           grid_from_labels(lab), prev, target, chunk, ckpt_dir=ck, run_key=key,
                           context=ctx)
    io.write_npz(out, res, cfg, kind=stage)


def results_path(cfg: StudyConfig, kind: str, pair_id: str | None = None) -> Path:
    tmpl = io.SCHEMAS[kind].path
    return cfg.results_dir / (tmpl.format(pair=pair_id) if pair_id else tmpl)


def run_pair(cfg: StudyConfig, pair_id: str, with_replicas=True) -> dict:
    """Run every per-pair stage for one pair (used by tests and debugging)."""
    paths = {k: results_path(cfg, k, pair_id) for k in ("coarse", "orbits", "labels", "replicas",
                                                        "long", "gold")}
    pairs = results_path(cfg, "pairs")
    if not pairs.exists():
        design(cfg, pairs)
    row = pair_row(pairs, pair_id)
    coarse(cfg, pairs, pair_id, paths["coarse"])
    orbits(cfg, pairs, pair_id, paths["coarse"], paths["orbits"])
    labels(cfg, pairs, pair_id, paths["coarse"], paths["labels"])
    if with_replicas:
        replicas(cfg, pairs, pair_id, paths["coarse"], paths["labels"], paths["replicas"])
    if row["long"]:
        continuation(cfg, "long", pairs, pair_id, paths["labels"], paths["labels"], paths["long"])
    if row["gold"]:
        continuation(cfg, "gold", pairs, pair_id, paths["labels"], paths["long"], paths["gold"])
    return {k: v for k, v in paths.items() if v.exists()}


def dataset(cfg: StudyConfig, pairs_path, map_features_path, out_targets, out_transforms) -> None:
    """Assemble the survival dataset (targets table + train-only transforms)."""
    from henonda.dataset import assemble

    root = cfg.results_dir
    pairs = io.read_table(pairs_path)
    targets, spec = assemble(
        cfg, pairs, io.read_table(map_features_path),
        lambda p: io.read_table(root / "orbits" / f"{p}.parquet"),
        lambda p: io.read_npz(root / "labels" / f"{p}.npz"),
    )
    io.write_table(targets, out_targets, cfg, kind="targets")
    io.write_json(out_transforms, spec, cfg, kind="transforms")
