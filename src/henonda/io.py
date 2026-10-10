"""Parquet/NPZ/JSON schemas, validation and provenance stamps.

Every artifact carries a provenance stamp: config hash, preset name, study and
xtrack commits, context, henonda version, artifact kind and UTC timestamp.
Parquet files keep it in the schema metadata (key ``henonda``), NPZ files in
the array ``_provenance`` (a JSON string), JSON files under ``_provenance``.

``SCHEMAS`` lists every column/array with its type and unit; ``validate``
checks a file against it and ``schema_markdown`` renders docs/data_schema.md.
"""

from __future__ import annotations

import datetime as _dt
import functools
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PROVENANCE_KEYS = ("kind", "config_hash", "preset", "study_commit", "xtrack_commit", "context",
                   "henonda_version", "timestamp")


# ---------------------------------------------------------------- provenance
def _git_commit(path: Path) -> str:
    try:
        sha = subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True,
                             text=True, check=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(path), "status", "--porcelain",
                                "--untracked-files=no"], capture_output=True, text=True,
                               timeout=10).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


@functools.lru_cache(maxsize=1)
def study_commit() -> str:
    return os.environ.get("HENONDA_STUDY_COMMIT") or _git_commit(Path(__file__).resolve().parents[2])


@functools.lru_cache(maxsize=1)
def xtrack_commit() -> str:
    import xtrack

    return _git_commit(Path(xtrack.__file__).resolve().parents[1])


def provenance(cfg, kind: str) -> dict:
    from henonda import __version__
    from henonda.config import config_hash

    return {
        "kind": kind,
        "config_hash": config_hash(cfg) if cfg is not None else "none",
        "preset": cfg.name if cfg is not None else "none",
        "study_commit": study_commit(),
        "xtrack_commit": xtrack_commit(),
        "context": cfg.context if cfg is not None else "none",
        "henonda_version": __version__,
        "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
    }


def _atomic_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.tmp{os.getpid()}")


# ---------------------------------------------------------------- writers / readers
def write_table(df: pd.DataFrame, path, cfg=None, kind: str | None = None) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    meta = dict(table.schema.metadata or {})
    meta[b"henonda"] = json.dumps(provenance(cfg, kind or "table")).encode()
    table = table.replace_schema_metadata(meta)
    tmp = _atomic_path(path)
    pq.write_table(table, tmp)
    os.replace(tmp, path)


def read_table(path) -> pd.DataFrame:
    """A parquet table; an orbit table missing on disk is read from the HDF5 archive of
    its results directory (:mod:`henonda.archive`)."""
    if not Path(path).exists():
        from henonda import archive

        if archive.has(path):
            return archive.read_orbits(path)
    return pd.read_parquet(path)


def read_table_provenance(path) -> dict:
    import pyarrow.parquet as pq

    if not Path(path).exists():
        from henonda import archive

        if archive.has(path):
            return archive.orbits_provenance(path)
    meta = pq.read_schema(path).metadata or {}
    return json.loads(meta[b"henonda"]) if b"henonda" in meta else {}


def write_npz(path, arrays: dict, cfg=None, kind: str | None = None) -> None:
    """Write arrays atomically (temporary file + rename) with a provenance stamp."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = {k: np.asarray(v) for k, v in arrays.items()}
    if kind is not None:
        out["_provenance"] = np.array(json.dumps(provenance(cfg, kind)))
    tmp = _atomic_path(path)
    with open(tmp, "wb") as fh:
        np.savez(fh, **out)
    os.replace(tmp, path)


def read_npz(path) -> dict:
    """The arrays of an ``.npz`` file; a per-pair file missing on disk is read from the HDF5
    archive of its results directory (:mod:`henonda.archive`)."""
    if not Path(path).exists():
        from henonda import archive

        if archive.has(path):
            return archive.read_npz(path)
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def exists(path) -> bool:
    """A per-pair artifact is there: on disk or in the HDF5 archive of its results directory."""
    if Path(path).exists():
        return True
    from henonda import archive

    return archive.has(path)


def stage_pairs(results_dir, stage: str) -> list[str]:
    """Pair ids whose artifact of ``stage`` exists, on disk or in the archive."""
    from henonda import archive

    ext = ".parquet" if stage == "orbits" else ".npz"
    folder = Path(results_dir) / stage
    on_disk = {f.name[: -len(ext)] for f in folder.glob(f"*{ext}")} if folder.is_dir() else set()
    return sorted(on_disk | set(archive.pair_ids(results_dir, stage)))


def npz_provenance(arrays: dict) -> dict:
    return json.loads(str(arrays["_provenance"])) if "_provenance" in arrays else {}


def write_json(path, data: dict, cfg=None, kind: str | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = dict(data)
    if kind is not None:
        out["_provenance"] = provenance(cfg, kind)
    tmp = _atomic_path(path)
    tmp.write_text(json.dumps(out, indent=2, sort_keys=True, default=_json_default))
    os.replace(tmp, path)


def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    raise TypeError(type(obj))


def read_json(path) -> dict:
    return json.loads(Path(path).read_text())


# ---------------------------------------------------------------- schemas
@dataclass(frozen=True)
class Field:
    name: str  # exact name or a regex (when it contains one of ^$[(\+*)
    dtype: str  # int, float, bool, str, list[float], any
    unit: str
    desc: str
    required: bool = True

    @property
    def is_pattern(self) -> bool:
        return any(c in self.name for c in "[(\\+*")

    def matches(self, name: str) -> bool:
        return re.fullmatch(self.name, name) is not None if self.is_pattern else name == self.name


@dataclass(frozen=True)
class Schema:
    kind: str
    fmt: str  # parquet, npz, json
    path: str
    desc: str
    fields: tuple[Field, ...]
    allow_extra: bool = False


F = Field
_GRID = (
    F("angle_index", "int", "1", "angle index k, alpha_k = (k + 1/2)(pi/2)/n_angles"),
    F("radius_index", "int", "1", "radius index along the radial line (ascending r)"),
    F("alpha", "float", "rad", "angle in the (x, y) plane"),
    F("r", "float", "norm.", "initial radius sqrt(x0^2 + y0^2) (normalised coordinates)"),
    F("r_over_edge", "float", "1", "r / r_e(alpha)"),
    F("is_deep", "bool", "1", "deep orbit (0.1-0.45 r_e) rather than band"),
    F("x0", "float", "norm.", "initial x (px0 = py0 = 0)"),
    F("y0", "float", "norm.", "initial y"),
)
_STATE = tuple(
    F(f"final_{n}", t, u, f"state after the stage horizon: {d}")
    for n, t, u, d in [("particle_id", "int", "1", "particle id = orbit index"),
                       ("x", "float", "norm.", "x"), ("px", "float", "norm.", "px"),
                       ("y", "float", "norm.", "y"), ("py", "float", "norm.", "py"),
                       ("zeta", "float", "m", "zeta (unused, 0)"),
                       ("delta", "float", "1", "delta (unused, 0)"),
                       ("state", "int", "1", "xtrack state (> 0 alive)"),
                       ("at_turn", "int", "turn", "turn reached (loss turn if lost)")]
)
_LABEL_COMMON = (
    F("lost_turn", "int", "turn", "turn in which the orbit was lost (xtrack at_turn), -1 if alive at the horizon"),
    F("time", "int", "turn", "right-censored survival time: lost_turn if event else horizon"),
    F("event", "bool", "1", "lost before the horizon"),
    F("horizon", "int", "turn", "stage horizon (censoring time)"),
    F("da_turns", "int", "turn", "turns N of the tracked DA(N) curve"),
    F("da_angle", "float", "norm.", "tracked connected-region DA per angle, shape (n_turns, n_angles)"),
    F("da_pair", "float", "norm.", "tracked pair DA = mean over angles, shape (n_turns,)"),
)
_PROV = F("_provenance", "str", "-", "JSON provenance stamp")

SCHEMAS: dict[str, Schema] = {}


def _register(s: Schema):
    SCHEMAS[s.kind] = s


_register(Schema("pairs", "parquet", "pairs.parquet", "Stage 1, design: one row per pair", (
    F("pair_id", "str", "-", "configuration id + '_s' + seed index"),
    F("pair_index", "int", "1", "row index; seeds the per-pair random stream"),
    F("config_id", "str", "-", "configuration id (A, B, T, S, N prefix)"),
    F("config_code", "int", "1", "integer configuration code (family code x 1e6 + index)"),
    F("seed_index", "int", "1", "error realization index"),
    F("family", "str", "-", "A (single map) or B (chain); OOD families are A-like"),
    F("ood_family", "str", "-", "'' or tune_box, strong_mod, fresh_seeds, new_element"),
    F("split", "str", "-", "train, val, cal, test or ood"),
    F("qx", "float", "1", "horizontal tune nu_x = omega0_x / 2 pi"),
    F("qy", "float", "1", "vertical tune"),
    F("eps", "float", "1", "modulation amplitude epsilon"),
    F("n_elements", "int", "1", "number of Henon elements M"),
    F("sextupole", "list[float]", "norm.", "k2 per element (Henon convention)"),
    F("octupole_mu", "list[float]", "1", "mu per element (k3 = 6 mu)"),
    F("phase_frac_x", "list[float]", "1", "fraction of omega0_x per element"),
    F("phase_frac_y", "list[float]", "1", "fraction of omega0_y per element"),
    F("bb_tune_shift", "float", "1", "beam-beam surrogate tune shift dQ (0 if absent)"),
    F("bb_separation", "float", "norm.", "beam-beam surrogate separation d (0 if absent)"),
    F("long", "bool", "1", "labels continue to long.turns"),
    F("gold", "bool", "1", "labels continue to gold.turns"),
)))
_register(Schema("map_features", "parquet", "map_features.parquet",
                 "Stage 2, map features of the unmodulated one-turn map; one row per pair", (
    F("pair_id", "str", "-", "pair id"),
    F("mf_qx", "float", "1", "linear tune of the one-turn matrix (incl. beam-beam quadrupole)"),
    F("mf_qy", "float", "1", "linear vertical tune"),
    F("mf_eps", "float", "1", "modulation amplitude epsilon"),
    F(r"mf_res_dist_(10|[3-9])", "float", "1", "tune-plane distance to the nearest resonance of that order"),
    F("mf_detune_q0x", "float", "1", "fitted Qx at zero amplitude"),
    F("mf_detune_q0y", "float", "1", "fitted Qy at zero amplitude"),
    F(r"mf_detune_a(xx|xy|yx|yy)", "float", "1/norm.^2", "fitted dQ_i/dJ_j"),
    F("mf_detune_resid", "float", "1", "RMS residual of the detuning fit"),
    F(r"mf_rdt_\d{4}", "float", "norm.^(1-p/2)", "|f_jklm| first-order RDT, orders 3-5"),
)))
_register(Schema("coarse", "npz", "coarse/{pair}.npz", "Stage 3, coarse scan and edge", (
    F("alpha", "float", "rad", "angles (n_angles,)"),
    F("radii", "float", "norm.", "coarse radii (n_radii,)"),
    F("lost_turn", "int", "turn", "loss turn per (angle, radius), -1 if alive"),
    F("r_edge", "float", "norm.", "edge r_e(alpha): smallest radius lost before n_turns"),
    F("edge_found", "bool", "1", "a coarse radius was lost at this angle"),
    F("n_turns", "int", "turn", "coarse horizon"),
    _PROV,
)))
_IND = (
    F(r"valid_s\d+", "bool", "1", "orbit and ghosts alive at sample turn i"),
    F(r"fli_s\d+", "float", "1", "FLI at sample turn i (NaN if lost)"),
    F(r"fli_n_s\d+", "float", "1/turn", "FLI / n"),
    F(r"fli_birkhoff_s\d+", "float", "1/turn", "Birkhoff-weighted FLI"),
    F(r"sali_s\d+", "float", "1", "SALI"),
    F(r"gali[2-9]_s\d+", "float", "1", "GALI_k"),
    F("lyap_slope", "float", "1/turn", "slope of max-ghost log growth across sample turns"),
    F(r"rem_h\d+", "float", "norm.", "reversibility error at REM horizon i"),
    F("ind_lost_turn", "int", "turn", "earliest loss turn of orbit or ghosts in the indicator run, -1 if none"),
    F("qx", "float", "1", "Birkhoff tune, first FMA window"),
    F("qy", "float", "1", "Birkhoff tune, first FMA window"),
    F("qx2", "float", "1", "tune, second FMA window"),
    F("qy2", "float", "1", "tune, second FMA window"),
    F("tune_diffusion", "float", "log10", "log10 of the tune change between windows"),
    F("fma_valid", "bool", "1", "complete FMA measurement"),
    F("res_dist", "float", "1", "distance of (qx, qy) to the nearest resonance of order <= 10"),
    F("res_order", "int", "1", "order of that resonance (0 if no tunes)"),
    F("stat_rho_max_ratio", "float", "1", "max rho / rho0 over monitor records, rho^2 = 2(Jx + Jy)"),
    F("stat_jx_relstd", "float", "1", "std / mean of Jx"),
    F("stat_jy_relstd", "float", "1", "std / mean of Jy"),
    F("stat_jx_maxmin", "float", "1", "max Jx / min Jx"),
    F("stat_jy_maxmin", "float", "1", "max Jy / min Jy"),
    F("stat_n_records", "int", "1", "monitor records before the loss"),
)
_register(Schema("orbits", "parquet", "orbits/{pair}.parquet",
                 "Stage 4, indicators and orbit statistics; one row per band orbit", (
    F("pair_id", "str", "-", "pair id"),
    F("orbit_index", "int", "1", "index into the band grid"),
    *_GRID,
    F("jx0", "float", "norm.^2", "initial action x0^2 / 2"),
    F("jy0", "float", "norm.^2", "initial action y0^2 / 2"),
    *_IND,
)))
_register(Schema("labels", "npz", "labels/{pair}.npz", "Stage 5, labels to tracking.label_turns", (
    *(F("grid_" + f.name, f.dtype, f.unit, f.desc) for f in _GRID),
    *_LABEL_COMMON, *_STATE, _PROV,
)))
_register(Schema("replicas", "npz", "replicas/{pair}.npz", "Stage 6, replicas near the boundary", (
    F("orbit_index", "int", "1", "replicated band orbits"),
    F("copy_rel_displacement", "float", "1", "relative x displacement of each copy"),
    F("lost_turn", "int", "turn", "loss turn per (orbit, copy), -1 if alive at the horizon"),
    F("original_lost_turn", "int", "turn", "loss turn of the original orbit"),
    F("horizon", "int", "turn", "label horizon"),
    F("boundary_distance", "float", "1", "|r - b(alpha)| / r_e"),
    _PROV,
)))
_register(Schema("long", "npz", "long/{pair}.npz", "Stage 7, survivors continued to long.turns",
                 (*_LABEL_COMMON, *_STATE, _PROV)))
_register(Schema("gold", "npz", "gold/{pair}.npz", "Stage 8, survivors continued to gold.turns",
                 (*_LABEL_COMMON, *_STATE, _PROV)))
_register(Schema("modulation", "json", "modulation.json", "Omega_k rounding log", (
    F("period_turns", "int", "turn", "table length L"),
    F("m_k", "any", "1", "integers m_k of Omega_k = 2 pi m_k / L"),
    F("Omega_k", "any", "rad/turn", "frequencies from the modulation file"),
    F("Omega_k_rounded", "any", "rad/turn", "rounded frequencies"),
    F("abs_error", "any", "rad/turn", "rounded - given"),
    F("rel_error", "any", "1", "relative rounding error"),
    F("max_abs_error", "float", "rad/turn", "max |abs_error|"),
    F("max_rel_error", "float", "1", "max |rel_error|"),
    F("eps_k", "any", "1", "line amplitudes"),
    F("reference", "str", "-", "source of the spectrum"),
    F("_provenance", "any", "-", "provenance stamp"),
)))
_register(Schema("generation_summary", "json", "generation_summary.json",
                 "Every generated artifact validated; counts per kind", (
    F("validated", "any", "-", "number of validated files per artifact kind"),
    F("config_hash", "str", "-", "config hash"),
    F("_provenance", "any", "-", "provenance stamp"),
)))
_register(Schema("targets", "parquet", "dataset/targets.parquet",
                 "Dataset: one row per band orbit with its survival targets", (
    F("pair_id", "str", "-", "pair id"),
    F("orbit_index", "int", "1", "band orbit index"),
    F("angle_index", "int", "1", "angle index"),
    F("radius_index", "int", "1", "radius index"),
    F("r", "float", "norm.", "initial radius"),
    F("config_id", "str", "-", "configuration id"),
    F("split", "str", "-", "train, val, cal, test or ood"),
    F("ood_family", "str", "-", "OOD family or ''"),
    F("family", "str", "-", "A or B"),
    F("seed_index", "int", "1", "error realization"),
    F("lost_turn", "int", "turn", "loss turn, -1 if alive at the label horizon"),
    F("time", "int", "turn", "censored survival time"),
    F("event", "bool", "1", "lost before the label horizon"),
    F("early_lost", "bool", "1", "lost before feature_turns: excluded from training"),
    F("bin_index", "int", "1", "survival bin k (n_bins = censored, -1 = early lost)"),
    F(r"surv_\d+", "int", "1", "1[time >= t_k] at horizon k"),
)))
_register(Schema("transforms", "json", "dataset/transforms.json",
                 "Feature lists, log floors and training-split statistics", (
    F("orbit", "any", "-", "orbit feature columns, mean, std, mask columns, log floors"),
    F("map", "any", "-", "map feature columns, mean, std, mask columns, log floors"),
    F("edges", "any", "turn", "survival bin edges e_0..e_K"),
    F("horizons", "any", "turn", "horizons t_k = e_(k+1)"),
    F("feature_turns", "int", "turn", "indicator horizon"),
    F("label_turns", "int", "turn", "label horizon"),
    F("n_train_orbits", "int", "1", "training rows used for the statistics"),
    F("n_train_pairs", "int", "1", "training pairs"),
    F("_provenance", "any", "-", "provenance stamp"),
)))
_register(Schema("predictions", "parquet", "predictions/{model}.parquet",
                 "Per-orbit survival predictions of a model (every split)", (
    F("pair_id", "str", "-", "pair id"),
    F("angle_index", "int", "1", "angle index"),
    F("radius_index", "int", "1", "radius index"),
    F(r"s_\d+", "float", "1", "predicted P(T >= t_k)"),
    F(r"logit_\d+", "float", "1", "hazard logit of bin k (survival network only)", required=False),
)))
_register(Schema("da_predictions", "parquet", "predictions/{model}.parquet",
                 "Per-line angular DA predictions of the knob regressors", (
    F("pair_id", "str", "-", "pair id"),
    F("angle_index", "int", "1", "angle index"),
    F(r"da_\d+", "float", "norm.", "predicted angular DA(t_k)"),
)))
_LINE_ID = (
    F("pair_id", "str", "-", "pair id"),
    F("config_id", "str", "-", "configuration id"),
    F("split", "str", "-", "split"),
    F("ood_family", "str", "-", "OOD family or ''"),
    F("seed_index", "int", "1", "error realization"),
    F("model", "str", "-", "tracked, fli_threshold, lightgbm, knob, knob_seed, survnet_raw, survnet"),
    F(r"da_\d+", "float", "norm.", "DA at horizon t_k"),
    F("lo_last", "float", "norm.", "conformal lower bound at the label horizon (survnet only)"),
    F("hi_last", "float", "norm.", "conformal upper bound at the label horizon (survnet only)"),
)
_register(Schema("angular_da", "parquet", "aggregate/angular_da.parquet",
                 "Connected angular DA(t_k) per (pair, angle) and model", (
    *_LINE_ID, F("angle_index", "int", "1", "angle index"),
)))
_register(Schema("pair_da", "parquet", "aggregate/pair_da.parquet",
                 "Pair DA(t_k) = mean of angular DA, per pair and model", _LINE_ID))
_register(Schema("calibration", "json", "aggregate/calibration.json",
                 "Temperatures and conformal quantiles fitted on the calibration split", (
    F("temperatures", "any", "1", "hazard temperature per horizon"),
    F("q_angle", "float", "norm.", "conformal half-width, angular DA at the label horizon"),
    F("q_pair", "float", "norm.", "conformal half-width, pair DA at the label horizon"),
    F("alpha", "float", "1", "miscoverage level"),
    F("horizons", "any", "turn", "horizons t_k"),
    F("n_cal_lines", "int", "1", "calibration radial lines"),
    F("n_cal_pairs", "int", "1", "calibration pairs"),
    F("_provenance", "any", "-", "provenance stamp"),
)))
_register(Schema("timehead", "parquet", "timehead/fits.parquet",
                 "Time-head posteriors per pair (model and comparator)", (
    F("pair_id", "str", "-", "pair id"),
    F("config_id", "str", "-", "configuration id"),
    F("ood_family", "str", "-", "OOD family or ''"),
    F("split", "str", "-", "test or ood"),
    F("da_model", "str", "-", "model2 (Eq. 20) or model4 (Eq. 23) of PRAB 22, 104003 (2019)"),
    F("method", "str", "-", "model (predicted DA) or comparator (tracked DA to the label horizon)"),
    F("rho_median", "float", "norm.", "posterior median of rho*"),
    F("kappa_median", "float", "1", "posterior median of kappa"),
    F("n_divergent", "int", "1", "divergent NUTS transitions of the fit"),
    F(r"target_turn_\d+", "int", "turn", "target turn j"),
    F(r"da_q(05|50|95)_\d+", "float", "norm.", "posterior DA quantiles at target turn j"),
)))
_register(Schema("experiment", "json", "report/E{i}.json", "One experiment table (records)", (
    F("experiment", "str", "-", "E1 ... E7"),
    F("records", "any", "-", "rows of the experiment table"),
    F("_provenance", "any", "-", "provenance stamp"),
)))
_register(Schema("report", "json", "report/metrics.json", "Go/no-go table and every experiment", (
    F("go_no_go", "any", "-", "criteria with value, threshold and PASS/FAIL/n/a"),
    F("experiments", "any", "-", "E1-E7 tables"),
    F("_provenance", "any", "-", "provenance stamp"),
)))
_register(Schema("bench", "json", "bench.json", "Stage 0 throughput benchmark", (
    F("context", "str", "-", "cpu or cupy"),
    F("rows", "any", "orbit-turns/s", "mode, particles, processes, turns, max elapsed, throughput"),
    F("best", "any", "orbit-turns/s", "best throughput per mode with its concurrency"),
    F("gpu_slots_recommended", "int", "1", "processes of the best plain-tracking throughput"),
    F("_provenance", "any", "-", "provenance stamp"),
)))
_register(Schema("estimate", "json", "estimate.json", "Wall-time estimate of full and reduced", (
    F("full", "any", "h", "per-stage hours of the full preset"),
    F("reduced", "any", "h", "per-stage hours of the reduced preset"),
    F("recommendation", "str", "-", "full, reduced or neither"),
    F("_provenance", "any", "-", "provenance stamp"),
)))


class SchemaError(ValueError):
    pass


def _dtype_ok(dtype: str, values) -> bool:
    if dtype == "any":
        return True
    arr = values
    if isinstance(values, pd.Series):
        if dtype == "str":
            return values.map(lambda v: isinstance(v, str)).all()
        if dtype == "list[float]":
            return values.map(lambda v: isinstance(v, (list, np.ndarray))).all()
        arr = values.to_numpy()
    arr = np.asarray(arr)
    kind = arr.dtype.kind
    return {"int": kind in "iu", "float": kind in "f", "bool": kind == "b",
            "str": kind in "UO", "list[float]": True}[dtype]


def _check_fields(schema: Schema, names_values: dict, where: str):
    for f in schema.fields:
        hits = [n for n in names_values if f.matches(n)]
        if not hits and f.required:
            raise SchemaError(f"{where}: missing {f.name}")
        for n in hits:
            if not _dtype_ok(f.dtype, names_values[n]):
                raise SchemaError(f"{where}: {n} is not {f.dtype}")
    # indexed families (fli_s0, fli_s1, ... / rem_h0, ...) must share 0..k-1
    for suffix in ("s", "h"):
        sets: dict[str, list[int]] = {}
        for f in schema.fields:
            if not (f.is_pattern and f.name.endswith(f"_{suffix}\\d+")):
                continue
            for n in names_values:
                if f.matches(n):
                    m = re.search(rf"_{suffix}(\d+)$", n)
                    sets.setdefault(n[: m.start()], []).append(int(m.group(1)))
        if sets:
            k = max(len(v) for v in sets.values())
            for prefix, idx in sets.items():
                if sorted(idx) != list(range(k)):
                    raise SchemaError(f"{where}: {prefix}_{suffix}* has indices {sorted(idx)}, "
                                      f"expected 0..{k - 1}")
    if not schema.allow_extra:
        extra = [n for n in names_values if not any(f.matches(n) for f in schema.fields)]
        if extra:
            raise SchemaError(f"{where}: unexpected fields {extra[:10]}")


def _check_provenance(prov: dict, where: str, kind: str):
    missing = [k for k in PROVENANCE_KEYS if not prov.get(k)]
    if missing:
        raise SchemaError(f"{where}: provenance missing {missing}")
    if prov["kind"] != kind:
        raise SchemaError(f"{where}: provenance kind {prov['kind']} != {kind}")


def validate(path, kind: str) -> dict:
    """Validate an artifact against its schema; returns its provenance."""
    schema = SCHEMAS[kind]
    path = Path(path)
    where = f"{path} ({kind})"
    if schema.fmt == "parquet":
        df = read_table(path)
        _check_fields(schema, {c: df[c] for c in df.columns}, where)
        prov = read_table_provenance(path)
    elif schema.fmt == "npz":
        data = read_npz(path)
        _check_fields(schema, data, where)
        prov = npz_provenance(data)
    else:
        data = read_json(path)
        _check_fields(schema, data, where)
        prov = data.get("_provenance", {})
    _check_provenance(prov, where, kind)
    return prov


def schema_markdown() -> str:
    lines = [
        "# Data schema",
        "",
        "Generated from `henonda.io.SCHEMAS` (`henonda schema-doc > docs/data_schema.md`);",
        "a test fails if this file and the code disagree. Paths are relative to",
        "`results/<preset>/`. Names with regex characters are column families",
        "(e.g. `fli_s\\d+` is `fli_s0`, `fli_s1`, ... at `tracking.sample_turns`).",
        "Lengths are in normalised coordinates (`norm.`), times in turns.",
        "",
        "Every file carries a provenance stamp with " +
        ", ".join(f"`{k}`" for k in PROVENANCE_KEYS) + ": in the Parquet schema",
        "metadata (key `henonda`), in the NPZ array `_provenance`, or under the JSON",
        "key `_provenance`.",
        "",
    ]
    for s in SCHEMAS.values():
        lines += [f"## `{s.path}` ({s.kind}, {s.fmt})", "", s.desc + ".", "",
                  "| Name | Type | Unit | Description |", "| --- | --- | --- | --- |"]
        for f in s.fields:
            name = f.name.replace("|", "\\|")
            lines.append(f"| `{name}` | {f.dtype} | {f.unit} | {f.desc.replace('|', '/')} |")
        lines.append("")
    return "\n".join(lines)


def validate_tree(results_dir) -> dict[str, int]:
    """Validate every artifact under ``results_dir`` whose path matches a schema."""
    root = Path(results_dir)
    globs = {
        "pairs": ["pairs.parquet"], "modulation": ["modulation.json"],
        "map_features": ["map_features.parquet"], "coarse": ["coarse/*.npz"],
        "orbits": ["orbits/*.parquet"], "labels": ["labels/*.npz"],
        "replicas": ["replicas/*.npz"], "long": ["long/*.npz"], "gold": ["gold/*.npz"],
        "generation_summary": ["generation_summary.json"],
        "targets": ["dataset/targets.parquet"], "transforms": ["dataset/transforms.json"],
        "predictions": ["predictions/fli_threshold.parquet", "predictions/lightgbm.parquet",
                        "predictions/survnet.parquet"],
        "da_predictions": ["predictions/knob.parquet", "predictions/knob_seed.parquet"],
        "angular_da": ["aggregate/angular_da.parquet"], "pair_da": ["aggregate/pair_da.parquet"],
        "calibration": ["aggregate/calibration.json"],
        "timehead": ["timehead/fits.parquet", "timehead/configs/*.parquet"],
        "experiment": ["report/E*.json"], "report": ["report/metrics.json"],
        "bench": ["bench.json"], "estimate": ["estimate.json"],
    }
    counts = {}
    for kind, pats in globs.items():
        files = [p for pat in pats for p in sorted(root.glob(pat))]
        for f in files:
            validate(f, kind)
        if files:
            counts[kind] = len(files)
    return counts
