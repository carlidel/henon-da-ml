"""Dataset assembly: survival bins, censoring, transforms and leakage checks.

* Orbits lost before ``feature_turns`` are labelled by the short run and
  excluded from training (``early_lost``); they still count as lost when DA
  is aggregated.
* Survival targets: ``n_bins`` log-spaced bins with edges e_0 = feature_turns
  ... e_K = label_turns (``track.survival_edges``), horizons t_k = e_(k+1).
  An orbit lost at T in [e_k, e_(k+1)) has ``bin_index = k``; one censored
  at the label horizon has ``bin_index = K``. ``surv_k = 1[T >= t_k]``.
* Features: heavy-tailed columns enter as log10 (with floors, including the
  finite-difference floors of SALI/GALI); NaN becomes 0 with a mask channel;
  standardisation uses the training split only (near-constant columns are
  only centred) and standardised values are clipped to +-10.
* Knobs (design tunes, eps knob, seed index, M, family flags, beam-beam
  strength) never enter the survival model; the map encoder sees only
  map-derived quantities and eps.

Artifacts: ``dataset/targets.parquet`` (one row per orbit) and
``dataset/transforms.json`` (feature lists, floors, train statistics). The
feature matrices are rebuilt on the fly by :func:`load_lines`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from henonda.config import StudyConfig
from henonda.design import SPLITS
from henonda.indicators import FLOORS
from henonda.track import survival_edges

# (regex, floor) of columns transformed as log10(max(x, floor))
LOG_RULES = [
    (r"sali_s\d+", FLOORS["sali"]),
    (r"gali2_s\d+", FLOORS["gali2"]),
    (r"gali3_s\d+", FLOORS["gali3"]),
    (r"gali4_s\d+", FLOORS["gali4"]),
    (r"rem_h\d+", 1e-17),
    (r"fli_n_s\d+", 1e-8),
    (r"fli_birkhoff_s\d+", 1e-8),
    (r"lyap_slope", 1e-8),
    (r"res_dist", 1e-12),
    (r"stat_rho_max_ratio", 1.0),
    (r"stat_j[xy]_maxmin", 1.0),
    (r"stat_j[xy]_relstd", 1e-16),
    (r"mf_res_dist_\d+", 1e-12),
    (r"mf_rdt_\d{4}", 1e-16),
]
# standardised values are clipped to +-CLIP (robustness to out-of-distribution inputs)
CLIP = 10.0
# log10(1 + x) for nonnegative columns that can be 0
LOG1P_COLUMNS = ("mf_eps",)

ORBIT_FEATURE_PATTERNS = [
    r"fli_s\d+", r"fli_n_s\d+", r"fli_birkhoff_s\d+", r"sali_s\d+", r"gali[234]_s\d+",
    r"lyap_slope", r"rem_h\d+", "qx", "qy", "tune_diffusion", "fma_valid", "res_dist",
    "res_order", r"stat_rho_max_ratio", r"stat_j[xy]_relstd", r"stat_j[xy]_maxmin",
    "r", "alpha", "jx0", "jy0",
]
MAP_FEATURE_PATTERNS = [
    "mf_qx", "mf_qy", r"mf_res_dist_\d+", r"mf_detune_a(xx|xy|yx|yy)", "mf_detune_q0x",
    "mf_detune_q0y", r"mf_rdt_\d{4}", "mf_eps",
]
# Columns that are never NaN; every other feature gets a mask channel (fixed by
# design, not by which columns happen to contain NaN in the training split)
NEVER_NULL = {"r", "alpha", "jx0", "jy0", "fma_valid", "res_order", "mf_qx", "mf_qy", "mf_eps"}
NEVER_NULL_PATTERNS = (r"mf_res_dist_\d+", r"mf_rdt_\d{4}")


def nullable(col: str) -> bool:
    return col not in NEVER_NULL and not any(re.fullmatch(p, col) for p in NEVER_NULL_PATTERNS)


# Never model inputs (plan: knobs, seed index, M, element flags, beam-beam strength)
FORBIDDEN = {"qx_design", "qy_design", "eps", "seed_index", "n_elements", "family",
             "ood_family", "bb_tune_shift", "bb_separation", "sextupole", "octupole_mu",
             "phase_frac_x", "phase_frac_y", "config_code", "pair_index", "r_over_edge",
             "is_deep", "ind_lost_turn", "valid_s0"}


class DatasetLeakage(AssertionError):
    pass


def select_columns(columns, patterns) -> list[str]:
    out = []
    for pat in patterns:
        out += [c for c in columns if re.fullmatch(pat, c) and c not in out]
    return out


# ---------------------------------------------------------------- targets
def bin_targets(time, event, edges) -> tuple[np.ndarray, np.ndarray]:
    """(bin_index (N,), surv (N, K)) for right-censored times and K + 1 edges.

    Requires time >= edges[0] (early losses are excluded beforehand). Lost at
    T in [e_k, e_(k+1)) -> k; censored (or lost at T >= e_K) -> K.
    """
    time = np.asarray(time, dtype=np.int64)
    event = np.asarray(event, dtype=bool)
    edges = np.asarray(edges, dtype=np.int64)
    k_max = len(edges) - 1
    if np.any(time < edges[0]):
        raise ValueError("time below the first edge: exclude early losses first")
    k = np.searchsorted(edges, time, side="right") - 1
    k = np.where(event, np.minimum(k, k_max), k_max)
    surv = (time[:, None] >= edges[None, 1:]).astype(np.int8)
    return k.astype(np.int64), surv


# ---------------------------------------------------------------- transforms
def _log_floor(col: str):
    for pat, floor in LOG_RULES:
        if re.fullmatch(pat, col):
            return floor
    return None


def raw_transform(df: pd.DataFrame, columns) -> np.ndarray:
    """Column-wise log10 / log1p transforms (NaN preserved), float64 (N, F)."""
    out = np.empty((len(df), len(columns)))
    for j, c in enumerate(columns):
        v = df[c].to_numpy(dtype=float)
        floor = _log_floor(c)
        if floor is not None:
            with np.errstate(invalid="ignore"):
                v = np.log10(np.maximum(v, floor))  # NaN stays NaN
        elif c in LOG1P_COLUMNS:
            v = np.log10(1.0 + v)
        out[:, j] = v
    return out


def fit_transforms(train: pd.DataFrame, columns) -> dict:
    """Mean/std of the transformed training values (NaN ignored) and the mask list."""
    raw = raw_transform(train, columns)
    with np.errstate(invalid="ignore"):
        mean = np.nanmean(raw, axis=0)
        std = np.nanstd(raw, axis=0)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    # (near-)constant columns in the training split are only centred
    std = np.where(np.isfinite(std) & (std > 1e-6 * (1 + np.abs(mean))), std, 1.0)
    with np.errstate(invalid="ignore", all="ignore"):
        z = np.clip((raw - mean) / std, -CLIP, CLIP)
        lo, hi = np.nanmin(z, axis=0), np.nanmax(z, axis=0)
    return {"columns": list(columns), "mean": mean.tolist(), "std": std.tolist(),
            "mask_columns": [c for c in columns if nullable(c)],
            "log_floors": {c: _log_floor(c) for c in columns if _log_floor(c) is not None},
            # range of the standardised training values, used when clip_to_train is set
            "lo": np.where(np.isfinite(lo), lo, 0.0).tolist(),
            "hi": np.where(np.isfinite(hi), hi, 0.0).tolist(), "clip_to_train": False}


def apply_transforms(df: pd.DataFrame, spec: dict) -> tuple[np.ndarray, np.ndarray]:
    """(X float32 (N, F), M float32 (N, n_masks)): standardised, NaN -> 0, masks = 1 where NaN."""
    raw = raw_transform(df, spec["columns"])
    nan = np.isnan(raw)
    x = np.clip((raw - np.asarray(spec["mean"])) / np.asarray(spec["std"]), -CLIP, CLIP)
    if spec.get("clip_to_train"):
        x = np.clip(x, np.asarray(spec["lo"]), np.asarray(spec["hi"]))  # NaN stays NaN
    unmasked = nan & ~np.isin(spec["columns"], spec["mask_columns"])[None, :]
    if unmasked.any():
        bad = sorted({spec["columns"][j] for j in np.flatnonzero(unmasked.any(axis=0))})
        raise ValueError(f"NaN in columns without a mask channel: {bad}")
    x[nan] = 0.0
    idx = [spec["columns"].index(c) for c in spec["mask_columns"]]
    return x.astype(np.float32), nan[:, idx].astype(np.float32)


# ---------------------------------------------------------------- assembly
def orbit_frame(pair_row: dict, orbits: pd.DataFrame, labels: dict, feature_turns: int,
                edges) -> pd.DataFrame:
    """Orbit table of one pair joined with its labels and targets."""
    df = orbits.copy()
    if not np.array_equal(df.orbit_index.to_numpy(), np.arange(len(labels["lost_turn"]))):
        raise ValueError(f"{pair_row['pair_id']}: orbits and labels disagree")
    df["lost_turn"] = labels["lost_turn"]
    df["time"] = labels["time"]
    df["event"] = labels["event"]
    df["early_lost"] = labels["event"] & (labels["time"] < feature_turns)
    for key in ("config_id", "split", "ood_family", "family", "seed_index"):
        df[key] = pair_row[key]
    bins = np.full(len(df), -1, dtype=np.int64)
    surv = np.zeros((len(df), len(edges) - 1), dtype=np.int8)
    ok = ~df.early_lost.to_numpy()
    if ok.any():
        bins[ok], surv[ok] = bin_targets(df.time.to_numpy()[ok], df.event.to_numpy()[ok], edges)
    df["bin_index"] = bins
    for k in range(surv.shape[1]):
        df[f"surv_{k}"] = surv[:, k]
    return df


TARGET_COLUMNS = ["pair_id", "orbit_index", "angle_index", "radius_index", "r", "config_id",
                  "split", "ood_family", "family", "seed_index", "lost_turn", "time", "event",
                  "early_lost", "bin_index"]


def assemble(cfg: StudyConfig, pairs: pd.DataFrame, map_features: pd.DataFrame,
             read_orbits, read_labels) -> tuple[pd.DataFrame, dict]:
    """Targets table and transform spec. ``read_orbits(pair_id)`` and
    ``read_labels(pair_id)`` load the per-pair artifacts."""
    import logging

    from henonda.progress import Progress

    edges = survival_edges(cfg)
    frames = []
    prog = Progress("dataset: reading pairs", len(pairs), unit="pairs",
                    logger=logging.getLogger(__name__))
    for k, (_, row) in enumerate(pairs.iterrows()):
        frames.append(orbit_frame(row.to_dict(), read_orbits(row.pair_id),
                                  read_labels(row.pair_id), cfg.tracking.feature_turns, edges))
        prog.update(k + 1)
    full = pd.concat(frames, ignore_index=True)
    full = full.merge(map_features, on="pair_id", how="left", validate="many_to_one")
    orbit_cols = select_columns(full.columns, cfg.dataset.orbit_features or ORBIT_FEATURE_PATTERNS)
    map_cols = select_columns(map_features.columns, MAP_FEATURE_PATTERNS)
    train = full[(full.split == "train") & ~full.early_lost]
    spec = {
        "orbit": fit_transforms(train, orbit_cols),
        "map": fit_transforms(train.drop_duplicates("pair_id"), map_cols),
        "edges": [int(e) for e in edges],
        "horizons": [int(e) for e in edges[1:]],
        "feature_turns": cfg.tracking.feature_turns,
        "label_turns": cfg.tracking.label_turns,
        "n_train_orbits": int(len(train)),
        "n_train_pairs": int(train.pair_id.nunique()),
    }
    for part in ("orbit", "map"):
        spec[part]["clip_to_train"] = bool(cfg.dataset.clip_to_train)
    targets = full[TARGET_COLUMNS + [f"surv_{k}" for k in range(len(edges) - 1)]].copy()
    check_leakage(targets, spec, full)
    return targets, spec


def check_leakage(targets: pd.DataFrame, spec: dict, full: pd.DataFrame | None = None) -> None:
    """Configurations in one split only; no knob among the inputs; train-only statistics."""
    ab = targets[targets.split.isin(SPLITS)]
    n = ab.groupby("config_id").split.nunique()
    if (n > 1).any():
        raise DatasetLeakage(f"configuration in two splits: {list(n[n > 1].index)[:5]}")
    for part in ("orbit", "map"):
        bad = set(spec[part]["columns"]) & FORBIDDEN
        if bad:
            raise DatasetLeakage(f"forbidden model inputs: {sorted(bad)}")
    if full is not None:
        train = full[(full.split == "train") & ~full.early_lost]
        ref = fit_transforms(train, spec["orbit"]["columns"])
        if not np.allclose(ref["mean"], spec["orbit"]["mean"], equal_nan=True):
            raise DatasetLeakage("orbit standardisation not computed on the training split")
        if spec["n_train_orbits"] != len(train):
            raise DatasetLeakage("training row count mismatch")


# ---------------------------------------------------------------- model-ready lines
@dataclass
class Lines:
    """Radial lines (pair, angle) with orbits sorted by radius.

    Shapes: L lines, R orbits per line, F orbit features, G map features,
    K horizons.
    """

    pair_id: np.ndarray  # (L,)
    config_id: np.ndarray  # (L,)
    split: np.ndarray  # (L,)
    ood_family: np.ndarray  # (L,)
    seed_index: np.ndarray  # (L,)
    angle_index: np.ndarray  # (L,)
    x_orbit: np.ndarray  # (L, R, F + masks)
    x_map: np.ndarray  # (L, G + masks)
    r: np.ndarray  # (L, R)
    early_lost: np.ndarray  # (L, R) bool
    bin_index: np.ndarray  # (L, R) (-1 for early lost)
    surv: np.ndarray  # (L, R, K)
    time: np.ndarray  # (L, R)
    event: np.ndarray  # (L, R)

    def subset(self, mask) -> Lines:
        return Lines(**{k: v[mask] for k, v in self.__dict__.items()})

    def __len__(self):
        return len(self.pair_id)


def build_lines(frame: pd.DataFrame, spec: dict) -> Lines:
    """Model-ready radial lines from a merged orbit frame (orbits + targets + map features)."""
    frame = frame.sort_values(["pair_id", "angle_index", "radius_index"], kind="stable")
    xo, mo = apply_transforms(frame, spec["orbit"])
    per_pair = frame.drop_duplicates("pair_id")
    xm, mm = apply_transforms(per_pair, spec["map"])
    map_of = dict(zip(per_pair.pair_id, np.concatenate([xm, mm], axis=1)))
    n_r = int(frame.radius_index.max()) + 1
    n_l = len(frame) // n_r
    k = len(spec["horizons"])

    def lines(a):
        return np.asarray(a).reshape((n_l, n_r) + np.asarray(a).shape[1:])

    first = frame.iloc[::n_r]
    return Lines(
        pair_id=first.pair_id.to_numpy(), config_id=first.config_id.to_numpy(),
        split=first.split.to_numpy(), ood_family=first.ood_family.to_numpy(),
        seed_index=first.seed_index.to_numpy(), angle_index=first.angle_index.to_numpy(),
        x_orbit=lines(np.concatenate([xo, mo], axis=1)),
        x_map=np.stack([map_of[p] for p in first.pair_id]).astype(np.float32),
        r=lines(frame.r.to_numpy()), early_lost=lines(frame.early_lost.to_numpy()),
        bin_index=lines(frame.bin_index.to_numpy()),
        surv=lines(frame[[f"surv_{i}" for i in range(k)]].to_numpy()),
        time=lines(frame.time.to_numpy()), event=lines(frame.event.to_numpy()),
    )


def load_frame(results_dir, targets: pd.DataFrame, pair_ids=None) -> pd.DataFrame:
    """Merge orbits/*.parquet, map_features.parquet and the targets for some pairs."""
    from pathlib import Path

    from henonda.io import read_table

    root = Path(results_dir)
    pair_ids = list(targets.pair_id.unique()) if pair_ids is None else list(pair_ids)
    from henonda import archive

    if pair_ids and not (root / "orbits" / f"{pair_ids[0]}.parquet").exists() \
            and archive.archive_of(root) is not None:
        orb = archive.read_orbits_many(root, pair_ids)  # one read per column, not per pair
    else:
        orb = pd.concat([read_table(root / "orbits" / f"{p}.parquet") for p in pair_ids],
                        ignore_index=True)
    mf = read_table(root / "map_features.parquet")
    tg = targets[targets.pair_id.isin(pair_ids)]
    keep = [c for c in tg.columns if c not in orb.columns or c in ("pair_id", "orbit_index")]
    frame = orb.merge(tg[keep], on=["pair_id", "orbit_index"], how="inner", validate="one_to_one")
    return frame.merge(mf, on="pair_id", how="left", validate="many_to_one")


def load_lines(results_dir, targets: pd.DataFrame, spec: dict, pair_ids=None) -> Lines:
    return build_lines(load_frame(results_dir, targets, pair_ids), spec)
