"""Pydantic configuration schema, presets and config hashing.

The schema defaults are the ``full`` preset; the YAML presets in ``configs/``
override what differs. A config is identified by :func:`config_hash`, the
SHA-256 of its canonical JSON dump together with the modulation spectrum read
from ``modulation.file``, so that changing any field or any eps_k/Omega_k
changes the hash.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

REPO_ROOT = Path(__file__).resolve().parents[2]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=False)


Range = tuple[float, float]


class ModulationCfg(_Strict):
    file: str = "configs/modulation_gst1998.yaml"
    # Overall amplitude eps: 0 with probability p_zero, else 2^u, u ~ U(log2_range)
    eps_p_zero: float = Field(0.2, ge=0, le=1)
    eps_log2_range: Range = (0.0, 6.0)


class SpaceCfg(_Strict):
    """Exploration space of families A and B (plan, "Exploration space")."""

    tune_range: Range = (0.15, 0.35)
    heldout_box: Range = (0.30, 0.33)
    sextupole: float = 2.0
    sextupole_scale_range_b: Range = (0.5, 1.5)
    octupole_mu_range: Range = (-0.5, 0.5)
    n_elements_b: list[int] = [2, 4, 8]
    error_sigma_rel: float = 0.05


class FamiliesCfg(_Strict):
    n_configs_a: int = Field(200, ge=1)
    n_configs_b: int = Field(200, ge=1)
    seeds_per_config: int = Field(4, ge=1)


class OODCfg(_Strict):
    """Out-of-distribution families, each ``n_configs x seeds_per_config`` pairs."""

    n_configs: dict[Literal["tune_box", "strong_mod", "fresh_seeds", "new_element"], int] = {
        "tune_box": 13,
        "strong_mod": 13,
        "fresh_seeds": 13,
        "new_element": 13,
    }
    seeds_per_config: int = Field(4, ge=1)
    strong_mod_log2_range: Range = (6.0, 7.0)
    bb_tune_shift_range: Range = (0.002, 0.01)
    # Surrogate long-range beam-beam: separation in normalised units and the
    # highest multipole order kept in the expansion
    bb_separation_range: Range = (1.5, 3.0)
    bb_max_order: int = Field(8, ge=2)


class SplitCfg(_Strict):
    train: float = 0.7
    val: float = 0.1
    cal: float = 0.1
    test: float = 0.1

    @model_validator(mode="after")
    def _sum_to_one(self):
        if abs(self.train + self.val + self.cal + self.test - 1) > 1e-9:
            raise ValueError("split fractions must sum to 1")
        return self


class GridCfg(_Strict):
    n_angles: int = Field(22, ge=1)
    coarse_n_radii: int = Field(40, ge=2)
    coarse_r_max: float = 1.0
    band_n_radii: int = Field(55, ge=1)
    band_range: Range = (0.5, 1.05)
    deep_n_radii: int = Field(5, ge=0)
    deep_range: Range = (0.1, 0.45)
    loss_radius: float = 100.0


class TrackingCfg(_Strict):
    coarse_turns: int = 1_000
    feature_turns: int = 10_000
    label_turns: int = 1_000_000
    label_chunks: int = 10
    sample_turns: list[int] = [1_000, 3_000, 10_000]
    rem_turns: list[int] = [1_000, 10_000]
    fma_window: int = 4_999
    n_ghosts: int = 4
    displacement: float = 1e-8
    renorm_every: int = 10
    monitor_every: int = 10

    @model_validator(mode="after")
    def _consistent(self):
        if self.label_turns % self.label_chunks:
            raise ValueError("label_turns must be a multiple of label_chunks")
        if max(self.sample_turns) != self.feature_turns:
            raise ValueError("the last sample turn must equal feature_turns")
        if max(self.rem_turns) > self.feature_turns:
            raise ValueError("rem_turns must not exceed feature_turns")
        if 2 * self.fma_window + 1 > self.feature_turns:
            raise ValueError("2 fma_window + 1 must not exceed feature_turns")
        if self.feature_turns % self.monitor_every:
            raise ValueError("feature_turns must be a multiple of monitor_every")
        return self


class ReplicaCfg(_Strict):
    fraction: float = 0.01  # of the band orbits nearest the boundary
    n_orbits: int | None = None  # overrides fraction when set
    copies: int = 8
    rel_displacement: float = 1e-12


class LongCfg(_Strict):
    fraction_ab: float = 0.25  # of A and B pairs, test split first
    fraction_ood: float = 1.0  # of each out-of-distribution family
    n_pairs: int | None = None  # overrides both fractions when set
    turns: int = 100_000_000
    chunk_turns: int = 1_000_000


class GoldCfg(_Strict):
    n_pairs: int = 20
    turns: int = 1_000_000_000
    chunk_turns: int = 10_000_000


class DatasetCfg(_Strict):
    n_bins: int = 12  # log-spaced between feature_turns and label_turns
    # regular expressions of the orbit features given to the models; None = every indicator
    # (henonda.dataset.ORBIT_FEATURE_PATTERNS)
    orbit_features: list[str] | None = None
    # clip every standardised input to the range it has in the training split, so that a
    # value never seen in training (e.g. a resonance term that vanishes) is not extrapolated
    clip_to_train: bool = False


class TrainCfg(_Strict):
    seed: int = 0
    lgbm_rounds: int = 500
    lgbm_early_stopping: int = 25
    lgbm_num_leaves: int = 31
    net_epochs: int = 40
    net_ensemble: int = 5
    net_lr: float = 3e-4
    net_weight_decay: float = 1e-2
    net_batch_lines: int = 64
    net_d_model: int = 64
    net_heads: int = 4
    net_layers: int = 2
    net_dropout: float = 0.1
    net_lambda_da: float = 0.1
    # DA in the loss: expected connected radius of independent orbits ("product") or of
    # nested ones, sum of dr times the running minimum of the survival ("runmin")
    net_da_loss: Literal["product", "runmin"] = "product"
    knob_epochs: int = 300
    knob_hidden: int = 64


class TimeHeadCfg(_Strict):
    # DA models of PRAB 22, 104003 (2019): Model 2 (Eq. 20, N0 = 1) and Model 4 (Eq. 23)
    models: list[Literal["model2", "model4"]] = ["model2", "model4"]
    primary: Literal["model2", "model4"] = "model4"  # used by the go/no-go criterion G4
    lam: float = 0.5
    chains: int = 2
    warmup: int = 500
    draws: int = 500
    target_turns: list[int] = [10_000_000, 100_000_000, 1_000_000_000]


class EvaluateCfg(_Strict):
    conformal_alpha: float = 0.1
    # how per-orbit survival probabilities become a DA (henonda.aggregate.connected_da)
    da_readout: Literal["product", "runmin"] = "product"
    false_accept_quantile: float = 0.2
    # Go/no-go thresholds (provisional, see docs/assumptions.md)
    go_ibs_margin: float = 0.0  # survival net IBS must be below LightGBM IBS - margin
    go_da_mae_over_floor: float = 2.0  # angular DA MAE <= factor x replica floor (+ grid step)
    go_coverage_tolerance: float = 0.05  # |coverage - (1 - alpha)| <= tolerance
    go_timehead_ratio: float = 1.5  # time-head error at the last target <= ratio x comparator


class BenchCfg(_Strict):
    particles: list[int] = [1_000, 10_000, 100_000]
    processes: list[int] = [1, 2, 4, 8]
    turns: int = 1_000
    indicator_turns: int = 1_000
    modes: list[str] = ["plain", "fli", "rem", "fma", "all"]
    # estimator: fraction of band orbits still alive in long runs (cost model)
    survival_fraction: float = 0.6
    train_hours: float = 6.0  # rough allowance for training, time head and evaluation


class ComputeCfg(_Strict):
    omp_threads: int = 1  # per job; Snakemake runs jobs in parallel
    max_days: float = 3.0
    cores_target: int = 24


class StudyConfig(_Strict):
    name: str = "full"
    global_seed: int = 20261007
    context: Literal["cpu", "cupy"] = "cpu"
    results_root: str = "results"
    modulation: ModulationCfg = ModulationCfg()
    space: SpaceCfg = SpaceCfg()
    families: FamiliesCfg = FamiliesCfg()
    ood: OODCfg = OODCfg()
    split: SplitCfg = SplitCfg()
    grid: GridCfg = GridCfg()
    tracking: TrackingCfg = TrackingCfg()
    replicas: ReplicaCfg = ReplicaCfg()
    long: LongCfg = LongCfg()
    gold: GoldCfg = GoldCfg()
    dataset: DatasetCfg = DatasetCfg()
    train: TrainCfg = TrainCfg()
    timehead: TimeHeadCfg = TimeHeadCfg()
    evaluate: EvaluateCfg = EvaluateCfg()
    bench: BenchCfg = BenchCfg()
    compute: ComputeCfg = ComputeCfg()

    @model_validator(mode="after")
    def _horizons(self):
        if self.long.turns <= self.tracking.label_turns:
            raise ValueError("long.turns must exceed tracking.label_turns")
        if self.gold.turns <= self.long.turns:
            raise ValueError("gold.turns must exceed long.turns")
        if self.long.turns % self.long.chunk_turns or self.gold.turns % self.gold.chunk_turns:
            raise ValueError("long/gold turns must be multiples of their chunk_turns")
        return self

    @property
    def results_dir(self) -> Path:
        return Path(self.results_root) / self.name

    def modulation_spec(self) -> dict:
        return load_modulation_file(self.modulation.file)


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = REPO_ROOT / path
    return path


def load_modulation_file(path: str | Path) -> dict:
    """Read and validate the eps_k / Omega_k file (rad per turn)."""
    import math

    with open(_resolve(path)) as fh:
        data = yaml.safe_load(fh)
    lines = data.get("lines") or []
    if not lines:
        raise ValueError(f"{path}: no modulation lines")
    eps_k, omega_k = [], []
    for ii, ll in enumerate(lines):
        if ll.get("eps_k") is None or ll.get("Omega_k") is None:
            raise ValueError(f"{path}: line {ii} has a null eps_k or Omega_k")
        eps_k.append(float(ll["eps_k"]))
        omega_k.append(float(ll["Omega_k"]))
    unit = data.get("frequency_unit", "rad_per_turn")
    if unit == "hz":
        frev = data.get("revolution_frequency_hz")
        if not frev:
            raise ValueError(f"{path}: frequency_unit hz needs revolution_frequency_hz")
        omega_k = [2 * math.pi * ff / float(frev) for ff in omega_k]
    elif unit != "rad_per_turn":
        raise ValueError(f"{path}: unknown frequency_unit {unit!r}")
    return {
        "eps_k": eps_k,
        "Omega_k": omega_k,
        "table_length_turns": int(data["table_length_turns"]),
        "reference": data.get("reference", ""),
    }


def _deep_update(base: dict, upd: dict) -> dict:
    out = dict(base)
    for kk, vv in upd.items():
        if isinstance(vv, dict) and isinstance(out.get(kk), dict):
            out[kk] = _deep_update(out[kk], vv)
        else:
            out[kk] = vv
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> StudyConfig:
    """Load a preset YAML (or the defaults) and apply nested overrides."""
    data: dict = {}
    if path is not None:
        with open(_resolve(path)) as fh:
            data = yaml.safe_load(fh) or {}
    if overrides:
        data = _deep_update(data, overrides)
    cfg = StudyConfig.model_validate(data)
    cfg.modulation_spec()  # fail early on a bad modulation file
    return cfg


def hash_payload(config_dump: dict, modulation: dict, length: int = 16) -> str:
    """SHA-256 of the canonical JSON of a config dump and its modulation spectrum."""
    payload = {"config": config_dump, "modulation": modulation}
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:length]


def config_hash(cfg: StudyConfig, length: int = 16) -> str:
    return hash_payload(cfg.model_dump(mode="json"), cfg.modulation_spec(), length)


PRESETS = ("smoke", "stage0", "reduced", "full")


def preset_path(name: str) -> Path:
    return REPO_ROOT / "configs" / f"{name}.yaml"
