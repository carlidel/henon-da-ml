"""Exploration design: Sobol sampling, pairs table, splits and out-of-distribution families.

A *configuration* is one set of knobs (tunes, nonlinear strengths, number of
elements, modulation amplitude, optional beam-beam surrogate); a *pair* is one
configuration with one error realization (seed index). Everything here is a
pure function of the config: the same config always yields the same table.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import qmc

from henonda.config import StudyConfig

SPLITS = ("train", "val", "cal", "test")
OOD_FAMILIES = ("tune_box", "strong_mod", "fresh_seeds", "new_element")
# Integer codes that enter the random streams; never renumber
FAMILY_CODES = {"A": 1, "B": 2, "tune_box": 3, "strong_mod": 4, "fresh_seeds": 5, "new_element": 6}
CONFIG_PREFIX = {"A": "A", "B": "B", "tune_box": "T", "strong_mod": "S", "new_element": "N"}
_STREAMS = {"sobol": 1, "knobs": 2, "split": 3, "ood": 4, "long": 5, "gold": 6, "pair": 7, "errors": 8}


def rng(cfg_or_seed, *keys: int) -> np.random.Generator:
    """Generator seeded with (global seed, *keys)."""
    seed = cfg_or_seed.global_seed if isinstance(cfg_or_seed, StudyConfig) else int(cfg_or_seed)
    return np.random.default_rng(np.random.SeedSequence([seed, *[int(k) for k in keys]]))


def pair_rng(cfg: StudyConfig, pair_index: int) -> np.random.Generator:
    """Per-pair generator seeded with (global seed, pair id)."""
    return rng(cfg, _STREAMS["pair"], pair_index)


def error_rng(cfg: StudyConfig, config_code: int, seed_index: int) -> np.random.Generator:
    """Error-realization generator seeded with (global seed, configuration, seed index)."""
    return rng(cfg, _STREAMS["errors"], config_code, seed_index)


def sobol_tunes(n: int, lo: float, hi: float, seed: int, reject_box=None) -> np.ndarray:
    """First ``n`` points of a scrambled 2D Sobol sequence in [lo, hi]^2,
    skipping points inside ``reject_box = (a, b)`` (the square [a, b]^2)."""
    m = max(4, math.ceil(math.log2(max(n, 1) * 2 + 16)))
    while True:
        pts = qmc.Sobol(d=2, scramble=True, seed=seed).random_base2(m)
        pts = lo + (hi - lo) * pts
        if reject_box is not None:
            a, b = reject_box
            inside = np.all((pts >= a) & (pts <= b), axis=1)
            pts = pts[~inside]
        if len(pts) >= n:
            return pts[:n]
        m += 1


def sample_eps(gen: np.random.Generator, p_zero: float, log2_range) -> float:
    u = gen.uniform()
    if u < p_zero:
        gen.uniform()  # keep the stream length independent of the branch
        return 0.0
    return float(2.0 ** gen.uniform(*log2_range))


def _config_row(cfg: StudyConfig, family: str, index: int, qx: float, qy: float) -> dict:
    """Knobs of one configuration of family A or B (or an A-like OOD family)."""
    sp = cfg.space
    code = FAMILY_CODES[family] * 1_000_000 + index
    gen = rng(cfg, _STREAMS["knobs"], code)
    base = "B" if family == "B" else "A"
    if base == "A":
        n_el = 1
        sext = [sp.sextupole]
        mus = [float(gen.uniform(*sp.octupole_mu_range))]
        frac_x = [1.0]
        frac_y = [1.0]
    else:
        n_el = int(gen.choice(sp.n_elements_b))
        scales = gen.uniform(*sp.sextupole_scale_range_b, size=n_el)
        sext = list(sp.sextupole * scales / math.sqrt(n_el))
        mus = list(gen.uniform(*sp.octupole_mu_range, size=n_el) / math.sqrt(n_el))
        frac_x = list(gen.dirichlet(np.ones(n_el)))
        frac_y = list(gen.dirichlet(np.ones(n_el)))
    if family == "strong_mod":
        eps = float(2.0 ** gen.uniform(*cfg.ood.strong_mod_log2_range))
    else:
        eps = sample_eps(gen, cfg.modulation.eps_p_zero, cfg.modulation.eps_log2_range)
    bb_dq, bb_sep = 0.0, 0.0
    if family == "new_element":
        bb_dq = float(gen.uniform(*cfg.ood.bb_tune_shift_range))
        bb_sep = float(gen.uniform(*cfg.ood.bb_separation_range))
    return {
        "config_id": f"{CONFIG_PREFIX[family]}{index:04d}",
        "config_code": code,
        "family": base,
        "qx": float(qx),
        "qy": float(qy),
        "eps": eps,
        "n_elements": n_el,
        "sextupole": [float(v) for v in sext],
        "octupole_mu": [float(v) for v in mus],
        "phase_frac_x": [float(v) for v in frac_x],
        "phase_frac_y": [float(v) for v in frac_y],
        "bb_tune_shift": bb_dq,
        "bb_separation": bb_sep,
    }


def _assign_splits(cfg: StudyConfig, config_ids_by_family: dict[str, list[str]]) -> dict[str, str]:
    """Split configurations 70/10/10/10, all seeds of a configuration together.

    Configurations are shuffled within each family and interleaved (A, B, A,
    B, ...) so that every split holds both families in proportion; the counts
    use largest remainders with at least one configuration per split.
    """
    gen = rng(cfg, _STREAMS["split"])
    shuffled = [list(gen.permutation(ids)) for _, ids in sorted(config_ids_by_family.items())]
    order = []
    for ii in range(max(len(s) for s in shuffled)):
        order += [s[ii] for s in shuffled if ii < len(s)]
    n = len(order)
    fracs = np.array([getattr(cfg.split, s) for s in SPLITS])
    counts = np.floor(fracs * n).astype(int)
    rem = fracs * n - counts
    for jj in np.argsort(-rem, kind="stable")[: n - counts.sum()]:
        counts[jj] += 1
    if n >= len(SPLITS):
        for jj in range(len(SPLITS)):
            while counts[jj] == 0:
                donor = int(np.argmax(counts))
                counts[donor] -= 1
                counts[jj] += 1
    out, pos = {}, 0
    for split, cc in zip(SPLITS, counts):
        for cid in order[pos : pos + cc]:
            out[cid] = split
        pos += cc
    return out


def build_pairs(cfg: StudyConfig) -> pd.DataFrame:
    """The pairs table: one row per (configuration, error realization)."""
    sp, fam, ood = cfg.space, cfg.families, cfg.ood
    configs = []
    for family, n_cfg in (("A", fam.n_configs_a), ("B", fam.n_configs_b)):
        tunes = sobol_tunes(
            n_cfg, *sp.tune_range, seed=cfg.global_seed + FAMILY_CODES[family],
            reject_box=sp.heldout_box,
        )
        configs += [_config_row(cfg, family, ii, *tunes[ii]) for ii in range(n_cfg)]
    split_of = _assign_splits(
        cfg, {f: [c["config_id"] for c in configs if c["family"] == f] for f in ("A", "B")}
    )
    rows = []
    for c in configs:
        for s in range(fam.seeds_per_config):
            rows.append({**c, "seed_index": s, "split": split_of[c["config_id"]], "ood_family": ""})

    # Out-of-distribution families
    n_ood = ood.n_configs
    tb = sobol_tunes(
        n_ood["tune_box"], *sp.heldout_box, seed=cfg.global_seed + FAMILY_CODES["tune_box"]
    )
    tunes_a = sobol_tunes(
        n_ood["strong_mod"] + n_ood["new_element"], *sp.tune_range,
        seed=cfg.global_seed + 100 + FAMILY_CODES["strong_mod"], reject_box=sp.heldout_box,
    )
    ood_configs = [("tune_box", _config_row(cfg, "tune_box", ii, *tb[ii]))
                   for ii in range(n_ood["tune_box"])]
    ood_configs += [("strong_mod", _config_row(cfg, "strong_mod", ii, *tunes_a[ii]))
                    for ii in range(n_ood["strong_mod"])]
    off = n_ood["strong_mod"]
    ood_configs += [("new_element", _config_row(cfg, "new_element", ii, *tunes_a[off + ii]))
                    for ii in range(n_ood["new_element"])]
    for name, c in ood_configs:
        for s in range(ood.seeds_per_config):
            rows.append({**c, "seed_index": s, "split": "ood", "ood_family": name})
    # Fresh seeds: training configurations with new error realizations
    train_cfgs = [c for c in configs if split_of[c["config_id"]] == "train"]
    gen = rng(cfg, _STREAMS["ood"])
    n_fresh = min(n_ood["fresh_seeds"], len(train_cfgs))
    for ii in sorted(gen.choice(len(train_cfgs), size=n_fresh, replace=False)):
        c = train_cfgs[ii]
        for s in range(ood.seeds_per_config):
            rows.append({**c, "seed_index": fam.seeds_per_config + s, "split": "ood",
                         "ood_family": "fresh_seeds"})

    df = pd.DataFrame(rows)
    df["pair_id"] = [f"{c}_s{s}" for c, s in zip(df.config_id, df.seed_index)]
    df["pair_index"] = np.arange(len(df), dtype=np.int64)
    df["long"] = _select_long(cfg, df)
    df["gold"] = _select_gold(cfg, df)
    cols = ["pair_id", "pair_index", "config_id", "config_code", "seed_index", "family",
            "ood_family", "split", "qx", "qy", "eps", "n_elements", "sextupole", "octupole_mu",
            "phase_frac_x", "phase_frac_y", "bb_tune_shift", "bb_separation", "long", "gold"]
    df = df[cols]
    check_leakage(df, sp.heldout_box)
    return df


_PRIORITY = {"test": 0, "cal": 1, "val": 2, "train": 3}


def _select_long(cfg: StudyConfig, df: pd.DataFrame) -> np.ndarray:
    """Pairs whose label runs continue to ``long.turns``.

    A and B pairs are ranked test, cal, val, train (random within a split) so
    that held-out pairs get long labels first; out-of-distribution pairs are
    drawn per family.
    """
    gen = rng(cfg, _STREAMS["long"])
    sel = np.zeros(len(df), dtype=bool)
    ab = np.flatnonzero(df.split.isin(SPLITS).to_numpy())
    key = np.array([_PRIORITY[s] for s in df.split.iloc[ab]]) + gen.uniform(size=len(ab))
    ranked = ab[np.argsort(key, kind="stable")]
    if cfg.long.n_pairs is not None:
        sel[ranked[: cfg.long.n_pairs]] = True
        return sel
    sel[ranked[: math.ceil(cfg.long.fraction_ab * len(ab))]] = True
    for fam in OOD_FAMILIES:
        idx = np.flatnonzero((df.ood_family == fam).to_numpy())
        k = math.ceil(cfg.long.fraction_ood * len(idx))
        sel[gen.choice(idx, size=k, replace=False)] = True
    return sel


def _select_gold(cfg: StudyConfig, df: pd.DataFrame) -> np.ndarray:
    """Gold pairs: long A/B pairs stratified by eps (test split first)."""
    gen = rng(cfg, _STREAMS["gold"])
    sel = np.zeros(len(df), dtype=bool)
    cand = np.flatnonzero((df["long"] & df.split.isin(SPLITS)).to_numpy())
    test = cand[(df.split.iloc[cand] == "test").to_numpy()]
    if len(test) >= cfg.gold.n_pairs:
        cand = test
    n = min(cfg.gold.n_pairs, len(cand))
    if n == 0:
        return sel
    order = cand[np.argsort(df.eps.iloc[cand].to_numpy(), kind="stable")]
    for group in np.array_split(order, n):
        sel[gen.choice(group)] = True
    return sel


class LeakageError(AssertionError):
    pass


def check_leakage(df: pd.DataFrame, heldout_box=None) -> None:
    """Fail if any configuration appears in two splits, or held-out data leaks."""
    in_split = df[df.split.isin(SPLITS)]
    n_splits = in_split.groupby("config_id").split.nunique()
    if (n_splits > 1).any():
        raise LeakageError(f"configurations in two splits: {list(n_splits[n_splits > 1].index)}")
    if df.pair_id.duplicated().any():
        raise LeakageError("duplicate pair ids")
    ood = df[df.split == "ood"]
    if not ood.ood_family.isin(OOD_FAMILIES).all():
        raise LeakageError("OOD pair without a family")
    if (df[df.split != "ood"].ood_family != "").any():
        raise LeakageError("OOD family outside the ood split")
    fresh = ood[ood.ood_family == "fresh_seeds"]
    for cid, grp in fresh.groupby("config_id"):
        used = set(in_split[in_split.config_id == cid].seed_index)
        if used & set(grp.seed_index):
            raise LeakageError(f"fresh seeds of {cid} reuse a training seed")
        if (in_split[in_split.config_id == cid].split != "train").any():
            raise LeakageError(f"fresh seeds of {cid} come from a non-training configuration")
    other = ood[ood.ood_family != "fresh_seeds"]
    if set(other.config_id) & set(in_split.config_id):
        raise LeakageError("OOD configuration shares an id with A/B")
    if heldout_box is not None and heldout_violations(df, heldout_box):
        raise LeakageError("A/B configuration inside the held-out tune box")


def heldout_violations(df: pd.DataFrame, box) -> int:
    """Number of A/B pairs whose tunes fall inside the held-out box."""
    a, b = box
    ab = df[df.split.isin(SPLITS)]
    inside = (ab.qx >= a) & (ab.qx <= b) & (ab.qy >= a) & (ab.qy <= b)
    return int(inside.sum())


def write_pairs(cfg: StudyConfig, path) -> pd.DataFrame:
    """Build the pairs table and write it to Parquet."""
    from henonda import io

    df = build_pairs(cfg)
    io.write_table(df, path, cfg, kind="pairs")
    return df
