"""Read the per-pair artifacts of a results directory from its HDF5 archive.

``workflow/pack_hdf5.py`` stacks the thousands of per-pair files of a preset
(``<stage>/<pair>.npz``, ``orbits/<pair>.parquet``) into one ``<preset>.h5``.
When that file sits in the results directory and a per-pair file is not on
disk, :func:`henonda.io.read_npz` and :func:`henonda.io.read_table` come here,
so the analysis runs unchanged on a results directory that holds only the
archive. What is returned is what the original file held (same arrays, dtypes
and provenance stamp; ``pack_hdf5.py verify`` checks this).

    results/<preset>/<preset>.h5          the archive
    results/<preset>/<stage>/<pair>.npz   resolved from /<stage>/<array>[row of the pair]
    results/<preset>/orbits/<pair>.parquet  resolved from /orbits/<column>[row of the pair]
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

NPZ_STAGES = ("coarse", "labels", "replicas", "long", "gold")
STAGES = NPZ_STAGES + ("orbits",)


def archive_of(results_dir) -> Path | None:
    """The archive of a results directory (``<name>.h5`` inside it), or None."""
    root = Path(results_dir)
    cand = root / f"{root.name}.h5"
    return cand if cand.is_file() else None


def locate(path) -> tuple[Path, str, str] | None:
    """(archive, stage, pair_id) of a per-pair file path that an archive can serve."""
    path = Path(path)
    stage = path.parent.name
    if stage not in STAGES or path.suffix != (".parquet" if stage == "orbits" else ".npz"):
        return None
    arch = archive_of(path.parent.parent)
    return (arch, stage, path.stem) if arch is not None else None


@lru_cache(maxsize=8)
def _open(path: str, mtime: float):
    import h5py

    # a chunk holds about a hundred pairs: a cache of a few chunks per dataset makes
    # reading the pairs one after the other as fast as reading them at once
    return h5py.File(path, "r", rdcc_nbytes=8 << 20)


def _file(arch: Path):
    return _open(str(arch), arch.stat().st_mtime)


@lru_cache(maxsize=64)
def _index(path: str, mtime: float, stage: str) -> dict:
    g = _open(path, mtime)[stage]
    return {p: i for i, p in enumerate(g["pair_id"].asstr()[:])}


@lru_cache(maxsize=64)
def _datasets(path: str, mtime: float, stage: str) -> dict:
    """The datasets of a stage, kept open so that their chunk caches survive between reads."""
    g = _open(path, mtime)[stage]
    return {k: g[k] for k in g}


def _stage(arch: Path, stage: str) -> dict:
    return _datasets(str(arch), arch.stat().st_mtime, stage)


def pair_ids(results_dir, stage: str) -> list[str]:
    """Pairs of a stage that the archive of ``results_dir`` holds (empty without archive)."""
    arch = archive_of(results_dir)
    if arch is None or stage not in _file(arch):
        return []
    return list(_index(str(arch), arch.stat().st_mtime, stage))


def has(path) -> bool:
    loc = locate(path)
    if loc is None:
        return False
    arch, stage, pair = loc
    return stage in _file(arch) and pair in _index(str(arch), arch.stat().st_mtime, stage)


def _row(arch: Path, stage: str, pair: str) -> int:
    idx = _index(str(arch), arch.stat().st_mtime, stage)
    if pair not in idx:
        raise FileNotFoundError(f"{stage}/{pair} is neither on disk nor in {arch}")
    return idx[pair]


def read_npz(path) -> dict:
    """The arrays of ``<stage>/<pair>.npz`` from the archive, with the provenance stamp."""
    arch, stage, pair = locate(path)
    g, d = _file(arch)[stage], _stage(arch, stage)
    i = _row(arch, stage, pair)
    out = {k: d[k][i] for k in json.loads(g.attrs["arrays"])}
    prov = d["_provenance"][i]
    out["_provenance"] = np.array(prov.decode() if isinstance(prov, bytes) else str(prov))
    return out


def read_orbits(path):
    """The table of ``orbits/<pair>.parquet`` from the archive."""
    import pandas as pd

    arch, stage, pair = locate(path)
    g, d = _file(arch)[stage], _stage(arch, stage)
    i = _row(arch, stage, pair)
    columns = json.loads(g.attrs["columns"])
    n = d[next(c for c in columns if c != "pair_id")].shape[1]
    return pd.DataFrame({c: (np.full(n, pair, dtype=object) if c == "pair_id" else d[c][i])
                         for c in columns})


def orbits_provenance(path) -> dict:
    arch, stage, pair = locate(path)
    text = _file(arch)[stage]["_provenance"].asstr()[_row(arch, stage, pair)]
    return json.loads(text) if text else {}


def read_orbits_many(results_dir, pairs) -> "pd.DataFrame":  # noqa: F821
    """Orbit tables of many pairs at once (one read per column instead of one per pair)."""
    import pandas as pd

    arch = archive_of(results_dir)
    g = _file(arch)["orbits"]
    rows = np.array([_row(arch, "orbits", p) for p in pairs])
    order = np.argsort(rows)
    columns = json.loads(g.attrs["columns"])
    n = g[next(c for c in columns if c != "pair_id")].shape[1]
    data = {}
    for c in columns:
        if c == "pair_id":
            data[c] = np.repeat(np.asarray(list(pairs), dtype=object), n)
        else:
            block = g[c][rows[order]]  # h5py wants increasing indices
            data[c] = block[np.argsort(order)].reshape(-1)
    return pd.DataFrame(data)


def progress_records(results_dir) -> list[dict]:
    """Job records (/meta/progress) of the archive of ``results_dir``; empty without archive."""
    arch = archive_of(results_dir)
    if arch is None or "meta/progress" not in _file(arch):
        return []
    g = _file(arch)["meta/progress"]
    if "id" not in g:
        return []
    cols = {k: (g[k].asstr()[:] if g[k].dtype.kind in "OS" else g[k][:]) for k in g}
    n = len(cols["id"])
    return [{k: (v[i].item() if hasattr(v[i], "item") else v[i]) for k, v in cols.items()}
            for i in range(n)]


def close_all() -> None:
    """Forget the open archives (after one was rewritten)."""
    _datasets.cache_clear()
    _open.cache_clear()
    _index.cache_clear()
