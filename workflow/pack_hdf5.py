"""Pack the generated data of a preset into one compressed HDF5 file, with the
files that say how the data was generated next to it.

    python workflow/pack_hdf5.py pack    results/reduced  archive/reduced
    python workflow/pack_hdf5.py verify  results/reduced  archive/reduced/reduced.h5
    python workflow/pack_hdf5.py unpack  archive/reduced/reduced.h5  restored/reduced [--pairs A0001_s0 ...]
    python workflow/pack_hdf5.py info    archive/reduced/reduced.h5
    python workflow/pack_hdf5.py bench   results/reduced            # compression options on a sample

The per-pair files of the pipeline (thousands of small ``.npz`` and
``.parquet`` files) are stacked over the pairs: every array of a stage becomes
one dataset with the pair as first axis. Nothing is rounded or dropped: the
packing is lossless and ``verify`` compares every array with the original
files; ``unpack`` writes the per-pair files back, so the pipeline can run on a
restored copy.

Layout of ``<preset>.h5``::

    /                      attributes: preset, config hash, commits, counts, complete, layout version
    /pairs/<column>        the pairs table, one dataset per column (list columns padded with NaN)
    /map_features/<column> the map features, one dataset per column
    /<stage>/pair_id       pairs present in this stage, in the order of the first axis
    /<stage>/pair_row      their row in /pairs
    /<stage>/<array>       (n_pairs, ...) for stage in coarse, labels, replicas, long, gold
    /orbits/<column>       (n_pairs, n_orbits) per column of the orbit tables
    /<stage>/_provenance   provenance stamp of every original file (JSON text)
    /meta/progress/...     one row per job: stage, id, start, end, seconds, host, context, status
    /meta/files/<name>     text of config.resolved.yaml, modulation.json, the data schema, ...

Side files written next to it (``pack``): ``config.resolved.yaml``,
``pairs.parquet``, ``map_features.parquet``, ``modulation.json``, the
modulation spectrum file, ``generation_summary.json`` when it exists,
``data_schema.md``, ``logs.tar.gz`` (every job log), ``MANIFEST.json`` (counts,
sizes, checksum of the HDF5 file, commits) and ``README.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import io as _io
import json
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
LAYOUT_VERSION = 1
NPZ_STAGES = ("coarse", "labels", "replicas", "long", "gold")
TEXT_FILES = ("config.resolved.yaml", "modulation.json", "generation_summary.json")
COMPRESSION = {"compression": "gzip", "compression_opts": 4, "shuffle": True}
CHUNK_BYTES = 1 << 20


def say(msg: str) -> None:
    print(f"[pack {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _h5():
    import h5py

    return h5py


def _str_dtype():
    return _h5().string_dtype(encoding="utf-8")


def _chunks(shape, itemsize):
    """About one megabyte per chunk along the pair axis, so that one pair reads fast."""
    if not shape or shape[0] == 0:
        return None
    row = max(1, int(np.prod(shape[1:], dtype=np.int64)) * itemsize)
    return (int(min(shape[0], max(1, CHUNK_BYTES // row))),) + tuple(shape[1:])


def _write(group, name, array, compression=None):
    array = np.asarray(array)
    if array.dtype.kind in "UO":
        return group.create_dataset(name, data=[str(x) for x in array.ravel()], dtype=_str_dtype(),
                                    compression="gzip", compression_opts=4)
    kw = dict(COMPRESSION if compression is None else compression)
    return group.create_dataset(name, data=array, chunks=_chunks(array.shape, array.dtype.itemsize),
                                **kw)


def _read_pairs(res: Path):
    import pandas as pd

    return pd.read_parquet(res / "pairs.parquet")


def _table_group(h5, name: str, df, provenance: str = "") -> None:
    """A DataFrame as one dataset per column; list columns padded with NaN to the longest."""
    g = h5.create_group(name)
    g.attrs["columns"] = json.dumps(list(df.columns))
    g.attrs["provenance"] = provenance
    lists = []
    for col in df.columns:
        v = df[col]
        first = v.iloc[0] if len(v) else None
        if isinstance(first, (list, np.ndarray)):
            width = max(len(x) for x in v)
            arr = np.full((len(v), width), np.nan)
            for i, x in enumerate(v):
                arr[i, : len(x)] = np.asarray(x, float)
            _write(g, col, arr)
            _write(g, f"{col}__len", np.array([len(x) for x in v], dtype=np.int64))
            lists.append(col)
        elif v.dtype.kind in "OUS" or str(v.dtype).startswith(("str", "string")):
            _write(g, col, v.astype(str).to_numpy(dtype=object))
        else:
            _write(g, col, v.to_numpy())
    g.attrs["list_columns"] = json.dumps(lists)


def _table_frame(g):
    import pandas as pd

    lists = set(json.loads(g.attrs["list_columns"]))
    out = {}
    for col in json.loads(g.attrs["columns"]):
        d = g[col][()]
        if col in lists:
            n = g[f"{col}__len"][()]
            out[col] = [row[:k].tolist() for row, k in zip(d, n)]
        elif d.dtype.kind in "OS":
            out[col] = [x.decode() if isinstance(x, bytes) else x for x in d]
        else:
            out[col] = d
    return pd.DataFrame(out)


def _npz_provenance(d) -> str:
    return str(d["_provenance"]) if "_provenance" in d.files else ""


def _parquet_provenance(path: Path) -> str:
    import pyarrow.parquet as pq

    md = pq.read_schema(path).metadata or {}
    return md.get(b"henonda", b"").decode()


# ---------------------------------------------------------------- pack
def pack_npz_stage(h5, res: Path, stage: str, pair_ids, row_of, compression=None) -> int:
    present = [p for p in pair_ids if (res / stage / f"{p}.npz").exists()]
    g = h5.create_group(stage)
    _write(g, "pair_id", np.array(present, dtype=object))
    _write(g, "pair_row", np.array([row_of[p] for p in present], dtype=np.int64))
    if not present:
        return 0
    stacks, prov = {}, []
    for p in present:
        d = np.load(res / stage / f"{p}.npz", allow_pickle=False)
        prov.append(_npz_provenance(d))
        for k in d.files:
            if k != "_provenance":
                stacks.setdefault(k, []).append(d[k])
    g.attrs["arrays"] = json.dumps(list(stacks))
    for k, parts in stacks.items():
        shapes = {a.shape for a in parts}
        if len(shapes) != 1:
            raise ValueError(f"{stage}/{k}: arrays of different shapes {sorted(shapes)[:3]}")
        _write(g, k, np.stack(parts), compression)
    _write(g, "_provenance", np.array(prov, dtype=object))
    return len(present)


def pack_orbits(h5, res: Path, pair_ids, row_of, compression=None) -> int:
    import pandas as pd

    present = [p for p in pair_ids if (res / "orbits" / f"{p}.parquet").exists()]
    g = h5.create_group("orbits")
    _write(g, "pair_id", np.array(present, dtype=object))
    _write(g, "pair_row", np.array([row_of[p] for p in present], dtype=np.int64))
    if not present:
        return 0
    first = pd.read_parquet(res / "orbits" / f"{present[0]}.parquet")
    columns = [c for c in first.columns if c != "pair_id"]
    g.attrs["columns"] = json.dumps(list(first.columns))
    g.attrs["dtypes"] = json.dumps({c: str(first[c].dtype) for c in columns})
    stacks = {c: np.empty((len(present), len(first)), dtype=first[c].to_numpy().dtype) for c in columns}
    prov = []
    for i, p in enumerate(present):
        path = res / "orbits" / f"{p}.parquet"
        df = first if i == 0 else pd.read_parquet(path)
        if len(df) != len(first) or list(df.columns) != list(first.columns):
            raise ValueError(f"orbits/{p}: table layout differs from the first pair")
        if not (df.pair_id == p).all():
            raise ValueError(f"orbits/{p}: pair_id column does not match the file name")
        for c in columns:
            stacks[c][i] = df[c].to_numpy()
        prov.append(_parquet_provenance(path))
        if (i + 1) % 400 == 0:
            say(f"orbits: {i + 1}/{len(present)} pairs read")
    for c in columns:
        _write(g, c, stacks[c], compression)
    _write(g, "_provenance", np.array(prov, dtype=object))
    return len(present)


def pack_progress(h5, res: Path) -> int:
    rows = []
    for f in sorted((res / "progress").glob("*/*.json")) if (res / "progress").is_dir() else []:
        try:
            rows.append(json.loads(f.read_text()))
        except json.JSONDecodeError:
            continue
    g = h5.require_group("meta").create_group("progress")
    if not rows:
        return 0
    for key, kind in (("stage", str), ("id", str), ("host", str), ("context", str), ("status", str),
                      ("start", float), ("end", float), ("seconds", float)):
        vals = [r.get(key, "" if kind is str else np.nan) for r in rows]
        _write(g, key, np.array(vals, dtype=object) if kind is str else np.array(vals, float))
    return len(rows)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _git(*args) -> str:
    import subprocess

    try:
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return ""


README = """# {preset}: generated data of the Henon exploration study

`{preset}.h5` holds every generated artifact of the preset `{preset}` in one
HDF5 file (layout version {version}): the pairs table, the map features, and
for every pair the coarse scan, the orbit table (indicators and statistics),
the labels, the replicas and, for the pairs that have them, the long and gold
labels. Arrays are stacked over the pairs (first axis) and compressed with
gzip (lossless, readable by any HDF5 library).

Counts: {counts}. Complete: {complete}.

| Path | Content |
| --- | --- |
| `/pairs/<column>`, `/map_features/<column>` | one row per pair |
| `/<stage>/pair_id`, `/<stage>/pair_row` | pairs of the stage, and their row in `/pairs` |
| `/<stage>/<array>` | arrays of `docs/data_schema.md` with the pair as first axis (`coarse`, `labels`, `replicas`, `long`, `gold`) |
| `/orbits/<column>` | (pairs, orbits) per column of the orbit tables |
| `/<stage>/_provenance` | provenance stamp of every original file |
| `/meta/progress/*` | one row per job: stage, pair, start, end, seconds, host, status |
| `/meta/files/*` | text of the configuration and description files |

```python
import h5py
with h5py.File("{preset}.h5") as f:
    i = list(f["labels/pair_id"].asstr()).index("A0001_s0")
    lost_turn = f["labels/lost_turn"][i]          # (n_orbits,)
    fli = f["orbits/fli_birkhoff_s2"][i]          # (n_orbits,)
```

Next to the file: `config.resolved.yaml` (every setting), `pairs.parquet` and
`map_features.parquet` (the two tables as the pipeline wrote them),
`modulation.json` and the modulation spectrum, `generation_summary.json`
(when the run finished), `data_schema.md` (every array and column),
`logs.tar.gz` (the log of every job) and `MANIFEST.json` (counts, sizes,
SHA-256 of the HDF5 file, commits of the study and of xtrack).

The analysis does not need the per-pair files back: when `{preset}.h5` sits in
`results/{preset}/` next to `pairs.parquet` and `map_features.parquet`, the
pipeline reads every per-pair artifact from it (`henonda.archive`), and the
workflow rules depend on this one file instead of on thousands of them.

`python workflow/pack_hdf5.py unpack {preset}.h5 <dir>` writes the per-pair
files back as the pipeline expects them; `verify` compares the file with a
results directory array by array.
"""


def pack(args) -> int:
    import shutil

    h5py = _h5()
    res, out = Path(args.results).resolve(), Path(args.out).resolve()
    if not (res / "pairs.parquet").exists():
        raise SystemExit(f"{res} is not a results directory (no pairs.parquet)")
    out.mkdir(parents=True, exist_ok=True)
    pairs = _read_pairs(res)
    preset = res.name
    target = out / f"{preset}.h5"
    tmp = target.with_suffix(".h5.partial")
    pair_ids = list(pairs.pair_id)
    row_of = {p: i for i, p in enumerate(pair_ids)}
    expected = {"coarse": len(pairs), "orbits": len(pairs), "labels": len(pairs),
                "replicas": len(pairs), "long": int(pairs["long"].sum()),
                "gold": int(pairs["gold"].sum())}
    if args.stages:  # a results folder that never had some stages (e.g. a tune scan)
        expected = {k: (v if k in args.stages else 0) for k, v in expected.items()}
    counts = {}
    t0 = time.time()
    with h5py.File(tmp, "w") as h5:
        _table_group(h5, "pairs", pairs, _parquet_provenance(res / "pairs.parquet"))
        mf = res / "map_features.parquet"
        if mf.exists():
            import pandas as pd

            _table_group(h5, "map_features", pd.read_parquet(mf), _parquet_provenance(mf))
        for stage in NPZ_STAGES:
            counts[stage] = pack_npz_stage(h5, res, stage, pair_ids, row_of)
            say(f"{stage}: {counts[stage]} of {expected[stage]} pairs")
            if stage == "coarse":
                counts["orbits"] = pack_orbits(h5, res, pair_ids, row_of)
                say(f"orbits: {counts['orbits']} of {expected['orbits']} pairs")
        n_prog = pack_progress(h5, res)
        files = h5.require_group("meta").create_group("files")
        texts = {name: (res / name).read_text() for name in TEXT_FILES if (res / name).exists()}
        schema = REPO / "docs" / "data_schema.md"
        if schema.exists():
            texts["data_schema.md"] = schema.read_text()
        for name, text in texts.items():
            files.create_dataset(name, data=text, dtype=_str_dtype())
        prov = json.loads(h5["labels/_provenance"].asstr()[0]) if counts.get("labels") else {}
        complete = counts == expected
        h5.attrs.update({
            "layout_version": LAYOUT_VERSION, "preset": preset,
            "config_hash": prov.get("config_hash", ""), "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "counts": json.dumps(counts), "expected": json.dumps(expected), "complete": bool(complete),
            "packer_commit": _git("rev-parse", "HEAD"), "n_progress_records": n_prog})
    tmp.replace(target)

    for name in TEXT_FILES + ("pairs.parquet", "map_features.parquet"):
        if (res / name).exists():
            shutil.copy2(res / name, out / name)
    cfg_text = (res / "config.resolved.yaml").read_text() if (res / "config.resolved.yaml").exists() else ""
    if cfg_text:
        import yaml

        mod_file = (yaml.safe_load(cfg_text).get("modulation") or {}).get("file")
        if mod_file and (REPO / mod_file).exists():
            shutil.copy2(REPO / mod_file, out / Path(mod_file).name)
    if (REPO / "docs" / "data_schema.md").exists():
        shutil.copy2(REPO / "docs" / "data_schema.md", out / "data_schema.md")
    n_logs = 0
    if (res / "logs").is_dir() and not args.no_logs:
        with tarfile.open(out / "logs.tar.gz", "w:gz") as tar:
            for f in sorted((res / "logs").rglob("*.log")):
                tar.add(f, arcname=str(Path("logs") / f.relative_to(res / "logs")))
                n_logs += 1
    originals = sum(f.stat().st_size for s in list(NPZ_STAGES) + ["orbits"]
                    for f in (res / s).glob("*") if f.is_file())
    stamps = set()
    with h5py.File(target) as h5:
        for stage in list(NPZ_STAGES) + ["orbits"]:
            if "_provenance" in h5[stage]:
                for s in h5[stage]["_provenance"].asstr()[:]:
                    try:
                        d = json.loads(s)
                        stamps.add((d.get("study_commit", ""), d.get("xtrack_commit", "")))
                    except json.JSONDecodeError:
                        pass
    manifest = {
        "preset": preset, "layout_version": LAYOUT_VERSION, "file": target.name,
        "sha256": _sha256(target), "bytes": target.stat().st_size, "original_bytes": originals,
        "original_files": int(sum(counts.values())), "counts": counts, "expected": expected,
        "complete": bool(counts == expected), "config_hash": prov.get("config_hash", ""),
        "study_commits": sorted({s for s, _ in stamps}), "xtrack_commits": sorted({x for _, x in stamps}),
        "packer_commit": _git("rev-parse", "HEAD"), "n_job_logs": n_logs,
        "n_progress_records": n_prog, "compression": "gzip level 4 with byte shuffle",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "source": str(res)}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    (out / "README.md").write_text(README.format(
        preset=preset, version=LAYOUT_VERSION, complete="yes" if manifest["complete"] else
        "NO (the generation was not finished when the file was written)",
        counts=", ".join(f"{k} {v}/{expected[k]}" for k, v in counts.items())))
    say(f"{target}: {target.stat().st_size / 1e6:.0f} MB from {originals / 1e6:.0f} MB in "
        f"{manifest['original_files']} files, {time.time() - t0:.0f} s"
        + ("" if manifest["complete"] else "  [INCOMPLETE: " + ", ".join(
            f"{k} {counts[k]}/{expected[k]}" for k in counts if counts[k] != expected[k]) + "]"))
    return 0


# ---------------------------------------------------------------- verify / unpack
def _same(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return bool(np.array_equal(a, b, equal_nan=a.dtype.kind == "f"))


def verify(args) -> int:
    import pandas as pd

    h5py = _h5()
    res = Path(args.results).resolve()
    bad, checked = [], 0
    with h5py.File(args.file) as h5:
        if not _table_frame(h5["pairs"]).equals(_read_pairs(res).reset_index(drop=True)):
            pairs_a, pairs_b = _table_frame(h5["pairs"]), _read_pairs(res)
            for c in pairs_b.columns:
                same = all(np.array_equal(np.asarray(x), np.asarray(y)) if isinstance(y, (list, np.ndarray))
                           else (x == y or (x != x and y != y)) for x, y in zip(pairs_a[c], pairs_b[c]))
                if not same:
                    bad.append(f"pairs/{c}")
        for stage in NPZ_STAGES:
            g = h5[stage]
            ids = list(g["pair_id"].asstr()[:])
            on_disk = {f.stem for f in (res / stage).glob("*.npz")} if (res / stage).is_dir() else set()
            if set(ids) != on_disk:
                bad.append(f"{stage}: {len(on_disk - set(ids))} files not in the archive, "
                           f"{len(set(ids) - on_disk)} archive entries without a file")
            names = json.loads(g.attrs["arrays"]) if ids else []
            data = {k: g[k][()] for k in names}
            prov = g["_provenance"].asstr()[:] if ids else []
            for i, p in enumerate(ids):
                if p not in on_disk:
                    continue
                d = np.load(res / stage / f"{p}.npz", allow_pickle=False)
                if set(d.files) - {"_provenance"} != set(names):
                    bad.append(f"{stage}/{p}: array names differ")
                    continue
                for k in names:
                    if not _same(data[k][i], d[k]):
                        bad.append(f"{stage}/{p}/{k}")
                if _npz_provenance(d) != prov[i]:
                    bad.append(f"{stage}/{p}/_provenance")
                checked += 1
        g = h5["orbits"]
        ids = list(g["pair_id"].asstr()[:])
        columns = [c for c in json.loads(g.attrs["columns"]) if c != "pair_id"] if ids else []
        data = {c: g[c][()] for c in columns}
        for i, p in enumerate(ids):
            path = res / "orbits" / f"{p}.parquet"
            if not path.exists():
                continue
            df = pd.read_parquet(path)
            for c in columns:
                if not _same(data[c][i], df[c].to_numpy()):
                    bad.append(f"orbits/{p}/{c}")
            checked += 1
            if (i + 1) % 400 == 0:
                say(f"orbits: {i + 1}/{len(ids)} pairs compared")
        complete = bool(h5.attrs["complete"])
    say(f"{checked} original files compared, {len(bad)} differences"
        + ("" if complete else "; the archive is marked incomplete"))
    for b in bad[:20]:
        print("  DIFFERENT:", b)
    return 1 if bad else 0


def unpack(args) -> int:
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    h5py = _h5()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    wanted = set(args.pairs) if args.pairs else None
    n = 0
    with h5py.File(args.file) as h5:
        for name in h5["meta/files"]:
            if name != "data_schema.md":
                (out / name).write_text(h5["meta/files"][name].asstr()[()])
        for name in ("pairs", "map_features"):
            if name in h5:
                table = pa.Table.from_pandas(_table_frame(h5[name]), preserve_index=False)
                table = table.replace_schema_metadata({
                    **(table.schema.metadata or {}),
                    b"henonda": str(h5[name].attrs.get("provenance", "")).encode()})
                pq.write_table(table, out / f"{name}.parquet")
        for stage in NPZ_STAGES:
            g = h5[stage]
            ids = list(g["pair_id"].asstr()[:])
            if not ids:
                continue
            names = json.loads(g.attrs["arrays"])
            prov = g["_provenance"].asstr()[:]
            (out / stage).mkdir(exist_ok=True)
            for i, p in enumerate(ids):
                if wanted is not None and p not in wanted:
                    continue
                arrays = {k: g[k][i] for k in names}
                np.savez(out / stage / f"{p}.npz", _provenance=np.array(prov[i]), **arrays)
                n += 1
        g = h5["orbits"]
        ids = list(g["pair_id"].asstr()[:])
        if ids:
            columns = json.loads(g.attrs["columns"])
            prov = g["_provenance"].asstr()[:]
            (out / "orbits").mkdir(exist_ok=True)
            for i, p in enumerate(ids):
                if wanted is not None and p not in wanted:
                    continue
                cols = {c: (np.full(g[columns[1]].shape[1], p, dtype=object) if c == "pair_id"
                            else g[c][i]) for c in columns}
                table = pa.Table.from_pandas(pd.DataFrame(cols), preserve_index=False)
                table = table.replace_schema_metadata({**(table.schema.metadata or {}),
                                                       b"henonda": prov[i].encode()})
                pq.write_table(table, out / "orbits" / f"{p}.parquet")
                n += 1
    say(f"{n} per-pair files written to {out}")
    return 0


def info(args) -> int:
    h5py = _h5()
    with h5py.File(args.file) as h5:
        for k, v in h5.attrs.items():
            print(f"{k}: {v}")
        total = 0
        for name in h5:
            size = [0]
            h5[name].visititems(lambda _n, o: size.__setitem__(
                0, size[0] + (o.id.get_storage_size() if isinstance(o, h5py.Dataset) else 0)))
            n = h5[name]["pair_id"].shape[0] if "pair_id" in h5[name] else ""
            print(f"  /{name:<13} {size[0] / 1e6:8.1f} MB  {n}")
            total += size[0]
        print(f"  total data     {total / 1e6:8.1f} MB")
    return 0


def bench(args) -> int:
    """Size and read time of the compression options on the first pairs of each stage."""
    import tempfile

    h5py = _h5()
    res = Path(args.results).resolve()
    pairs = _read_pairs(res)
    sample = list(pairs.pair_id[: args.n])
    row_of = {p: i for i, p in enumerate(pairs.pair_id)}
    options = {"none": {}, "lzf+shuffle": {"compression": "lzf", "shuffle": True},
               "gzip4+shuffle": COMPRESSION,
               "gzip9+shuffle": {"compression": "gzip", "compression_opts": 9, "shuffle": True}}
    try:
        import hdf5plugin

        options["zstd5+shuffle"] = {**hdf5plugin.Zstd(clevel=5), "shuffle": True}
        options["blosc-zstd5-bitshuffle"] = dict(hdf5plugin.Blosc(
            cname="zstd", clevel=5, shuffle=hdf5plugin.Blosc.BITSHUFFLE))
    except ImportError:
        pass
    originals = sum((res / s / f"{p}.{e}").stat().st_size for p in sample
                    for s, e in (("coarse", "npz"), ("labels", "npz"), ("replicas", "npz"),
                                 ("orbits", "parquet")) if (res / s / f"{p}.{e}").exists())
    print(f"{len(sample)} pairs, original files {originals / 1e6:.1f} MB")
    with tempfile.TemporaryDirectory() as tmp:
        for name, comp in options.items():
            path = Path(tmp) / "bench.h5"
            t0 = time.time()
            with h5py.File(path, "w") as h5:
                for stage in ("coarse", "labels", "replicas"):
                    pack_npz_stage(h5, res, stage, sample, row_of, comp)
                pack_orbits(h5, res, sample, row_of, comp)
            t_write = time.time() - t0
            t0 = time.time()
            with h5py.File(path) as h5:
                def read(_name, obj):
                    if isinstance(obj, h5py.Dataset):
                        obj[()]

                h5.visititems(read)
            print(f"  {name:<24} {path.stat().st_size / 1e6:7.1f} MB  "
                  f"({path.stat().st_size / originals:5.1%} of the originals)  "
                  f"write {t_write:5.1f} s  read {time.time() - t0:5.2f} s")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pack")
    p.add_argument("results")
    p.add_argument("out", help="folder for <preset>.h5 and its side files")
    p.add_argument("--no-logs", action="store_true", help="do not write logs.tar.gz")
    p.add_argument("--stages", nargs="+", choices=list(NPZ_STAGES) + ["orbits"],
                   help="stages this results folder is meant to hold (default: all)")
    p = sub.add_parser("verify")
    p.add_argument("results")
    p.add_argument("file")
    p = sub.add_parser("unpack")
    p.add_argument("file")
    p.add_argument("out")
    p.add_argument("--pairs", nargs="*", help="only these pairs")
    p = sub.add_parser("info")
    p.add_argument("file")
    p = sub.add_parser("bench")
    p.add_argument("results")
    p.add_argument("-n", type=int, default=50, help="pairs in the sample")
    args = ap.parse_args(argv)
    return {"pack": pack, "verify": verify, "unpack": unpack, "info": info, "bench": bench}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
