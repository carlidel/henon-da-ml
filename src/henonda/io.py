"""Parquet/NPZ schemas, validation and provenance stamps."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd


def _atomic_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.tmp{os.getpid()}")


def write_table(df: pd.DataFrame, path, cfg=None, kind: str | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _atomic_path(path)
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def read_table(path) -> pd.DataFrame:
    return pd.read_parquet(path)


def write_npz(path, arrays: dict, cfg=None, kind: str | None = None) -> None:
    """Write arrays atomically (temporary file + rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _atomic_path(path)
    with open(tmp, "wb") as fh:
        np.savez(fh, **{k: np.asarray(v) for k, v in arrays.items()})
    os.replace(tmp, path)


def read_npz(path) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}
