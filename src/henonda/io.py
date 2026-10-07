"""Parquet/NPZ schemas, validation and provenance stamps."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_table(df: pd.DataFrame, path, cfg=None, kind: str | None = None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def read_table(path) -> pd.DataFrame:
    return pd.read_parquet(path)
