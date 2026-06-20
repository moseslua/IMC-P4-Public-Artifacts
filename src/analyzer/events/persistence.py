"""Per-day parquet writer/reader with atomic-rename semantics."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pandas as pd

from src.analyzer.events.schema import validate_full_schema


EVENTS_ROOT = Path("data/events")


def events_parquet_path(round_num: int, day: int, symbol: str, root: Path | None = None) -> Path:
    r = Path(root) if root else EVENTS_ROOT
    return r / symbol / f"r{round_num}d{day}.parquet"


def write_events_parquet(
    events_df: pd.DataFrame,
    round_num: int,
    day: int,
    symbol: str,
    root: Path | None = None,
) -> Path:
    """Write ``events_df`` to ``data/events/{SYMBOL}/r{round}d{day}.parquet``.

    Writes to a temp file in the same directory, then renames — so a crash
    during write never leaves a half-written parquet at the final path.
    """
    validate_full_schema(events_df)
    out_path = events_parquet_path(round_num, day, symbol, root=root)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=out_path.stem + ".",
        suffix=".parquet.tmp",
        dir=out_path.parent,
        delete=False,
    ) as tmp:
        tmp_path = Path(tmp.name)
    try:
        events_df.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return out_path


def read_events_parquet(
    round_num: int, day: int, symbol: str, root: Path | None = None
) -> pd.DataFrame:
    path = events_parquet_path(round_num, day, symbol, root=root)
    df = pd.read_parquet(path)
    validate_full_schema(df)
    return df
