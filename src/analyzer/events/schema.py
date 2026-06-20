"""Shared event-row schema.

One row per (detector × trigger timestamp). Detectors emit the required
columns; the forward-return harness appends the 18 return/baseline columns.
"""

from __future__ import annotations

import pandas as pd


HORIZONS: tuple[int, ...] = (5, 10, 30, 100, 300, 1000)


# Required columns emitted by every detector.
REQUIRED_COLUMNS: dict[str, str] = {
    "timestamp": "int64",
    "round": "int8",
    "day": "int8",
    "symbol": "category",
    "detector": "category",
    "direction": "int8",
    "price": "float64",
    "mid": "float64",
    "meta_json": "string",
}


def _return_columns() -> dict[str, str]:
    cols: dict[str, str] = {}
    for h in HORIZONS:
        cols[f"edge_{h}"] = "float64"
    for h in HORIZONS:
        cols[f"base_rand_{h}"] = "float64"
    for h in HORIZONS:
        cols[f"base_rand_std_{h}"] = "float64"
    for h in HORIZONS:
        cols[f"base_local_{h}"] = "float64"
    return cols


RETURN_COLUMNS: dict[str, str] = _return_columns()

EVENT_SCHEMA: dict[str, str] = {**REQUIRED_COLUMNS, **RETURN_COLUMNS}


def empty_events_frame() -> pd.DataFrame:
    """Return an empty DataFrame with the required-column schema.

    Does NOT include forward-return columns; those are added by the harness.
    """
    return pd.DataFrame({c: pd.Series(dtype=t) for c, t in REQUIRED_COLUMNS.items()})


def validate_required_columns(df: pd.DataFrame) -> None:
    """Raise ValueError if any required column is missing."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"events frame missing required columns: {missing}")


def validate_full_schema(df: pd.DataFrame) -> None:
    """Raise ValueError if any schema column (required + returns) is missing."""
    missing = [c for c in EVENT_SCHEMA if c not in df.columns]
    if missing:
        raise ValueError(f"events frame missing schema columns: {missing}")
