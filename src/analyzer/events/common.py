"""Shared detector-output helpers."""

from __future__ import annotations

import pandas as pd

from src.analyzer.events.schema import REQUIRED_COLUMNS, empty_events_frame
from src.analyzer.events.types import DayFrame


def emit_frame(rows: list[dict], day: DayFrame) -> pd.DataFrame:
    """Construct a schema-conforming events frame from detector rows.

    Each `row` dict must carry `timestamp, detector, direction, price, mid,
    meta_json`. The per-day fields (`round`, `day`, `symbol`) are injected
    here.
    """
    if not rows:
        return empty_events_frame()
    df = pd.DataFrame(rows)
    df["round"] = int(day.round)
    df["day"] = int(day.day)
    df["symbol"] = day.symbol
    # Cast every column to the required dtype; category dtypes need explicit
    # conversion because pandas constructs them as object by default.
    df["timestamp"] = df["timestamp"].astype("int64")
    df["round"] = df["round"].astype("int8")
    df["day"] = df["day"].astype("int8")
    df["symbol"] = df["symbol"].astype("category")
    df["detector"] = df["detector"].astype("category")
    df["direction"] = df["direction"].astype("int8")
    df["price"] = df["price"].astype("float64")
    df["mid"] = df["mid"].astype("float64")
    df["meta_json"] = df["meta_json"].astype("string")
    return df[list(REQUIRED_COLUMNS)]
