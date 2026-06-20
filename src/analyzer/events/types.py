"""Shared dataclasses for the event-detector library."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


TICK_TS = 100  # one tick = 100 timestamp units (Prosperity 4 convention)


@dataclass(frozen=True)
class DayFrame:
    """Per-day bundle consumed by every detector.

    `prices_df` holds raw L1-L3 book snapshots (one row per tick, per product,
    already filtered to the single symbol this library operates on).
    `trades_df` holds market_trades for the same day/symbol — may be None if
    the raw trades CSV is absent.
    `book_df` is the derived best-bid / best-ask / volume frame produced by
    `book.build_book_df`; one row per price-tick indexed by timestamp.
    """

    round: int
    day: int
    symbol: str
    prices_df: pd.DataFrame
    trades_df: pd.DataFrame | None
    book_df: pd.DataFrame
