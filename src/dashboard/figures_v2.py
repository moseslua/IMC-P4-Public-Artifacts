"""Framework-agnostic helpers for the Frankfurt-style dashboard (v2).

Pure pandas / no Plotly / no Qt. These helpers are the math layer
reused by any frontend that consumes a `backtests/local/<variant>/<ts>/`
run directory — originally written alongside a Plotly prototype that
was reverted 2026-04-20 in favor of a native Qt dashboard at
`src/dashboard/qt/`. The helpers survived the revert because they
carry no framework assumptions.

Governed by `dashboard-frankfurt` capability spec (ADDED
requirements "indicator normalization rescales the y-axis",
"trader-type filter toggles marker visibility" — framework-neutral
portions).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd


NORMALIZE_MODES = ("none", "wall_mid", "rolling")
# Legacy Frankfurt-style buckets (unused by Qt v2; kept for test compat)
TRADER_TYPES = ("Maker", "Small-taker", "Big-taker", "Informed", "Own")
# Participation taxonomy used by the Qt dashboard: 3-way on (maker_id, taker_id)
#   our_taker  — we aggressed against a bot's passive order    (triangle)
#   our_maker  — a bot aggressed against our passive order     (circle + white edge)
#   bot_bot_buy  — bot-to-bot, aggressor was buyer             (square, red edge)
#   bot_bot_sell — bot-to-bot, aggressor was seller            (square, green edge)
#   raw_bot_buy  — raw-data mode, no own trades, agg buyer     (triangle up, red edge)
#   raw_bot_sell — raw-data mode, no own trades, agg seller    (triangle down, green edge)
# Self-cross (our maker + our taker) is impossible per engine semantics.
PARTICIPATION_TYPES = (
    "our_taker", "our_maker",
    "bot_bot_buy", "bot_bot_sell",
    "raw_bot_buy", "raw_bot_sell",
)
BIG_TAKER_QTY = 10  # qty threshold per feedback_wall_mid_is_the_right_fv_reference
ROLLING_WINDOW = 100


@dataclass(frozen=True)
class ScatterConfig:
    """Knobs shared by Qt / web dashboard frontends."""
    product: str
    normalize_by: str = "none"  # one of NORMALIZE_MODES
    trader_filter: frozenset[str] = frozenset({"Maker", "Small-taker", "Big-taker", "Own"})
    downsample_threshold: int = 50_000


def apply_normalize(
    prices: pd.Series,
    mode: str,
    wall_mid: pd.Series | None = None,
) -> pd.Series:
    """Shift or rescale `prices` per the indicator-normalize mode.

    - `none`: prices unchanged
    - `wall_mid`: prices − wall_mid (per-row, NaN where wall_mid is NaN)
    - `rolling`: prices − rolling_mean(prices, window=ROLLING_WINDOW)

    `prices` and `wall_mid` MUST share an index; misaligned indices
    raise. Invalid modes raise ValueError.
    """
    if mode == "none":
        return prices.copy()
    if mode == "wall_mid":
        if wall_mid is None:
            raise ValueError("mode='wall_mid' requires a wall_mid Series")
        if not prices.index.equals(wall_mid.index):
            raise ValueError("prices and wall_mid must share an index")
        return prices - wall_mid
    if mode == "rolling":
        return prices - prices.rolling(window=ROLLING_WINDOW, min_periods=1).mean()
    raise ValueError(f"unknown normalize mode: {mode!r}; expected one of {NORMALIZE_MODES}")


def classify_participation(fill_source: str, is_own: bool) -> str:
    """Map a trade to the 3-way participation taxonomy.

    Per `src/backtester/fill_models.py::InterceptFill`, our engine
    tags fills based on HOW we matched:
    - `fill_source='depth'` — we AGGRESSIVELY walked the book
      (crossed an existing resting price level). We are the taker.
    - `fill_source='market_trade'` — we PASSIVELY intercepted bot
      aggression (a bot crossed our resting quote). We are the maker.

    So:
    - `our_taker`: `is_own=True` AND `fill_source='depth'`
    - `our_maker`: `is_own=True` AND `fill_source='market_trade'`
      (or unknown source — rare, assume we were passive)
    - `bot_bot`: `is_own=False`
    """
    if not is_own:
        return "bot_bot"
    if fill_source == "depth":
        return "our_taker"
    return "our_maker"  # 'market_trade' OR unknown — we were passive


def classify_trader(
    fill_source: str, quantity: int, is_own: bool,
) -> str:
    """Map one fill/trade into a TRADER_TYPES bucket.

    - `is_own=True` → Own (covers our strategy's fills)
    - `fill_source == 'depth'` → Maker (passive-side fill)
    - `fill_source == 'market_trade'` + `qty >= BIG_TAKER_QTY` → Big-taker
    - `fill_source == 'market_trade'` + smaller → Small-taker
    - Other (unknown fill_source, Informed label placeholder) → Small-taker
    """
    if is_own:
        return "Own"
    if fill_source == "depth":
        return "Maker"
    if fill_source == "market_trade":
        return "Big-taker" if quantity >= BIG_TAKER_QTY else "Small-taker"
    return "Small-taker"


def filter_by_trader_type(
    trades: pd.DataFrame, enabled: Iterable[str],
) -> pd.DataFrame:
    """Return the subset of `trades` whose `trader_type` is in `enabled`.

    `trades` MUST have a `trader_type` column (callers should attach it
    via `classify_trader` before plotting). Empty `enabled` returns an
    empty DataFrame with the same columns.
    """
    enabled_set = set(enabled)
    if not enabled_set:
        return trades.iloc[0:0].copy()
    if "trader_type" not in trades.columns:
        raise KeyError("trades DataFrame missing 'trader_type' column")
    return trades[trades["trader_type"].isin(enabled_set)].copy()
