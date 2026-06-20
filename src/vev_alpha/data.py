"""Round 4 CSV loading, quote cleaning, and tick synchronization."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from src.vev_alpha.config import CORE_PRODUCTS, VevAlphaConfig

PRICE_RE = re.compile(r"prices_round_4_day_(-?\d+)\.csv$")
TRADE_RE = re.compile(r"trades_round_4_day_(-?\d+)\.csv$")

QUOTE_VALUE_COLUMNS = [
    "bid",
    "ask",
    "mid",
    "spread",
    "bid_depth",
    "ask_depth",
    "total_depth",
    "volume",
    "order_book_imbalance",
    "microprice",
    "last_trade_price",
    "last_trade_volume",
    "mark_01_net_flow",
    "mark_22_net_flow",
]


def read_round4_prices(data_dir: str | Path, *, days: Iterable[int] | None = None) -> pd.DataFrame:
    """Read semicolon-delimited Round 4 price files."""
    root = Path(data_dir)
    wanted = None if days is None else {int(day) for day in days}
    frames: list[pd.DataFrame] = []
    for path in sorted(root.iterdir()):
        match = PRICE_RE.match(path.name)
        if match is None:
            continue
        day = int(match.group(1))
        if wanted is not None and day not in wanted:
            continue
        frame = pd.read_csv(path, sep=";")
        frame["day"] = day
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"No Round 4 price files found in {root}")
    prices = pd.concat(frames, ignore_index=True)
    prices["day"] = pd.to_numeric(prices["day"], errors="coerce").astype("int64")
    prices["timestamp"] = pd.to_numeric(prices["timestamp"], errors="coerce").astype("int64")
    prices["product"] = prices["product"].astype(str)
    for col in prices.columns:
        if col.startswith(("bid_", "ask_")) or col in {"mid_price", "profit_and_loss"}:
            prices[col] = pd.to_numeric(prices[col], errors="coerce")
    return prices.sort_values(["day", "timestamp", "product"]).reset_index(drop=True)


def read_round4_trades(data_dir: str | Path, *, days: Iterable[int] | None = None) -> pd.DataFrame:
    """Read semicolon-delimited Round 4 trade files."""
    root = Path(data_dir)
    wanted = None if days is None else {int(day) for day in days}
    frames: list[pd.DataFrame] = []
    for path in sorted(root.iterdir()):
        match = TRADE_RE.match(path.name)
        if match is None:
            continue
        day = int(match.group(1))
        if wanted is not None and day not in wanted:
            continue
        frame = pd.read_csv(path, sep=";")
        frame["day"] = day
        frames.append(frame)
    if not frames:
        return pd.DataFrame(
            columns=[
                "day",
                "timestamp",
                "buyer",
                "seller",
                "symbol",
                "currency",
                "price",
                "quantity",
            ]
        )
    trades = pd.concat(frames, ignore_index=True)
    trades["day"] = pd.to_numeric(trades["day"], errors="coerce").astype("int64")
    trades["timestamp"] = pd.to_numeric(trades["timestamp"], errors="coerce").astype("int64")
    trades["symbol"] = trades["symbol"].astype(str)
    trades["buyer"] = trades["buyer"].fillna("").astype(str)
    trades["seller"] = trades["seller"].fillna("").astype(str)
    trades["price"] = pd.to_numeric(trades["price"], errors="coerce")
    trades["quantity"] = (
        pd.to_numeric(trades["quantity"], errors="coerce").fillna(0).astype("int64")
    )
    return trades.sort_values(["day", "timestamp", "symbol"]).reset_index(drop=True)


def build_quote_table(prices: pd.DataFrame, trades: pd.DataFrame | None = None) -> pd.DataFrame:
    """Convert raw price rows into one best-quote row per day/timestamp/product."""
    if prices.empty:
        return pd.DataFrame()
    rows: list[dict[str, object]] = []
    levels = _depth_levels(prices.columns)
    for row in prices.itertuples(index=False):
        data = row._asdict()
        bids: list[tuple[float, float]] = []
        asks: list[tuple[float, float]] = []
        for level in levels:
            bid_price = _finite_or_nan(data.get(f"bid_price_{level}"))
            bid_volume = abs(_finite_or_nan(data.get(f"bid_volume_{level}")))
            ask_price = _finite_or_nan(data.get(f"ask_price_{level}"))
            ask_volume = abs(_finite_or_nan(data.get(f"ask_volume_{level}")))
            if math.isfinite(bid_price) and math.isfinite(bid_volume) and bid_volume > 0:
                bids.append((bid_price, bid_volume))
            if math.isfinite(ask_price) and math.isfinite(ask_volume) and ask_volume > 0:
                asks.append((ask_price, ask_volume))
        if not bids or not asks:
            continue
        best_bid = max(price for price, _qty in bids)
        best_ask = min(price for price, _qty in asks)
        bid_depth = sum(qty for price, qty in bids if price == best_bid)
        ask_depth = sum(qty for price, qty in asks if price == best_ask)
        csv_mid = _finite_or_nan(data.get("mid_price"))
        mid = csv_mid if math.isfinite(csv_mid) else (best_bid + best_ask) / 2.0
        total_depth = bid_depth + ask_depth
        microprice = (
            (best_ask * bid_depth + best_bid * ask_depth) / total_depth
            if total_depth > 0
            else math.nan
        )
        rows.append(
            {
                "day": int(data["day"]),
                "timestamp": int(data["timestamp"]),
                "product": str(data["product"]),
                "bid": float(best_bid),
                "ask": float(best_ask),
                "mid": float(mid),
                "spread": float(best_ask - best_bid),
                "bid_depth": float(bid_depth),
                "ask_depth": float(ask_depth),
                "total_depth": float(total_depth),
                "volume": float(total_depth),
                "order_book_imbalance": float((bid_depth - ask_depth) / total_depth)
                if total_depth > 0
                else math.nan,
                "microprice": float(microprice),
            }
        )
    quotes = pd.DataFrame(rows)
    if quotes.empty:
        return quotes
    quotes = (
        quotes.sort_values(["day", "timestamp", "product"])
        .groupby(["day", "timestamp", "product"], as_index=False)
        .last()
    )
    trades = trades if trades is not None else pd.DataFrame()
    trade_features = _last_trade_features(trades)
    quotes = quotes.merge(trade_features, on=["day", "timestamp", "product"], how="left")
    quotes["last_trade_price"] = pd.to_numeric(quotes["last_trade_price"], errors="coerce")
    quotes["last_trade_volume"] = (
        pd.to_numeric(quotes["last_trade_volume"], errors="coerce").fillna(0.0)
    )
    return quotes.sort_values(["day", "timestamp", "product"]).reset_index(drop=True)


def synchronize_quotes(
    quotes: pd.DataFrame,
    config: VevAlphaConfig | None = None,
    *,
    products: tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Build a tick-synchronized long quote table with gap and quality flags.

    Missing products are forward-filled only inside day-level timestamp
    segments.  A segment starts after an observed timestamp gap larger than the
    configured threshold, so no signal layer has to infer across stitched gaps.
    """
    config = config or VevAlphaConfig()
    available_products = set(quotes["product"])
    products = products or tuple(
        product for product in config.products if product in available_products
    )
    if not products:
        products = CORE_PRODUCTS
    keys = quotes[["day", "timestamp"]].drop_duplicates().sort_values(["day", "timestamp"])
    segment_map = _segment_map(keys, config)
    full_index = keys.assign(_key=1).merge(
        pd.DataFrame({"product": list(products), "_key": 1}),
        on="_key",
        how="outer",
    ).drop(columns="_key")
    out = full_index.merge(quotes, on=["day", "timestamp", "product"], how="left")
    out = out.merge(segment_map, on=["day", "timestamp"], how="left")
    for col in QUOTE_VALUE_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["has_original_quote"] = out["mid"].notna()
    out = out.sort_values(["day", "product", "segment_id", "timestamp"]).reset_index(drop=True)

    filled_parts: list[pd.DataFrame] = []
    for (_day, _product, _segment), group in out.groupby(
        ["day", "product", "segment_id"],
        sort=False,
    ):
        g = group.sort_values("timestamp").copy()
        original = g["has_original_quote"].to_numpy(dtype=bool)
        ages: list[float] = []
        age: float = math.inf
        for has_quote in original:
            age = 0.0 if has_quote else age + 1.0
            ages.append(age)
        g[QUOTE_VALUE_COLUMNS] = g[QUOTE_VALUE_COLUMNS].ffill()
        g["ffill_age_ticks"] = ages
        too_old = g["ffill_age_ticks"] > config.max_gap_ticks
        g.loc[too_old, QUOTE_VALUE_COLUMNS] = np.nan
        filled_parts.append(g)
    synced = pd.concat(filled_parts, ignore_index=True)
    synced = synced.sort_values(["day", "timestamp", "product"]).reset_index(drop=True)
    synced["interpolated_quote"] = synced["ffill_age_ticks"].gt(0) & synced["ffill_age_ticks"].le(
        config.max_gap_ticks
    )
    synced["stale_quote"] = synced["ffill_age_ticks"].gt(config.max_gap_ticks) | _flat_stale_mask(
        synced,
        stale_ticks=config.stale_quote_ticks,
    )
    synced["wide_spread"] = _wide_spread_mask(synced, config.max_spread_percentile)
    synced["low_depth"] = synced["total_depth"].fillna(0.0).lt(config.min_depth)
    synced["quality_pass"] = (
        synced["mid"].notna()
        & ~synced["segment_break"]
        & ~synced["stale_quote"]
        & ~synced["wide_spread"]
        & ~synced["low_depth"]
    )
    return synced


def wide_quote_matrix(synced: pd.DataFrame) -> pd.DataFrame:
    """Pivot synchronized quote rows into one wide row per day/timestamp."""
    if synced.empty:
        return pd.DataFrame()
    value_cols = [
        *QUOTE_VALUE_COLUMNS,
        "quality_pass",
        "wide_spread",
        "stale_quote",
        "interpolated_quote",
    ]
    pieces = []
    for value in value_cols:
        table = synced.pivot_table(
            index=["day", "timestamp"],
            columns="product",
            values=value,
            aggfunc="last",
        )
        table.columns = [f"{product}_{value}" for product in table.columns]
        pieces.append(table)
    segment = synced[["day", "timestamp", "segment_id", "segment_break"]].drop_duplicates()
    wide = pd.concat(pieces, axis=1).reset_index()
    return wide.merge(segment, on=["day", "timestamp"], how="left").sort_values(
        ["day", "timestamp"]
    )


def _segment_map(keys: pd.DataFrame, config: VevAlphaConfig) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for day, group in keys.groupby("day", sort=True):
        g = group.sort_values("timestamp").copy()
        diffs = g["timestamp"].diff()
        positive = diffs[diffs > 0]
        median_step = float(positive.median()) if not positive.empty else None
        threshold = config.gap_threshold(median_step)
        breaks = diffs.gt(threshold) if threshold is not None else pd.Series(False, index=g.index)
        breaks = breaks.fillna(False)
        g["timestamp_gap"] = diffs.fillna(0.0)
        g["segment_break"] = breaks.astype(bool)
        g["segment_id"] = breaks.cumsum().astype("int64")
        g["day"] = int(day)
        frames.append(g)
    return pd.concat(frames, ignore_index=True)


def _last_trade_features(trades: pd.DataFrame) -> pd.DataFrame:
    if trades is None or trades.empty:
        return pd.DataFrame(
            columns=[
                "day",
                "timestamp",
                "product",
                "last_trade_price",
                "last_trade_volume",
                "mark_01_net_flow",
                "mark_22_net_flow",
            ]
        )
    trades = trades.copy()
    trades["mark_01_net_flow"] = _participant_net_flow(trades, "Mark 01")
    trades["mark_22_net_flow"] = _participant_net_flow(trades, "Mark 22")
    agg = (
        trades.rename(columns={"symbol": "product"})
        .sort_values(["day", "timestamp", "product"])
        .groupby(["day", "timestamp", "product"], as_index=False)
        .agg(
            last_trade_price=("price", "last"),
            last_trade_volume=("quantity", "sum"),
            mark_01_net_flow=("mark_01_net_flow", "sum"),
            mark_22_net_flow=("mark_22_net_flow", "sum"),
        )
    )
    return agg


def _participant_net_flow(trades: pd.DataFrame, participant: str) -> pd.Series:
    quantity = pd.to_numeric(trades["quantity"], errors="coerce").fillna(0.0)
    buyer = trades["buyer"].fillna("").astype(str).eq(participant)
    seller = trades["seller"].fillna("").astype(str).eq(participant)
    return quantity.where(buyer, 0.0) - quantity.where(seller, 0.0)


def _wide_spread_mask(synced: pd.DataFrame, percentile: float) -> pd.Series:
    threshold = float(percentile) / 100.0
    ranks = synced.groupby(["day", "product"])["spread"].rank(pct=True)
    return ranks.ge(threshold).fillna(False)


def _flat_stale_mask(synced: pd.DataFrame, *, stale_ticks: int) -> pd.Series:
    if stale_ticks <= 0:
        return pd.Series(False, index=synced.index)
    stale = pd.Series(False, index=synced.index)
    for (_day, _product, _segment), group in synced.groupby(
        ["day", "product", "segment_id"],
        sort=False,
    ):
        g = group.sort_values("timestamp")
        same = (
            g["mid"].eq(g["mid"].shift(1))
            & g["bid"].eq(g["bid"].shift(1))
            & g["ask"].eq(g["ask"].shift(1))
            & g["last_trade_volume"].fillna(0.0).eq(0.0)
        )
        run = same.groupby((~same).cumsum()).cumcount() + 1
        stale.loc[g.index] = run.ge(stale_ticks).to_numpy()
    return stale


def _depth_levels(columns: Iterable[str]) -> list[int]:
    names = {str(col) for col in columns}
    levels: set[int] = set()
    for name in names:
        match = re.fullmatch(r"(bid|ask)_price_(\d+)", name)
        if match and f"{match.group(1)}_volume_{match.group(2)}" in names:
            levels.add(int(match.group(2)))
    return sorted(levels) or [1]


def _finite_or_nan(value: object) -> float:
    if value is None or pd.isna(value):
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan
