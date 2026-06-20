"""CSV data loader for IMC Prosperity price and trade files."""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

from src.core.models import (
    Listing,
    Observation,
    OrderDepth,
    Trade,
    TradingState,
)
from src.core.fair_value import compute_fair_values, true_price_estimate
from src.core.models_ext import FVMethod, TimestepData


# Pattern: prices_round_N_day_M.csv or trades_round_N_day_M.csv
_FILE_PATTERN = re.compile(r"(prices|trades)_round_(\d+)_day_([-]?\d+)\.csv")
_PRICE_LEVEL_PATTERN = re.compile(r"(bid|ask)_price_(\d+)$")


def _available_depth_levels(columns: pd.Index | list[str]) -> list[int]:
    """Return all detected orderbook depth levels present in the CSV schema.

    The loader must not assume exactly three levels; new rounds may ship
    deeper books or sparse level numbering. A level is considered available
    only when its matching volume column exists for the same side.
    """
    names = {str(col) for col in columns}
    levels: set[int] = set()
    for name in names:
        match = _PRICE_LEVEL_PATTERN.fullmatch(name)
        if match is None:
            continue
        side = match.group(1)
        level = int(match.group(2))
        if f"{side}_volume_{level}" in names:
            levels.add(level)
    return sorted(levels)

def _usable_price_columns(columns: pd.Index | list[str]) -> list[str]:
    """Return only price columns that have a matching same-side volume column."""
    names = {str(col) for col in columns}
    price_cols: list[str] = []
    for level in _available_depth_levels(columns):
        bid_price = f"bid_price_{level}"
        bid_volume = f"bid_volume_{level}"
        ask_price = f"ask_price_{level}"
        ask_volume = f"ask_volume_{level}"
        if bid_price in names and bid_volume in names:
            price_cols.append(bid_price)
        if ask_price in names and ask_volume in names:
            price_cols.append(ask_price)
    return price_cols


def _parse_prices(path: Path) -> dict[int, dict[str, OrderDepth]]:
    """Parse a prices CSV into {timestamp: {product: OrderDepth}}.

    Also returns mid_price and pnl per product per timestamp but we only
    need OrderDepth for TradingState construction.
    """
    df = pd.read_csv(path, sep=";")
    result: dict[int, dict[str, OrderDepth]] = defaultdict(dict)
    levels = _available_depth_levels(df.columns)

    for _, row in df.iterrows():
        ts = int(row["timestamp"])
        product = str(row["product"])

        buy_orders: dict[int, int] = {}
        sell_orders: dict[int, int] = {}

        for level in levels:
            bp_col = f"bid_price_{level}"
            bv_col = f"bid_volume_{level}"
            ap_col = f"ask_price_{level}"
            av_col = f"ask_volume_{level}"

            if (
                bp_col in row
                and bv_col in row
                and pd.notna(row[bp_col])
                and pd.notna(row[bv_col])
                and str(row[bp_col]) != ""
                and str(row[bv_col]) != ""
            ):
                buy_orders[int(float(row[bp_col]))] = int(float(row[bv_col]))
            if (
                ap_col in row
                and av_col in row
                and pd.notna(row[ap_col])
                and pd.notna(row[av_col])
                and str(row[ap_col]) != ""
                and str(row[av_col]) != ""
            ):
                sell_orders[int(float(row[ap_col]))] = -abs(int(float(row[av_col])))

        result[ts][product] = OrderDepth(
            buy_orders=buy_orders,
            sell_orders=sell_orders,
        )

    return dict(result)


def _parse_trades(path: Path) -> dict[int, dict[str, list[Trade]]]:
    """Parse a trades CSV into {timestamp: {product: [Trade]}}."""
    df = pd.read_csv(path, sep=";")
    result: dict[int, dict[str, list[Trade]]] = defaultdict(lambda: defaultdict(list))

    for _, row in df.iterrows():
        ts = int(row["timestamp"])
        symbol = str(row["symbol"])
        trade = Trade(
            symbol=symbol,
            price=int(float(row["price"])),
            quantity=int(float(row["quantity"])),
            buyer=str(row["buyer"]) if pd.notna(row.get("buyer")) else "",
            seller=str(row["seller"]) if pd.notna(row.get("seller")) else "",
            timestamp=ts,
        )
        result[ts][symbol].append(trade)

    return {ts: dict(products) for ts, products in result.items()}


class DataLoader:
    """Loads IMC Prosperity CSV data files.

    Args:
        data_dir: Path to directory containing price/trade CSVs.
    """

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        if not self.data_dir.is_dir():
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")

    def available(self) -> list[tuple[int, int]]:
        """Return sorted list of (round, day) pairs with price data."""
        pairs = set()
        for f in self.data_dir.iterdir():
            m = _FILE_PATTERN.match(f.name)
            if m and m.group(1) == "prices":
                pairs.add((int(m.group(2)), int(m.group(3))))
        return sorted(pairs)

    def _file_path(self, kind: str, round_num: int, day: int) -> Path:
        """Get path for a prices/trades file, raising clear errors."""
        name = f"{kind}_round_{round_num}_day_{day}.csv"
        path = self.data_dir / name
        if not path.exists():
            raise FileNotFoundError(
                f"Expected file not found: {path}"
            )
        return path

    def load(
        self,
        round_num: int,
        day: int,
        fv_method: FVMethod = FVMethod.MAX_VOLUME_WALL,
    ) -> list[TimestepData]:
        """Load a round/day pair into an ordered list of TimestepData.

        Args:
            round_num: Round number (e.g. 0).
            day: Day number (e.g. -2, -1, 0, 1).

        Returns:
            List of TimestepData sorted by timestamp. Each entry contains
            a TradingState with order_depths and market_trades populated.
        """
        prices_path = self._file_path("prices", round_num, day)
        order_depths_by_ts = _parse_prices(prices_path)

        # Trades file is optional — some rounds may not have one
        trades_by_ts: dict[int, dict[str, list[Trade]]] = {}
        try:
            trades_path = self._file_path("trades", round_num, day)
            trades_by_ts = _parse_trades(trades_path)
        except FileNotFoundError:
            pass

        # Collect all products seen across all timestamps
        all_products: set[str] = set()
        for products in order_depths_by_ts.values():
            all_products.update(products.keys())

        # Build listings
        listings = {
            p: Listing(symbol=p, product=p, denomination="SEASHELLS")
            for p in sorted(all_products)
        }

        # Build TimestepData list sorted by timestamp
        timestamps = sorted(order_depths_by_ts.keys())
        result: list[TimestepData] = []

        for ts in timestamps:
            depths = order_depths_by_ts[ts]

            # Ensure all products have an entry (empty OrderDepth if missing)
            for p in all_products:
                if p not in depths:
                    depths[p] = OrderDepth()

            # Get trades for this timestamp
            market_trades: dict[str, list[Trade]] = {}
            for p in all_products:
                market_trades[p] = trades_by_ts.get(ts, {}).get(p, [])

            state = TradingState(
                traderData="",
                timestamp=ts,
                listings=listings,
                order_depths=depths,
                own_trades={p: [] for p in all_products},
                market_trades=market_trades,
                position={p: 0 for p in all_products},
                observations=Observation(),
            )
            td = TimestepData(state=state)

            # Compute fair values and true prices
            fvs = compute_fair_values(state, fv_method)
            td.fair_values = fvs
            td.true_prices = {p: true_price_estimate(fv) for p, fv in fvs.items()}

            result.append(td)

        return result

    def load_df(
        self, round_num: int, day: int
    ) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        """Load raw DataFrames for notebook analysis.

        Returns:
            (prices_df, trades_df) tuple. trades_df is None if no trades file.
        """
        prices_path = self._file_path("prices", round_num, day)
        prices_df = pd.read_csv(prices_path, sep=";")

        # IMC writes mid_price=0 for empty-book rows. Replace with NaN so
        # plots show a gap and analyses (ACF, VR, Hurst) drop them rather
        # than treating them as a real observation at price zero.
        price_cols = _usable_price_columns(prices_df.columns)
        if "mid_price" in prices_df.columns:
            empty_book = (
                prices_df[price_cols].isna().all(axis=1)
                if price_cols
                else pd.Series(True, index=prices_df.index)
            )
            prices_df.loc[empty_book & (prices_df["mid_price"] == 0), "mid_price"] = float("nan")

        trades_df = None
        try:
            trades_path = self._file_path("trades", round_num, day)
            trades_df = pd.read_csv(trades_path, sep=";")
        except FileNotFoundError:
            pass

        return prices_df, trades_df
