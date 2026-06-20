"""CSV → per-tick per-product order-book index (empirical fit)."""

from __future__ import annotations

from src.core.loader import DataLoader
from src.core.models import OrderDepth


Side = str  # "bid" | "ask"
FitKey = tuple[int, int, str, Side]  # (day, timestamp, product, side)
Level = tuple[int, int]  # (price, volume) — volume is always positive


def fit_from_csv(
    data_dir: str,
    round_num: int,
    days: list[int],
) -> dict[FitKey, list[Level]]:
    """Load one or more days of prices CSV into a per-tick book index.

    Reuses the existing DataLoader so semantics match the backtester's
    own view of the data. No smoothing is performed — discrete price
    levels observed in the CSV are preserved verbatim.

    Volumes in the returned index are POSITIVE for both bid and ask sides.
    """
    loader = DataLoader(data_dir)
    index: dict[FitKey, list[Level]] = {}

    for day in days:
        timesteps = loader.load(round_num, day)
        for td in timesteps:
            ts = td.state.timestamp
            for product, od in td.state.order_depths.items():
                bid_levels = sorted(
                    ((int(p), int(v)) for p, v in od.buy_orders.items() if v > 0),
                    key=lambda pv: -pv[0],  # best (highest) bid first
                )
                ask_levels = sorted(
                    ((int(p), int(abs(v))) for p, v in od.sell_orders.items() if v != 0),
                    key=lambda pv: pv[0],  # best (lowest) ask first
                )
                index[(day, ts, product, "bid")] = bid_levels
                index[(day, ts, product, "ask")] = ask_levels

    return index


def levels_to_order_depth(
    bid_levels: list[Level], ask_levels: list[Level]
) -> OrderDepth:
    """Inverse of the fit: rebuild an OrderDepth with sign conventions."""
    return OrderDepth(
        buy_orders={int(p): int(v) for p, v in bid_levels if v > 0},
        sell_orders={int(p): -int(abs(v)) for p, v in ask_levels if v != 0},
    )
