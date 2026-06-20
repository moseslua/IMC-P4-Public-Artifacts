"""Fill statistics: maker/taker categorization and execution metrics.

Adapted from chrispyroberts/imc-prosperity-4 bt_stats.py.
Works with our replay backtester output (event_log.Fill) and
MC backtester dashboard JSON.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence


@dataclass
class ProductFillStats:
    """Aggregated fill statistics for one product."""
    product: str
    maker_buys: int = 0
    maker_sells: int = 0
    taker_buys: int = 0
    taker_sells: int = 0
    maker_buy_vol: int = 0
    maker_sell_vol: int = 0
    taker_buy_vol: int = 0
    taker_sell_vol: int = 0
    maker_buy_cost: float = 0.0
    maker_sell_cost: float = 0.0
    taker_buy_cost: float = 0.0
    taker_sell_cost: float = 0.0
    total_steps: int = 0
    steps_with_fills: int = 0

    @property
    def maker_fills(self) -> int:
        return self.maker_buys + self.maker_sells

    @property
    def taker_fills(self) -> int:
        return self.taker_buys + self.taker_sells

    @property
    def total_fills(self) -> int:
        return self.maker_fills + self.taker_fills

    @property
    def maker_volume(self) -> int:
        return self.maker_buy_vol + self.maker_sell_vol

    @property
    def taker_volume(self) -> int:
        return self.taker_buy_vol + self.taker_sell_vol

    @property
    def total_volume(self) -> int:
        return self.maker_volume + self.taker_volume

    @property
    def maker_ratio(self) -> float:
        """Fraction of fills that are maker (0-1)."""
        return self.maker_fills / self.total_fills if self.total_fills else 0.0

    @property
    def fill_rate(self) -> float:
        """Fraction of timesteps with at least one fill (0-1)."""
        return self.steps_with_fills / self.total_steps if self.total_steps else 0.0

    @property
    def vwap(self) -> float:
        """Volume-weighted average price across all fills."""
        total_cost = (self.maker_buy_cost + self.maker_sell_cost
                      + self.taker_buy_cost + self.taker_sell_cost)
        return total_cost / self.total_volume if self.total_volume else 0.0

    @property
    def maker_vwap(self) -> float:
        cost = self.maker_buy_cost + self.maker_sell_cost
        return cost / self.maker_volume if self.maker_volume else 0.0

    @property
    def taker_vwap(self) -> float:
        cost = self.taker_buy_cost + self.taker_sell_cost
        return cost / self.taker_volume if self.taker_volume else 0.0


class FillAnalyzer:
    """Analyze fills from backtester output.

    Usage:
        analyzer = FillAnalyzer()
        analyzer.process_event_log(event_log)
        for product, stats in analyzer.stats.items():
            print(f"{product}: {stats.maker_ratio:.0%} maker")
    """

    def __init__(self) -> None:
        self.stats: dict[str, ProductFillStats] = {}

    def _get(self, product: str) -> ProductFillStats:
        if product not in self.stats:
            self.stats[product] = ProductFillStats(product=product)
        return self.stats[product]

    def process_event_log(self, event_log) -> None:
        """Process fills from our replay backtester's EventLog.

        Maps fill_source="depth" → maker, fill_source="market_trade" → taker.
        """
        products = set()
        for event in event_log.events:
            # Track all products seen for total_steps counting
            for product in event.order_depths:
                products.add(product)

            step_products_with_fills: set[str] = set()

            for fill in event.fills:
                s = self._get(fill.symbol)
                is_maker = fill.fill_source == "depth"

                if fill.side == "BUY":
                    if is_maker:
                        s.maker_buys += 1
                        s.maker_buy_vol += fill.quantity
                        s.maker_buy_cost += fill.price * fill.quantity
                    else:
                        s.taker_buys += 1
                        s.taker_buy_vol += fill.quantity
                        s.taker_buy_cost += fill.price * fill.quantity
                else:  # SELL
                    if is_maker:
                        s.maker_sells += 1
                        s.maker_sell_vol += fill.quantity
                        s.maker_sell_cost += fill.price * fill.quantity
                    else:
                        s.taker_sells += 1
                        s.taker_sell_vol += fill.quantity
                        s.taker_sell_cost += fill.price * fill.quantity

                step_products_with_fills.add(fill.symbol)

            for product in products:
                s = self._get(product)
                s.total_steps += 1
                if product in step_products_with_fills:
                    s.steps_with_fills += 1

    def report(self) -> str:
        """Generate a formatted fill report string."""
        if not self.stats:
            return "No fills recorded."

        lines = [
            "",
            "=" * 72,
            "  FILL ANALYTICS",
            "=" * 72,
        ]

        for product in sorted(self.stats):
            s = self.stats[product]
            lines.append(f"\n  {product}")
            lines.append(f"  {'─' * 60}")

            pct_m = s.maker_fills / s.total_fills * 100 if s.total_fills else 0
            pct_t = s.taker_fills / s.total_fills * 100 if s.total_fills else 0
            lines.append(
                f"  Fills:   {s.total_fills:>6}  │  "
                f"maker {s.maker_fills:>5} ({pct_m:5.1f}%)  │  "
                f"taker {s.taker_fills:>5} ({pct_t:5.1f}%)"
            )

            vpct_m = s.maker_volume / s.total_volume * 100 if s.total_volume else 0
            vpct_t = s.taker_volume / s.total_volume * 100 if s.total_volume else 0
            lines.append(
                f"  Volume:  {s.total_volume:>6}  │  "
                f"maker {s.maker_volume:>5} ({vpct_m:5.1f}%)  │  "
                f"taker {s.taker_volume:>5} ({vpct_t:5.1f}%)"
            )

            avg_maker = s.maker_volume / s.maker_fills if s.maker_fills else 0
            avg_taker = s.taker_volume / s.taker_fills if s.taker_fills else 0
            avg_all = s.total_volume / s.total_fills if s.total_fills else 0
            lines.append(
                f"  Avg qty: {avg_all:>6.1f}  │  "
                f"maker {avg_maker:>5.1f}       │  "
                f"taker {avg_taker:>5.1f}"
            )

            lines.append(
                f"  VWAP:    {s.vwap:>8.1f}│  "
                f"maker {s.maker_vwap:>8.1f}   │  "
                f"taker {s.taker_vwap:>8.1f}"
            )

            lines.append(
                f"  ┌─ Buys:  maker {s.maker_buys:>4} "
                f"({s.maker_buy_vol:>5} vol)  │  "
                f"taker {s.taker_buys:>4} ({s.taker_buy_vol:>5} vol)"
            )
            lines.append(
                f"  └─ Sells: maker {s.maker_sells:>4} "
                f"({s.maker_sell_vol:>5} vol)  │  "
                f"taker {s.taker_sells:>4} ({s.taker_sell_vol:>5} vol)"
            )

            fill_rate = s.fill_rate * 100
            lines.append(
                f"  Steps:   {s.total_steps:>6}  │  "
                f"with fills {s.steps_with_fills:>5} ({fill_rate:5.1f}%)"
            )

        lines.append("\n" + "=" * 72)
        return "\n".join(lines)
