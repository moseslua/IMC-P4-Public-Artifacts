"""Analysis tooling for official Prosperity simulator probe results.

Parses official sim output files (.json and .log), classifies fills,
computes statistics, and produces comparison tables across probes.

Usage:
    from src.analyzer.probe_analysis import ProbeResult, analyze_probe, compare_probes

    result = ProbeResult.from_dir("performance/7771")
    stats = analyze_probe(result)
    stats.save_json()  # writes probe_summary.json to the result dir
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


# ---------------------------------------------------------------------------
# 3.1 — Official sim output parser
# ---------------------------------------------------------------------------

@dataclass
class BookSnapshot:
    """Single timestamp book state for one product."""
    day: int
    timestamp: int
    product: str
    bids: list[tuple[int, int]]  # [(price, volume), ...] best first
    asks: list[tuple[int, int]]  # [(price, volume), ...] best first
    mid: float | None
    pnl: float


@dataclass
class SimTrade:
    """A single trade from the official sim."""
    timestamp: int
    buyer: str
    seller: str
    symbol: str
    currency: str
    price: float
    quantity: int


@dataclass
class ProbeResult:
    """Parsed official sim output."""
    result_dir: Path
    submission_id: str = ""
    round_num: str = ""
    status: str = ""
    profit: float = 0.0
    positions: list[dict] = field(default_factory=list)
    book: dict[tuple[int, str], BookSnapshot] = field(default_factory=dict)
    trades: list[SimTrade] = field(default_factory=list)
    graph_log: list[tuple[int, float]] = field(default_factory=list)

    @classmethod
    def from_dir(cls, result_dir: str | Path) -> ProbeResult:
        """Load probe result from a performance directory (e.g., performance/7771/)."""
        result_dir = Path(result_dir)
        pr = cls(result_dir=result_dir)

        # Find the .json and .log files
        json_files = list(result_dir.glob("*.json"))
        log_files = list(result_dir.glob("*.log"))

        if json_files:
            pr._parse_json(json_files[0])
        if log_files:
            pr._parse_log(log_files[0])

        return pr

    def _parse_activities(self, raw: str) -> None:
        """Parse activitiesLog CSV string into book snapshots."""
        lines = raw.strip().split("\n")
        if len(lines) < 2:
            return

        for line in lines[1:]:
            parts = line.split(";")
            if len(parts) < 17:
                continue

            day = int(parts[0])
            ts = int(parts[1])
            product = parts[2]

            bids: list[tuple[int, int]] = []
            asks: list[tuple[int, int]] = []
            for i in range(3):
                bp, bv = parts[3 + i * 2], parts[4 + i * 2]
                if bp and bv:
                    bids.append((int(float(bp)), int(float(bv))))
                ap, av = parts[9 + i * 2], parts[10 + i * 2]
                if ap and av:
                    asks.append((int(float(ap)), int(float(av))))

            mid = float(parts[15]) if parts[15] else None
            pnl = float(parts[16]) if parts[16] else 0.0

            self.book[(ts, product)] = BookSnapshot(
                day=day, timestamp=ts, product=product,
                bids=bids, asks=asks, mid=mid, pnl=pnl,
            )

    def _parse_json(self, path: Path) -> None:
        """Parse the .json summary file."""
        with open(path) as f:
            data = json.load(f)

        self.round_num = data.get("round", "")
        self.status = data.get("status", "")
        self.profit = data.get("profit", 0.0)
        self.positions = data.get("positions", [])

        if "activitiesLog" in data:
            self._parse_activities(data["activitiesLog"])

        if "graphLog" in data:
            for line in data["graphLog"].strip().split("\n")[1:]:
                parts = line.split(";")
                if len(parts) == 2:
                    self.graph_log.append((int(parts[0]), float(parts[1])))

    def _parse_log(self, path: Path) -> None:
        """Parse the .log detailed file."""
        with open(path) as f:
            data = json.load(f)

        self.submission_id = data.get("submissionId", "")

        # Parse trade history
        for t in data.get("tradeHistory", []):
            self.trades.append(SimTrade(
                timestamp=t["timestamp"],
                buyer=t.get("buyer", ""),
                seller=t.get("seller", ""),
                symbol=t["symbol"],
                currency=t.get("currency", ""),
                price=t["price"],
                quantity=t["quantity"],
            ))

        # Parse activities if not already loaded from .json
        if not self.book and "activitiesLog" in data:
            self._parse_activities(data["activitiesLog"])

    @property
    def our_trades(self) -> list[SimTrade]:
        """Trades involving SUBMISSION."""
        return [t for t in self.trades if "SUBMISSION" in (t.buyer, t.seller)]

    @property
    def bot_trades(self) -> list[SimTrade]:
        """Trades not involving SUBMISSION."""
        return [t for t in self.trades if "SUBMISSION" not in (t.buyer, t.seller)]

    @property
    def timestamps(self) -> list[int]:
        """Sorted unique timestamps from the book."""
        return sorted(set(ts for ts, _ in self.book))

    @property
    def products(self) -> set[str]:
        """All products seen in the book."""
        return set(prod for _, prod in self.book)


# ---------------------------------------------------------------------------
# 3.2 — Fill classifier
# ---------------------------------------------------------------------------

@dataclass
class ClassifiedFill:
    """A fill with aggressive/passive classification."""
    trade: SimTrade
    side: str  # "BUY" or "SELL"
    classification: str  # "aggressive" or "passive"
    book_best_bid: int | None
    book_best_ask: int | None


def classify_fills(result: ProbeResult) -> list[ClassifiedFill]:
    """Classify each SUBMISSION trade as aggressive or passive."""
    classified = []

    for t in result.our_trades:
        snap = result.book.get((t.timestamp, t.symbol))
        best_bid = snap.bids[0][0] if snap and snap.bids else None
        best_ask = snap.asks[0][0] if snap and snap.asks else None

        side = "BUY" if t.buyer == "SUBMISSION" else "SELL"
        price = int(t.price)

        if side == "BUY":
            # Aggressive if our buy price >= visible best ask
            if best_ask is not None and price >= best_ask:
                classification = "aggressive"
            else:
                classification = "passive"
        else:
            # Aggressive if our sell price <= visible best bid
            if best_bid is not None and price <= best_bid:
                classification = "aggressive"
            else:
                classification = "passive"

        classified.append(ClassifiedFill(
            trade=t, side=side, classification=classification,
            book_best_bid=best_bid, book_best_ask=best_ask,
        ))

    return classified


# ---------------------------------------------------------------------------
# 3.3 — Per-probe statistics
# ---------------------------------------------------------------------------

@dataclass
class ProbeStats:
    """Computed statistics for a single probe result."""
    result_dir: Path
    probe_name: str
    total_ticks: int
    profit: float

    # Fill stats
    total_fills: int
    aggressive_fills: int
    passive_fills: int
    fill_rate: float  # fills per tick
    avg_fill_qty: float
    total_volume: int

    # Per-product breakdown
    pnl_by_product: dict[str, float]
    fills_by_product: dict[str, int]
    volume_by_product: dict[str, int]

    # Position
    final_positions: dict[str, int]

    # Fill details by price
    fills_by_price: dict[int, int]

    def save_json(self, path: Path | None = None) -> Path:
        """Write probe_summary.json."""
        if path is None:
            path = self.result_dir / "probe_summary.json"
        data = {
            "probe_name": self.probe_name,
            "total_ticks": self.total_ticks,
            "profit": self.profit,
            "fills": self.total_fills,
            "aggressive_fills": self.aggressive_fills,
            "passive_fills": self.passive_fills,
            "fill_rate": round(self.fill_rate, 6),
            "avg_fill_qty": round(self.avg_fill_qty, 2),
            "total_volume": self.total_volume,
            "pnl_by_product": self.pnl_by_product,
            "fills_by_product": self.fills_by_product,
            "volume_by_product": self.volume_by_product,
            "final_positions": self.final_positions,
            "fills_by_price": {str(k): v for k, v in self.fills_by_price.items()},
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        return path


def analyze_probe(result: ProbeResult, probe_name: str = "") -> ProbeStats:
    """Compute statistics for a probe result."""
    if not probe_name:
        probe_name = result.result_dir.name

    classified = classify_fills(result)
    total_ticks = len(result.timestamps)

    aggressive = [c for c in classified if c.classification == "aggressive"]
    passive = [c for c in classified if c.classification == "passive"]

    total_volume = sum(c.trade.quantity for c in classified)
    avg_qty = total_volume / len(classified) if classified else 0.0

    # Per-product PnL from trades + mark-to-market
    products = result.products
    cash: dict[str, float] = {p: 0.0 for p in products}
    pos: dict[str, int] = {p: 0 for p in products}

    for t in result.our_trades:
        if t.buyer == "SUBMISSION":
            pos[t.symbol] += t.quantity
            cash[t.symbol] -= t.price * t.quantity
        else:
            pos[t.symbol] -= t.quantity
            cash[t.symbol] += t.price * t.quantity

    pnl_by_product: dict[str, float] = {}
    for p in products:
        # Find final mid for mark-to-market
        final_mid = 0.0
        ts_list = sorted(set(ts for ts, prod in result.book if prod == p))
        if ts_list:
            last_snap = result.book.get((ts_list[-1], p))
            if last_snap and last_snap.mid is not None:
                final_mid = last_snap.mid
        pnl_by_product[p] = cash[p] + pos[p] * final_mid

    fills_by_product: dict[str, int] = {}
    volume_by_product: dict[str, int] = {}
    for c in classified:
        sym = c.trade.symbol
        fills_by_product[sym] = fills_by_product.get(sym, 0) + 1
        volume_by_product[sym] = volume_by_product.get(sym, 0) + c.trade.quantity

    # Fill distribution by price
    fills_by_price: dict[int, int] = {}
    for c in classified:
        px = int(c.trade.price)
        fills_by_price[px] = fills_by_price.get(px, 0) + c.trade.quantity

    final_positions = {p["symbol"]: p["quantity"] for p in result.positions if p.get("symbol") in products}

    return ProbeStats(
        result_dir=result.result_dir,
        probe_name=probe_name,
        total_ticks=total_ticks,
        profit=result.profit,
        total_fills=len(classified),
        aggressive_fills=len(aggressive),
        passive_fills=len(passive),
        fill_rate=len(classified) / total_ticks if total_ticks else 0.0,
        avg_fill_qty=avg_qty,
        total_volume=total_volume,
        pnl_by_product=pnl_by_product,
        fills_by_product=fills_by_product,
        volume_by_product=volume_by_product,
        final_positions=final_positions,
        fills_by_price=fills_by_price,
    )


# ---------------------------------------------------------------------------
# 3.4 — Cross-probe comparison
# ---------------------------------------------------------------------------

def compare_probes(stats_list: list[ProbeStats]) -> str:
    """Produce a formatted comparison table across probes."""
    if not stats_list:
        return "No probes to compare."

    header = f"{'Probe':<30} {'Fills':>6} {'Rate':>8} {'AvgQty':>7} {'Volume':>7} {'PnL':>10}"
    sep = "-" * len(header)
    lines = [header, sep]

    for s in stats_list:
        lines.append(
            f"{s.probe_name:<30} {s.total_fills:>6} {s.fill_rate:>8.4f} "
            f"{s.avg_fill_qty:>7.1f} {s.total_volume:>7} {s.profit:>10.2f}"
        )

    lines.append(sep)

    # Also show aggressive/passive breakdown
    lines.append("")
    lines.append(f"{'Probe':<30} {'Aggressive':>10} {'Passive':>10} {'PassiveRate':>12}")
    lines.append("-" * 62)
    for s in stats_list:
        passive_rate = s.passive_fills / s.total_ticks if s.total_ticks else 0
        lines.append(
            f"{s.probe_name:<30} {s.aggressive_fills:>10} {s.passive_fills:>10} "
            f"{passive_rate:>12.4f}"
        )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Analyze probe results from command line.

    Usage: python -m src.analyzer.probe_analysis <result_dir> [result_dir2 ...]
    """
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m src.analyzer.probe_analysis <result_dir> [...]")
        sys.exit(1)

    all_stats = []
    for dir_path in sys.argv[1:]:
        result = ProbeResult.from_dir(dir_path)
        stats = analyze_probe(result)
        out_path = stats.save_json()
        print(f"Analyzed {dir_path} → {out_path}")
        all_stats.append(stats)

    if len(all_stats) > 1:
        print("\n" + compare_probes(all_stats))
    elif all_stats:
        s = all_stats[0]
        print(f"\nProbe: {s.probe_name}")
        print(f"Ticks: {s.total_ticks}, Profit: {s.profit:.2f}")
        print(f"Fills: {s.total_fills} (aggressive={s.aggressive_fills}, passive={s.passive_fills})")
        print(f"Fill rate: {s.fill_rate:.4f}, Avg qty: {s.avg_fill_qty:.1f}")
        print(f"PnL by product: {s.pnl_by_product}")
        print(f"Fills by price: {s.fills_by_price}")


if __name__ == "__main__":
    main()
