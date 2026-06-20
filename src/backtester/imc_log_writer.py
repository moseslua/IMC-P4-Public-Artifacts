"""Emit backtest runs as IMC-format log files for jmerle's visualizer.

The output format is the same one the canonical IMC `Logger` class writes
when a strategy is deployed against IMC's simulator. It has three labeled
sections:

    Sandbox logs:
    { ... per-timestep JSON block ... }
    { ... }

    Activities log:
    day;timestamp;product;bid_price_1;bid_volume_1;...;mid_price;profit_and_loss
    0;0;KELP;...

    Trade History:
    []

The `Sandbox logs:` section is a stream of pretty-printed JSON objects
(indent=2), one per timestep, each with three fields: `sandboxLog`,
`lambdaLog`, and `timestamp`. The `lambdaLog` field is a **doubly**
JSON-stringified nested array:

    [compressed_state, compressed_orders, conversions, trader_data, logs]

jmerle's visualizer parses this by scanning each line for the prefix
`  "lambdaLog": `, locating the `[[` and the last `]`, then double-parsing.
Keeping the outer object pretty-printed (indent=2) is therefore NOT optional
— the parser relies on that exact prefix.

See ``vendor/visualizer/src/utils/algorithm.tsx`` for the reference parser.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.backtester.event_log import EventLog, Fill, TimestepEvent
from src.core.models import (
    ConversionObservation,
    Listing,
    Observation,
    Order,
    OrderDepth,
    Trade,
)


# Exact activities CSV header expected by jmerle's visualizer. Do not reorder.
_ACTIVITIES_HEADER = (
    "day;timestamp;product;"
    "bid_price_1;bid_volume_1;bid_price_2;bid_volume_2;bid_price_3;bid_volume_3;"
    "ask_price_1;ask_volume_1;ask_price_2;ask_volume_2;ask_price_3;ask_volume_3;"
    "mid_price;profit_and_loss"
)


# ----------------------------------------------------------------------------
# Compression helpers (match the canonical `Logger.compress_*` shapes)
# ----------------------------------------------------------------------------

def _compress_listings(listings: dict[str, Listing]) -> list[list[str]]:
    return [
        [listing.symbol, listing.product, listing.denomination]
        for listing in dict(sorted(listings.items())).values()
    ]


def _compress_order_depths(
    order_depths: dict[str, OrderDepth],
) -> dict[str, list[dict[int, int]]]:
    # {symbol: [buy_orders_dict, sell_orders_dict]} — sell_orders volumes are
    # NEGATIVE in our loader (see src/core/loader.py:51), which matches what
    # the visualizer expects.
    return {
        sym: [od.buy_orders, od.sell_orders]
        for sym, od in sorted(order_depths.items())
    }


def _compress_trades(
    trades: dict[str, list[Trade]],
) -> list[list[Any]]:
    out: list[list[Any]] = []
    for sym in sorted(trades):
        for t in trades[sym]:
            out.append([t.symbol, t.price, t.quantity, t.buyer, t.seller, t.timestamp])
    return out


def _compress_observations(obs: Observation) -> list[Any]:
    # Shape: [plainValueObservations, {symbol: [bid, ask, transportFees,
    # exportTariff, importTariff, sugarPrice, sunlightIndex]}]
    conv_compressed: dict[str, list[float]] = {}
    for sym, co in sorted(obs.conversionObservations.items()):
        conv_compressed[sym] = [
            co.bidPrice,
            co.askPrice,
            co.transportFees,
            co.exportTariff,
            co.importTariff,
            co.sugarPrice,
            co.sunlightIndex,
        ]
    return [obs.plainValueObservations, conv_compressed]


def _compress_orders(orders: dict[str, list[Order]]) -> list[list[Any]]:
    out: list[list[Any]] = []
    for sym in sorted(orders):
        for o in orders[sym]:
            out.append([o.symbol, o.price, o.quantity])
    return out


def _fills_to_own_trades(
    fills: list[Fill], timestamp: int
) -> dict[str, list[Trade]]:
    """Convert engine Fill records into own_trades for the *next* timestep."""
    out: dict[str, list[Trade]] = {}
    for f in fills:
        trade = Trade(
            symbol=f.symbol,
            price=f.price,
            quantity=abs(f.quantity),
            buyer="SUBMISSION" if f.side == "BUY" else "",
            seller="SUBMISSION" if f.side == "SELL" else "",
            timestamp=timestamp,
        )
        out.setdefault(f.symbol, []).append(trade)
    return out


# ----------------------------------------------------------------------------
# Activities CSV construction (per-product row per timestamp)
# ----------------------------------------------------------------------------

def _activities_row(
    *,
    day: int,
    timestamp: int,
    product: str,
    od: OrderDepth,
    mid_price: float,
    pnl: float,
) -> str:
    """Build one semicolon-delimited CSV row.

    Top-of-book is emitted at slots 1..3; empty slots are written as empty
    strings to match what IMC's native prices CSV does.
    """
    # Top 3 bids by descending price, top 3 asks by ascending price.
    bids_sorted = sorted(od.buy_orders.items(), key=lambda kv: -kv[0])[:3]
    asks_sorted = sorted(od.sell_orders.items(), key=lambda kv: kv[0])[:3]

    cells: list[str] = [str(day), str(timestamp), product]

    for i in range(3):
        if i < len(bids_sorted):
            price, vol = bids_sorted[i]
            cells.append(str(int(price)))
            cells.append(str(int(vol)))
        else:
            cells.append("")
            cells.append("")

    for i in range(3):
        if i < len(asks_sorted):
            price, vol = asks_sorted[i]
            cells.append(str(int(price)))
            # Asks have negative volume in our OrderDepth; the CSV expects
            # positive magnitudes.
            cells.append(str(abs(int(vol))))
        else:
            cells.append("")
            cells.append("")

    # mid_price: historical IMC format uses 1 decimal place (e.g. 10000.0).
    cells.append(f"{mid_price:.1f}")
    cells.append(f"{pnl:.1f}")

    return ";".join(cells)


# ----------------------------------------------------------------------------
# Sandbox log block construction
# ----------------------------------------------------------------------------

def _sandbox_block(
    event: TimestepEvent,
    *,
    own_trades_for_state: dict[str, list[Trade]],
) -> str:
    """Build one pretty-printed JSON block for the Sandbox logs: section.

    The output is an indent=2 JSON object with sandboxLog/lambdaLog/timestamp
    fields. The lambdaLog field value is the doubly-stringified nested array.
    """
    compressed_state = [
        event.timestamp,
        event.trader_data,
        _compress_listings(event.listings),
        _compress_order_depths(event.order_depths),
        _compress_trades(own_trades_for_state),
        _compress_trades(event.market_trades),
        dict(sorted(event.position.items())),
        _compress_observations(event.observations),
    ]
    compressed_orders = _compress_orders(event.submitted_orders)

    lambda_payload = [
        compressed_state,
        compressed_orders,
        event.conversions,
        event.trader_data,
        "",  # logs — strategy stdout, not captured here
    ]

    # Double-stringify: inner JSON dump with compact separators, then the
    # outer json.dumps wraps that string (escaping quotes/backslashes).
    inner = json.dumps(lambda_payload, separators=(",", ":"))

    outer = {
        "sandboxLog": "",
        "lambdaLog": inner,
        "timestamp": event.timestamp,
    }
    return json.dumps(outer, indent=2)


# ----------------------------------------------------------------------------
# Public entry point
# ----------------------------------------------------------------------------

def write_imc_log(
    event_log: EventLog,
    out_path: Path,
    *,
    day: int,
) -> None:
    """Emit a visualizer-ready .log file from an EventLog.

    Produces three sections: Sandbox logs, Activities log, Trade History.
    The file is written atomically via a temp file in the same directory.

    Args:
        event_log: Completed EventLog from `BacktestEngine.run(...)`.
        out_path: Destination `.log` file path.
        day: The day number the run was executed on (written into each
             activities row and used for visualizer display).
    """
    out_path = Path(out_path)
    events = event_log.events

    sandbox_blocks: list[str] = []
    activities_rows: list[str] = []
    all_market_trades: list[Trade] = []

    # IMC exposes each timestep's fills as own_trades in the NEXT state. So
    # when we build the sandbox block for event[i], we attach the fills that
    # happened at event[i-1] as own_trades.
    prev_fills: list[Fill] = []

    for ev in events:
        own_trades_for_state = _fills_to_own_trades(prev_fills, ev.timestamp)
        sandbox_blocks.append(_sandbox_block(ev, own_trades_for_state=own_trades_for_state))
        prev_fills = ev.fills

        # Activities rows: one per product at this timestamp. Iterate over
        # products present in order_depths (not position, which may contain
        # zero-entries for products without books yet).
        for product, od in sorted(ev.order_depths.items()):
            activities_rows.append(
                _activities_row(
                    day=day,
                    timestamp=ev.timestamp,
                    product=product,
                    od=od,
                    mid_price=ev.mid_prices.get(product, 0.0),
                    pnl=ev.pnl.get(product, 0.0),
                )
            )

        # Collect market trades for the Trade History section (optional but
        # nice — the visualizer renders them if present).
        for sym_trades in ev.market_trades.values():
            all_market_trades.extend(sym_trades)

    # Trade History: JSON array of trade dicts, matching the IMC on-disk format.
    trade_history = [
        {
            "timestamp": t.timestamp,
            "buyer": t.buyer or "",
            "seller": t.seller or "",
            "symbol": t.symbol,
            "currency": "SEASHELLS",
            "price": t.price,
            "quantity": abs(t.quantity),
        }
        for t in all_market_trades
    ]

    parts: list[str] = [
        "Sandbox logs:",
        "\n".join(sandbox_blocks),
        "",
        "",
        "Activities log:",
        _ACTIVITIES_HEADER,
        "\n".join(activities_rows),
        "",
        "",
        "Trade History:",
        json.dumps(trade_history, indent=2),
    ]
    content = "\n".join(parts) + "\n"

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp_path.write_text(content)
    tmp_path.replace(out_path)
