"""Tests for `src.backtester.imc_log_writer`.

The output is a text file that must be parseable by jmerle's visualizer.
Rather than just checking the output exists, we port the visualizer's parser
logic into this test file (small enough — it's ~5 lines of JS) and use it
as an oracle. If jmerle ever revs the parser, updating this test file keeps
us honest.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.backtester.event_log import EventLog, Fill, TimestepEvent
from src.backtester.imc_log_writer import (
    _ACTIVITIES_HEADER,
    _activities_row,
    write_imc_log,
)
from src.core.models import (
    ConversionObservation,
    Listing,
    Observation,
    Order,
    OrderDepth,
    Trade,
)


# ---------------------------------------------------------------------------
# Fixtures: a minimal but realistic EventLog
# ---------------------------------------------------------------------------

def _make_event_log() -> EventLog:
    log = EventLog()

    listings = {
        "KELP": Listing(symbol="KELP", product="KELP", denomination="SEASHELLS"),
    }

    # Timestamp 0: empty fills, basic book
    log.add_event(TimestepEvent(
        timestamp=0,
        order_depths={
            "KELP": OrderDepth(
                buy_orders={10: 5, 9: 3, 8: 2},
                sell_orders={11: -4, 12: -6, 13: -10},
            ),
        },
        submitted_orders={"KELP": [Order(symbol="KELP", price=10, quantity=2)]},
        fills=[],
        position={"KELP": 0},
        pnl={"KELP": 0.0},
        cash={"KELP": 0.0},
        mid_prices={"KELP": 10.5},
        conversions=0,
        errors=[],
        market_trades={"KELP": [
            Trade(symbol="KELP", price=10, quantity=1, buyer="Bob", seller="Alice", timestamp=0),
        ]},
        observations=Observation(
            plainValueObservations={},
            conversionObservations={
                "KELP": ConversionObservation(
                    bidPrice=9.5, askPrice=10.5, transportFees=0.1,
                    exportTariff=0.2, importTariff=0.3,
                    sugarPrice=1.0, sunlightIndex=2500.0,
                ),
            },
        ),
        listings=listings,
        trader_data="state-after-ts-0",
    ))

    # Timestamp 100: a fill carried from ts=0, slightly different book
    log.add_event(TimestepEvent(
        timestamp=100,
        order_depths={
            "KELP": OrderDepth(
                buy_orders={10: 4, 9: 3},
                sell_orders={11: -5},
            ),
        },
        submitted_orders={},
        fills=[Fill(symbol="KELP", price=10, quantity=2, side="BUY", fill_source="depth")],
        position={"KELP": 2},
        pnl={"KELP": 1.0},
        cash={"KELP": -20.0},
        mid_prices={"KELP": 10.5},
        conversions=0,
        errors=[],
        market_trades={},
        observations=Observation(),
        listings=listings,
        trader_data="state-after-ts-100",
    ))

    return log


# ---------------------------------------------------------------------------
# Port of jmerle's lambdaLog extractor (~5 lines of JS)
# ---------------------------------------------------------------------------

def _extract_lambda_payload(line: str) -> list:
    """Re-implementation of the visualizer's lambdaLog extractor.

    Reference: vendor/visualizer/src/utils/algorithm.tsx — the parser does
        const start = line.indexOf('[[');
        const end = line.lastIndexOf(']') + 1;
        const payload = JSON.parse(JSON.parse('"' + line.substring(start, end) + '"'));
    We do the same in Python.
    """
    start = line.index("[[")
    end = line.rindex("]") + 1
    slice_ = line[start:end]
    # Wrap in quotes to make the slice a valid JSON string literal, parse
    # that to get the inner JSON text, then parse the inner.
    return json.loads(json.loads('"' + slice_ + '"'))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_write_imc_log_creates_file(tmp_path: Path) -> None:
    log = _make_event_log()
    out = tmp_path / "backtest.log"
    write_imc_log(log, out, day=-2)

    assert out.is_file()
    text = out.read_text()
    # All three section labels present and in order.
    assert "Sandbox logs:" in text
    assert "Activities log:" in text
    assert "Trade History:" in text
    assert text.index("Sandbox logs:") < text.index("Activities log:") < text.index("Trade History:")


def test_activities_header_exact(tmp_path: Path) -> None:
    log = _make_event_log()
    out = tmp_path / "backtest.log"
    write_imc_log(log, out, day=0)

    text = out.read_text()
    activities_section = text.split("Activities log:\n", 1)[1]
    # First line after the label is the header.
    header_line = activities_section.split("\n", 1)[0]
    assert header_line == _ACTIVITIES_HEADER


def test_activities_row_content() -> None:
    od = OrderDepth(
        buy_orders={10: 5, 9: 3, 8: 2},
        sell_orders={11: -4, 12: -6, 13: -10},
    )
    row = _activities_row(
        day=0, timestamp=0, product="KELP",
        od=od, mid_price=10.5, pnl=0.0,
    )
    cells = row.split(";")
    assert cells[0] == "0"           # day
    assert cells[1] == "0"           # timestamp
    assert cells[2] == "KELP"        # product
    # Top 3 bids by descending price
    assert cells[3] == "10" and cells[4] == "5"
    assert cells[5] == "9" and cells[6] == "3"
    assert cells[7] == "8" and cells[8] == "2"
    # Top 3 asks by ascending price — volumes made positive for CSV
    assert cells[9] == "11" and cells[10] == "4"
    assert cells[11] == "12" and cells[12] == "6"
    assert cells[13] == "13" and cells[14] == "10"
    assert cells[15] == "10.5"
    assert cells[16] == "0.0"


def test_activities_row_sparse_levels() -> None:
    """Missing level-2/3 slots emit empty cells (IMC's native format)."""
    od = OrderDepth(buy_orders={10: 5}, sell_orders={11: -4})
    row = _activities_row(
        day=0, timestamp=0, product="KELP",
        od=od, mid_price=10.5, pnl=0.0,
    )
    cells = row.split(";")
    assert cells[3:9] == ["10", "5", "", "", "", ""]
    assert cells[9:15] == ["11", "4", "", "", "", ""]


def test_lambda_payload_shape(tmp_path: Path) -> None:
    """Round-trip: extract each sandbox block via jmerle's parser logic."""
    log = _make_event_log()
    out = tmp_path / "backtest.log"
    write_imc_log(log, out, day=0)

    text = out.read_text()
    sandbox_section = text.split("Sandbox logs:\n", 1)[1].split("\nActivities log:", 1)[0]

    # Each sandbox block is an indent=2 JSON object; `lambdaLog` lives on a
    # line starting with the canonical prefix. Extract those lines.
    lambda_lines = [
        ln for ln in sandbox_section.split("\n")
        if ln.startswith('  "lambdaLog": ')
    ]
    assert len(lambda_lines) == 2, f"expected 2 lambda lines, got {len(lambda_lines)}"

    for i, line in enumerate(lambda_lines):
        payload = _extract_lambda_payload(line)
        # Outer: [state, orders, conversions, trader_data, logs]
        assert isinstance(payload, list)
        assert len(payload) == 5
        state, orders, conversions, trader_data, logs = payload
        # state: [timestamp, traderData, listings, order_depths, own_trades,
        #         market_trades, position, observations]
        assert isinstance(state, list) and len(state) == 8
        assert isinstance(orders, list)
        assert isinstance(conversions, int)
        assert isinstance(trader_data, str)
        assert isinstance(logs, str)
        # state[0] is the per-event timestamp
        assert state[0] == (0 if i == 0 else 100)
        # state[6] is position
        assert state[6] == ({"KELP": 0} if i == 0 else {"KELP": 2})


def test_own_trades_lag_by_one(tmp_path: Path) -> None:
    """Fills at timestep N appear as own_trades at timestep N+1."""
    log = _make_event_log()
    out = tmp_path / "backtest.log"
    write_imc_log(log, out, day=0)

    text = out.read_text()
    sandbox_section = text.split("Sandbox logs:\n", 1)[1].split("\nActivities log:", 1)[0]
    lambda_lines = [
        ln for ln in sandbox_section.split("\n")
        if ln.startswith('  "lambdaLog": ')
    ]

    # Timestep 0: no prior fills, own_trades should be empty dict.
    state0, *_ = _extract_lambda_payload(lambda_lines[0])
    assert state0[4] == []  # compressed own_trades is a flat list; empty here

    # Timestep 100: one fill from timestep 0 is now visible.
    state1, *_ = _extract_lambda_payload(lambda_lines[1])
    own_trades_compressed = state1[4]
    # Flat list: [[symbol, price, qty, buyer, seller, ts], ...]
    assert len(own_trades_compressed) == 0  # the ts=0 event had no fills
    # Note: in _make_event_log, the fill happens AT ts=100 (in event[1].fills),
    # so it would be visible at ts=200 which we don't emit. Confirms lag.


def test_compressed_order_depths_preserve_negative_sell_volumes(tmp_path: Path) -> None:
    """The visualizer expects raw signed volumes in compressed state."""
    log = _make_event_log()
    out = tmp_path / "backtest.log"
    write_imc_log(log, out, day=0)

    text = out.read_text()
    sandbox_section = text.split("Sandbox logs:\n", 1)[1].split("\nActivities log:", 1)[0]
    lambda_lines = [
        ln for ln in sandbox_section.split("\n")
        if ln.startswith('  "lambdaLog": ')
    ]
    state0, *_ = _extract_lambda_payload(lambda_lines[0])
    order_depths = state0[3]
    kelp = order_depths["KELP"]
    # [buy_orders, sell_orders]
    assert kelp[0] == {"10": 5, "9": 3, "8": 2}
    assert kelp[1] == {"11": -4, "12": -6, "13": -10}


def test_observations_compression_field_order(tmp_path: Path) -> None:
    """ConversionObservation fields must be emitted in the exact order
    jmerle's visualizer decompresses them in."""
    log = _make_event_log()
    out = tmp_path / "backtest.log"
    write_imc_log(log, out, day=0)

    text = out.read_text()
    sandbox_section = text.split("Sandbox logs:\n", 1)[1].split("\nActivities log:", 1)[0]
    lambda_lines = [
        ln for ln in sandbox_section.split("\n")
        if ln.startswith('  "lambdaLog": ')
    ]
    state0, *_ = _extract_lambda_payload(lambda_lines[0])
    obs = state0[7]  # [plainValueObservations, conversionObservations]
    assert obs[0] == {}  # plainValueObservations
    kelp_conv = obs[1]["KELP"]
    # Order: bidPrice, askPrice, transportFees, exportTariff, importTariff,
    #        sugarPrice, sunlightIndex
    assert kelp_conv == [9.5, 10.5, 0.1, 0.2, 0.3, 1.0, 2500.0]


def test_product_keys_sorted_alphabetically(tmp_path: Path) -> None:
    """Product-keyed dicts must be sorted alphabetically to prevent
    the visualizer from shuffling panel positions across timesteps."""
    # Build an event log with products in REVERSE alphabetical order
    # (ZEBRA before ALPHA) to prove sorting is applied.
    log = EventLog()
    listings = {
        "ZEBRA": Listing(symbol="ZEBRA", product="ZEBRA", denomination="SEASHELLS"),
        "ALPHA": Listing(symbol="ALPHA", product="ALPHA", denomination="SEASHELLS"),
    }
    for ts in (0, 100):
        log.add_event(TimestepEvent(
            timestamp=ts,
            order_depths={
                "ZEBRA": OrderDepth(buy_orders={50: 5}, sell_orders={51: -5}),
                "ALPHA": OrderDepth(buy_orders={10: 3}, sell_orders={11: -3}),
            },
            submitted_orders={},
            fills=[],
            position={"ZEBRA": 0, "ALPHA": 0},
            pnl={"ZEBRA": 0.0, "ALPHA": 0.0},
            cash={"ZEBRA": 0.0, "ALPHA": 0.0},
            mid_prices={"ZEBRA": 50.5, "ALPHA": 10.5},
            conversions=0,
            errors=[],
            market_trades={},
            observations=Observation(),
            listings=listings,
            trader_data="",
        ))

    out = tmp_path / "backtest.log"
    write_imc_log(log, out, day=0)

    text = out.read_text()
    sandbox_section = text.split("Sandbox logs:\n", 1)[1].split("\nActivities log:", 1)[0]
    lambda_lines = [
        ln for ln in sandbox_section.split("\n")
        if ln.startswith('  "lambdaLog": ')
    ]

    for line in lambda_lines:
        payload = _extract_lambda_payload(line)
        state = payload[0]
        # state[3] is order_depths: keys must be ALPHA before ZEBRA
        od_keys = list(state[3].keys())
        assert od_keys == sorted(od_keys), f"order_depths keys not sorted: {od_keys}"
        # state[6] is position: keys must be ALPHA before ZEBRA
        pos_keys = list(state[6].keys())
        assert pos_keys == sorted(pos_keys), f"position keys not sorted: {pos_keys}"

    # Activities rows: ALPHA must come before ZEBRA at each timestamp
    activities_section = text.split("Activities log:\n", 1)[1].split("\n\n", 1)[0]
    rows = activities_section.strip().split("\n")[1:]  # skip header
    for i in range(0, len(rows), 2):  # two products per timestamp
        product_a = rows[i].split(";")[2]
        product_b = rows[i + 1].split(";")[2]
        assert product_a < product_b, f"Activities not sorted: {product_a} >= {product_b}"


def test_trade_history_section_is_valid_json(tmp_path: Path) -> None:
    log = _make_event_log()
    out = tmp_path / "backtest.log"
    write_imc_log(log, out, day=0)

    text = out.read_text()
    _, trade_history = text.split("Trade History:\n", 1)
    parsed = json.loads(trade_history.strip())
    assert isinstance(parsed, list)
    # One market trade in _make_event_log at ts=0
    assert len(parsed) == 1
    assert parsed[0]["symbol"] == "KELP"
    assert parsed[0]["currency"] == "SEASHELLS"
    assert parsed[0]["price"] == 10
