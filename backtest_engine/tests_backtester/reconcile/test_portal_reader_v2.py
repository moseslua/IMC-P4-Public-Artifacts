"""Test v1/v2 branch selection in `parse_portal_log`.

v1 logs (pre-§C): compressed state is an 8-tuple. Parser reconstructs
per-tick market_trades from tradeHistory via synthesize_aggressor_trades.

v2 logs (§C+, Logger emits `"v2:fresh_mt"` at state[8]): compressed state
is a 9-tuple. Parser trusts state[5] directly as per-tick fresh.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.backtester.reconcile.portal_reader import (
    V2_FRESH_MT_MARKER,
    parse_portal_log,
)


def _make_tick(ts: int, market_trades: list[list], *, v2: bool) -> dict:
    """Build one lambdaLog entry as it would appear in a portal download."""
    state = [
        ts,               # 0 timestamp
        "",               # 1 traderData
        [],               # 2 listings
        {},               # 3 order_depths
        [],               # 4 own_trades
        market_trades,    # 5 market_trades (fresh if v2, sticky if v1)
        {},               # 6 position
        [{}, {}],         # 7 observations
    ]
    if v2:
        state.append(V2_FRESH_MT_MARKER)  # 8 marker
    lambda_log = json.dumps([state, [], 0, "", ""])
    return {"sandboxLog": "", "lambdaLog": lambda_log, "timestamp": ts}


def _make_log(
    logs: list[dict],
    trade_history: list[dict],
    activities_csv: str = "",
) -> dict:
    return {
        "submissionId": "test",
        "activitiesLog": activities_csv,
        "logs": logs,
        "tradeHistory": trade_history,
    }


def _write_and_parse(tmp_path: Path, envelope: dict):
    p = tmp_path / "test.log"
    p.write_text(json.dumps(envelope))
    return parse_portal_log(p)


class TestV2MarkerDetection:
    def test_v2_log_trusts_fresh_state5(self, tmp_path):
        """Every tick has the marker → parser uses state[5] directly, does
        NOT reconstruct from tradeHistory."""
        logs = [
            # tick 0: state[5] empty (no fresh trades)
            _make_tick(0, [], v2=True),
            # tick 100: state[5] has ONE fresh trade
            _make_tick(100, [["OSM", 100, 5, "", "", 100]], v2=True),
        ]
        # tradeHistory contains a DIFFERENT trade — parser should NOT use it
        # when the v2 marker is present.
        trade_history = [
            {"symbol": "OSM", "price": 999, "quantity": 1, "buyer": "a",
             "seller": "b", "timestamp": 50},
        ]
        run = _write_and_parse(tmp_path, _make_log(logs, trade_history))

        # Tick 0: market_trades should be empty (not reconstructed from history)
        assert run.ticks[0].market_trades == {}
        # Tick 100: should contain exactly the trade from state[5], NOT from tradeHistory
        assert "OSM" in run.ticks[1].market_trades
        assert len(run.ticks[1].market_trades["OSM"]) == 1
        assert run.ticks[1].market_trades["OSM"][0].price == 100  # from state[5], not 999 from history

    def test_v1_log_reconstructs_from_tradehistory(self, tmp_path):
        """No marker → parser uses the existing synthesize path."""
        logs = [
            # v1: no state[8] — state[5] is sticky and trusted by the old code
            _make_tick(0, [["OSM", 999, 1, "a", "b", 0]], v2=False),
            _make_tick(100, [["OSM", 999, 1, "a", "b", 0]], v2=False),  # same sticky row
        ]
        trade_history = [
            {"symbol": "OSM", "price": 100, "quantity": 5, "buyer": "",
             "seller": "SUBMISSION", "timestamp": 100},
        ]
        run = _write_and_parse(tmp_path, _make_log(logs, trade_history))

        # Tick 100: reconstructed from tradeHistory. Synthesis promoted the
        # SUBMISSION-as-seller row → buyer=BOT_AGGRESSOR, seller=""
        trades_at_100 = run.ticks[1].market_trades.get("OSM", [])
        assert len(trades_at_100) == 1
        assert trades_at_100[0].buyer == "BOT_AGGRESSOR"
        assert trades_at_100[0].price == 100

        # Tick 0: tradeHistory has no ts=0 entry → empty (the sticky state[5]
        # row is NOT used; v1 reconstruction overrides it from tradeHistory).
        assert run.ticks[0].market_trades == {}

    def test_mixed_ticks_force_reconstruction(self, tmp_path):
        """If ANY tick lacks the marker, the whole run falls back to v1
        reconstruction. A single pre-v2 tick poisons the well."""
        logs = [
            _make_tick(0, [], v2=True),     # has marker
            _make_tick(100, [], v2=False),  # no marker — forces reconstruction
        ]
        trade_history = [
            {"symbol": "OSM", "price": 200, "quantity": 3, "buyer": "bot1",
             "seller": "bot2", "timestamp": 100},
        ]
        run = _write_and_parse(tmp_path, _make_log(logs, trade_history))

        # Both ticks should come from tradeHistory reconstruction now,
        # not from state[5]. The tick at ts=100 picks up the bot-bot trade.
        assert "OSM" in run.ticks[1].market_trades
        assert run.ticks[1].market_trades["OSM"][0].price == 200

    def test_empty_logs_runs_parse_cleanly(self, tmp_path):
        """Zero ticks → no error, no market_trades."""
        run = _write_and_parse(tmp_path, _make_log([], []))
        assert run.ticks == []

    def test_marker_value_must_match_exactly(self, tmp_path):
        """A different string at state[8] does NOT trigger v2 mode — we
        require exact equality to `"v2:fresh_mt"`. This prevents accidental
        promotion of unrelated-schema logs."""
        bad_state = [0, "", [], {}, [], [], {}, [{}, {}], "v3:something_else"]
        lambda_log = json.dumps([bad_state, [], 0, "", ""])
        logs = [{"sandboxLog": "", "lambdaLog": lambda_log, "timestamp": 0}]
        trade_history = [
            {"symbol": "OSM", "price": 50, "quantity": 1, "buyer": "a",
             "seller": "b", "timestamp": 0},
        ]
        run = _write_and_parse(tmp_path, _make_log(logs, trade_history))
        # Should fall through to v1 reconstruction
        assert run.ticks[0].market_trades.get("OSM", [])[0].price == 50


class TestV1FallbackBackwardCompat:
    """Smoke-check: the existing real v1 portal logs still parse correctly
    after the v1/v2 branching was added."""

    def test_real_v1_log_still_parses(self):
        log = Path("backtests/portal/round-2/282720/282720.log")
        if not log.is_file():
            pytest.skip(f"portal log not available: {log}")
        run = parse_portal_log(log)
        assert len(run.ticks) == 1000
        # At least some ticks have market_trades (reconstructed from tradeHistory)
        any_with_trades = any(tick.market_trades for tick in run.ticks)
        assert any_with_trades
