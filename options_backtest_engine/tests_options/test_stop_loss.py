"""Tests for src/options/stop_loss.py analyze_stop_policies."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.options.stop_loss import STOP_POLICY_COLUMNS, analyze_stop_policies


def _make_pnl(values: list[float], index: list[int] | None = None) -> pd.Series:
    """Helper to build a cumulative P&L Series."""
    if index is None:
        index = list(range(len(values)))
    return pd.Series(values, index=index, dtype="float64")


def _make_greeks(rows: list[dict]) -> pd.DataFrame:
    """Helper to build a greeks DataFrame with required columns."""
    df = pd.DataFrame(rows)
    for col in ["delta", "gamma", "theta", "vega", "vanna", "charm", "notional"]:
        if col not in df.columns:
            df[col] = 0.0
    return df


class TestEmptyInput:
    def test_empty_series_returns_empty_with_schema(self):
        out = analyze_stop_policies(pd.Series([], dtype="float64"))
        assert out.empty
        assert list(out.columns) == STOP_POLICY_COLUMNS


class TestHardStop:
    def test_hard_stop_triggers_when_pnl_drops_below_threshold(self):
        # P&L starts at 0, dips to -500 at t=1, then recovers
        pnl = _make_pnl([0.0, -500.0, -200.0, 100.0])
        out = analyze_stop_policies(pnl, hard_stop_loss=-300.0)

        row = out[out["policy"] == "hard"].iloc[0]
        assert row["triggered"] == True
        assert row["exit_timestamp"] == 1
        assert row["exit_pnl"] == pytest.approx(-500.0)
        # Max future P&L after t=1 is 100.0
        assert row["regret"] == pytest.approx(100.0 - (-500.0))

    def test_hard_stop_not_triggered_exits_at_end(self):
        pnl = _make_pnl([0.0, 100.0, 200.0, 150.0])
        out = analyze_stop_policies(pnl, hard_stop_loss=-1000.0)

        row = out[out["policy"] == "hard"].iloc[0]
        assert row["triggered"] == False
        assert row["exit_timestamp"] == 3
        assert row["exit_pnl"] == pytest.approx(150.0)
        assert row["regret"] == pytest.approx(0.0)

    def test_hard_stop_on_first_tick(self):
        pnl = _make_pnl([-1500.0, -1200.0, -1000.0])
        out = analyze_stop_policies(pnl, hard_stop_loss=-1000.0)

        row = out[out["policy"] == "hard"].iloc[0]
        assert row["triggered"] == True
        assert row["exit_timestamp"] == 0
        assert row["exit_pnl"] == pytest.approx(-1500.0)


class TestTrailingStop:
    def test_trailing_stop_triggers_on_drawdown(self):
        # Running max = 1000 at t=2, then drops 6% (below 950)
        pnl = _make_pnl([0.0, 500.0, 1000.0, 940.0, 900.0])
        out = analyze_stop_policies(pnl, trailing_stop_pct=0.05)

        row = out[out["policy"] == "trailing"].iloc[0]
        assert row["triggered"] == True
        assert row["exit_timestamp"] == 3
        assert row["exit_pnl"] == pytest.approx(940.0)
        # Max future is 900 (since it keeps dropping), regret = 900 - 940 = -40
        assert row["regret"] == pytest.approx(-40.0)

    def test_trailing_stop_not_triggered_when_within_tolerance(self):
        pnl = _make_pnl([0.0, 500.0, 1000.0, 980.0, 990.0])
        out = analyze_stop_policies(pnl, trailing_stop_pct=0.05)

        row = out[out["policy"] == "trailing"].iloc[0]
        assert row["triggered"] == False
        assert row["exit_timestamp"] == 4
        assert row["exit_pnl"] == pytest.approx(990.0)
        assert row["regret"] == pytest.approx(0.0)

    def test_trailing_stop_never_rises(self):
        # Running max never increases, so threshold stays at first value
        pnl = _make_pnl([0.0, -100.0, -200.0, -300.0])
        out = analyze_stop_policies(pnl, trailing_stop_pct=0.05)

        row = out[out["policy"] == "trailing"].iloc[0]
        # First tick: 0.0 < 0.0 * 0.95 = 0.0  → False (not <)
        # Second tick: -100 < 0.0 * 0.95 = 0.0 → True
        assert row["triggered"] == True
        assert row["exit_timestamp"] == 1
        assert row["exit_pnl"] == pytest.approx(-100.0)


class TestGreekStop:
    def test_greek_stop_triggers_on_delta_breach(self):
        pnl = _make_pnl([0.0, 100.0, 200.0, 300.0])
        greeks = _make_greeks([
            {"timestamp": 0, "strike": 100, "side": "C", "delta": 5.0, "gamma": 0.0},
            {"timestamp": 1, "strike": 100, "side": "C", "delta": 15.0, "gamma": 0.0},
            {"timestamp": 2, "strike": 100, "side": "C", "delta": 25.0, "gamma": 0.0},
            {"timestamp": 3, "strike": 100, "side": "C", "delta": 10.0, "gamma": 0.0},
        ])
        out = analyze_stop_policies(pnl, greeks_df=greeks, delta_stop_threshold=20.0)

        row = out[out["policy"] == "greek"].iloc[0]
        assert row["triggered"] == True
        assert row["exit_timestamp"] == 2
        assert row["exit_pnl"] == pytest.approx(200.0)

    def test_greek_stop_triggers_on_gamma_breach(self):
        pnl = _make_pnl([0.0, 100.0, 200.0, 300.0])
        greeks = _make_greeks([
            {"timestamp": 0, "strike": 100, "side": "C", "delta": 5.0, "gamma": 0.0},
            {"timestamp": 1, "strike": 100, "side": "C", "delta": 5.0, "gamma": 10.0},
            {"timestamp": 2, "strike": 100, "side": "C", "delta": 5.0, "gamma": 25.0},
        ])
        out = analyze_stop_policies(pnl, greeks_df=greeks, delta_stop_threshold=20.0)

        row = out[out["policy"] == "greek"].iloc[0]
        assert row["triggered"] == True
        assert row["exit_timestamp"] == 2
        assert row["exit_pnl"] == pytest.approx(200.0)

    def test_greek_stop_aggregates_across_strikes(self):
        pnl = _make_pnl([0.0, 100.0, 200.0])
        greeks = _make_greeks([
            {"timestamp": 0, "strike": 100, "side": "C", "delta": 8.0, "gamma": 0.0},
            {"timestamp": 0, "strike": 105, "side": "C", "delta": 8.0, "gamma": 0.0},
            {"timestamp": 1, "strike": 100, "side": "C", "delta": 12.0, "gamma": 0.0},
            {"timestamp": 1, "strike": 105, "side": "C", "delta": 12.0, "gamma": 0.0},
        ])
        # Total delta at t=0 = 16, t=1 = 24  → breach at t=1
        out = analyze_stop_policies(pnl, greeks_df=greeks, delta_stop_threshold=20.0)

        row = out[out["policy"] == "greek"].iloc[0]
        assert row["triggered"] == True
        assert row["exit_timestamp"] == 1
        assert row["exit_pnl"] == pytest.approx(100.0)

    def test_greek_stop_never_triggered(self):
        pnl = _make_pnl([0.0, 100.0, 200.0])
        greeks = _make_greeks([
            {"timestamp": 0, "strike": 100, "side": "C", "delta": 5.0, "gamma": 0.0},
            {"timestamp": 1, "strike": 100, "side": "C", "delta": 10.0, "gamma": 0.0},
        ])
        out = analyze_stop_policies(pnl, greeks_df=greeks, delta_stop_threshold=20.0)

        row = out[out["policy"] == "greek"].iloc[0]
        assert row["triggered"] == False
        assert row["exit_timestamp"] == 2
        assert row["exit_pnl"] == pytest.approx(200.0)
        assert row["regret"] == pytest.approx(0.0)

    def test_greek_stop_no_greeks_df(self):
        pnl = _make_pnl([0.0, -500.0, -1000.0])
        out = analyze_stop_policies(pnl, greeks_df=None)

        row = out[out["policy"] == "greek"].iloc[0]
        assert row["triggered"] == False
        assert row["exit_timestamp"] == 2
        assert row["exit_pnl"] == pytest.approx(-1000.0)


class TestPostExitSharpe:
    def test_post_exit_sharpe_computed_when_enough_points(self):
        # After exit at t=1, returns at t=2,3,4 are 10, -5, 5
        pnl = _make_pnl([0.0, -500.0, -490.0, -495.0, -490.0])
        out = analyze_stop_policies(pnl, hard_stop_loss=-300.0)

        row = out[out["policy"] == "hard"].iloc[0]
        assert row["triggered"] == True
        assert row["exit_timestamp"] == 1
        post_returns = pd.Series([-490.0, -495.0, -490.0]).diff().dropna()
        expected_sharpe = post_returns.mean() / post_returns.std()
        assert row["post_exit_sharpe"] == pytest.approx(expected_sharpe)

    def test_post_exit_sharpe_nan_when_single_remaining_tick(self):
        # Exit at t=1, only t=2 remains → 1 return, std is undefined
        pnl = _make_pnl([0.0, -500.0, -490.0])
        out = analyze_stop_policies(pnl, hard_stop_loss=-300.0)

        row = out[out["policy"] == "hard"].iloc[0]
        assert row["triggered"] == True
        assert math.isnan(row["post_exit_sharpe"])

    def test_post_exit_sharpe_nan_for_single_tick_series(self):
        pnl = _make_pnl([-1500.0])
        out = analyze_stop_policies(pnl, hard_stop_loss=-1000.0)

        row = out[out["policy"] == "hard"].iloc[0]
        assert row["triggered"] == True
        assert math.isnan(row["post_exit_sharpe"])


class TestNoStopTriggered:
    def test_all_policies_exit_at_end_when_no_trigger(self):
        pnl = _make_pnl([0.0, 100.0, 200.0, 300.0])
        greeks = _make_greeks([
            {"timestamp": 0, "strike": 100, "side": "C", "delta": 5.0, "gamma": 0.0},
            {"timestamp": 1, "strike": 100, "side": "C", "delta": 5.0, "gamma": 0.0},
        ])
        out = analyze_stop_policies(
            pnl,
            greeks_df=greeks,
            hard_stop_loss=-1000.0,
            trailing_stop_pct=0.50,
            delta_stop_threshold=100.0,
        )

        for policy in ["hard", "trailing", "greek"]:
            row = out[out["policy"] == policy].iloc[0]
            assert row["triggered"] == False
            assert row["exit_timestamp"] == 3
            assert row["exit_pnl"] == pytest.approx(300.0)
            assert row["regret"] == pytest.approx(0.0)
