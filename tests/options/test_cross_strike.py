"""Unit tests for src/options/cross_strike.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.options.cross_strike import explore_cross_strike_spreads


def _make_chain(
    timestamp: int = 1,
    underlying_mid: float = 100.0,
    tte: float = 0.25,
    strikes: list[int] | None = None,
    call_mids: list[float] | None = None,
    put_mids: list[float] | None = None,
    spreads: list[float] | None = None,
    depth_bid: int = 10,
    depth_ask: int = 10,
) -> pd.DataFrame:
    """Build a minimal normalized chain with synthetic data."""
    if strikes is None:
        strikes = [90, 95, 100, 105, 110]
    if call_mids is None:
        call_mids = [10.5, 6.5, 3.5, 1.5, 0.5]
    if put_mids is None:
        put_mids = [0.5, 1.5, 3.5, 6.5, 10.5]
    if spreads is None:
        spreads = [1.0] * len(strikes)

    rows = []
    for K, c_mid, p_mid, spr in zip(strikes, call_mids, put_mids, spreads):
        rows.append(
            {
                "timestamp": timestamp,
                "underlying_mid": underlying_mid,
                "strike": K,
                "side": "C",
                "tte": tte,
                "bid": int(np.floor(c_mid)),
                "ask": int(np.ceil(c_mid)) + 1,
                "mid": c_mid,
                "spread": spr,
                "iv": 0.20,
                "moneyness": 0.0,
                "smile_residual": np.nan,
                "theo_residual": np.nan,
                "depth_bid": depth_bid,
                "depth_ask": depth_ask,
                "last_trade_price": int(c_mid),
                "last_trade_qty": 1,
                "last_trade_side": "C",
            }
        )
        rows.append(
            {
                "timestamp": timestamp,
                "underlying_mid": underlying_mid,
                "strike": K,
                "side": "P",
                "tte": tte,
                "bid": int(np.floor(p_mid)),
                "ask": int(np.ceil(p_mid)) + 1,
                "mid": p_mid,
                "spread": spr,
                "iv": 0.20,
                "moneyness": 0.0,
                "smile_residual": np.nan,
                "theo_residual": np.nan,
                "depth_bid": depth_bid,
                "depth_ask": depth_ask,
                "last_trade_price": int(p_mid),
                "last_trade_qty": 1,
                "last_trade_side": "P",
            }
        )
    return pd.DataFrame(rows)


class TestExploreCrossStrikeSpreads:
    def test_empty_chain_returns_empty(self):
        result = explore_cross_strike_spreads(pd.DataFrame())
        assert result.empty
        assert list(result.columns) == [
            "trade_type",
            "strikes",
            "sides",
            "legs",
            "theoretical_edge",
            "width",
            "edge_ratio",
            "headroom",
        ]

    def test_vertical_call_spread_detected(self):
        # K1=95 C=15, K2=100 C=2 → spread=13, width=5, edge=8
        # spread_cost=2, 8>4 passes, ratio=1.6
        df = _make_chain(
            strikes=[95, 100],
            call_mids=[15.0, 2.0],
            put_mids=[0.5, 3.5],
        )
        result = explore_cross_strike_spreads(df, min_edge_ratio=0.5)
        rows = result[result["trade_type"] == "c_spread"]
        assert len(rows) == 1
        assert rows.iloc[0]["strikes"] == [95, 100]
        assert rows.iloc[0]["sides"] == ["C", "C"]
        assert rows.iloc[0]["theoretical_edge"] == pytest.approx(8.0)
        assert rows.iloc[0]["width"] == 5.0
        assert rows.iloc[0]["edge_ratio"] == pytest.approx(1.6)

    def test_vertical_put_spread_detected(self):
        # K1=95 P=2, K2=100 P=15 → spread=13, width=5, edge=8
        df = _make_chain(
            strikes=[95, 100],
            call_mids=[10.0, 2.0],
            put_mids=[2.0, 15.0],
        )
        result = explore_cross_strike_spreads(df, min_edge_ratio=0.5)
        rows = result[result["trade_type"] == "p_spread"]
        assert len(rows) == 1
        assert rows.iloc[0]["strikes"] == [95, 100]
        assert rows.iloc[0]["sides"] == ["P", "P"]
        assert rows.iloc[0]["theoretical_edge"] == pytest.approx(8.0)
        assert rows.iloc[0]["width"] == 5.0

    def test_synthetic_forward_detected(self):
        # K=100, C=10, P=1, F=100 → syn=109, edge=9
        df = _make_chain(
            strikes=[100],
            call_mids=[10.0],
            put_mids=[1.0],
        )
        result = explore_cross_strike_spreads(df, min_edge_ratio=0.5)
        rows = result[result["trade_type"] == "synthetic_forward"]
        assert len(rows) == 1
        assert rows.iloc[0]["strikes"] == [100]
        assert rows.iloc[0]["sides"] == ["C", "P"]
        assert rows.iloc[0]["theoretical_edge"] == pytest.approx(9.0)
        assert rows.iloc[0]["width"] == 1.0

    def test_risk_reversal_detected(self):
        # K=100, C=10, P=1, F=100 → edge=|10-1-(100-100)|=9
        df = _make_chain(
            strikes=[100],
            call_mids=[10.0],
            put_mids=[1.0],
        )
        result = explore_cross_strike_spreads(df, min_edge_ratio=0.5)
        rows = result[result["trade_type"] == "risk_reversal"]
        assert len(rows) == 1
        assert rows.iloc[0]["strikes"] == [100]
        assert rows.iloc[0]["sides"] == ["C", "P"]
        assert rows.iloc[0]["theoretical_edge"] == pytest.approx(9.0)
        assert rows.iloc[0]["width"] == 1.0

    def test_box_spread_detected(self):
        # K1=90: syn=15-0.5=14.5
        # K2=100: syn=2-12=-10
        # edge=|14.5-(-10)-10|=14.5
        df = _make_chain(
            strikes=[90, 100],
            call_mids=[15.0, 2.0],
            put_mids=[0.5, 12.0],
        )
        result = explore_cross_strike_spreads(df, min_edge_ratio=0.5)
        rows = result[result["trade_type"] == "box_spread"]
        assert len(rows) == 1
        assert rows.iloc[0]["strikes"] == [90, 100]
        assert rows.iloc[0]["sides"] == ["C", "P", "C", "P"]
        assert rows.iloc[0]["theoretical_edge"] == pytest.approx(14.5)
        assert rows.iloc[0]["width"] == 10.0

    def test_no_paired_skips_synthetics_boxes_risk_reversals(self):
        # Only calls, no puts — use wide mispricing so call spread passes
        rows = []
        for K, c_mid in zip([90, 100], [20.0, 2.0]):
            rows.append(
                {
                    "timestamp": 1,
                    "underlying_mid": 100.0,
                    "strike": K,
                    "side": "C",
                    "tte": 0.25,
                    "bid": int(np.floor(c_mid)),
                    "ask": int(np.ceil(c_mid)) + 1,
                    "mid": c_mid,
                    "spread": 1,
                    "iv": 0.20,
                    "moneyness": 0.0,
                    "smile_residual": np.nan,
                    "theo_residual": np.nan,
                    "depth_bid": 10,
                    "depth_ask": 10,
                    "last_trade_price": int(c_mid),
                    "last_trade_qty": 1,
                    "last_trade_side": "C",
                }
            )
        df = pd.DataFrame(rows)
        result = explore_cross_strike_spreads(df, min_edge_ratio=0.5)
        # Call spread should still be found
        assert any(result["trade_type"] == "c_spread")
        # But no synthetics, risk reversals, or boxes
        assert not any(result["trade_type"] == "synthetic_forward")
        assert not any(result["trade_type"] == "risk_reversal")
        assert not any(result["trade_type"] == "box_spread")

    def test_single_strike_skips_spreads(self):
        # One strike with both C and P
        df = _make_chain(
            strikes=[100],
            call_mids=[10.0],
            put_mids=[1.0],
        )
        result = explore_cross_strike_spreads(df, min_edge_ratio=0.5)
        # No vertical spread possible with single strike
        assert not any(result["trade_type"].isin(["c_spread", "p_spread"]))
        # But synthetic and risk reversal should appear
        assert any(result["trade_type"] == "synthetic_forward")
        assert any(result["trade_type"] == "risk_reversal")
        # No box spread possible with single paired strike
        assert not any(result["trade_type"] == "box_spread")

    def test_filter_by_min_edge_ratio(self):
        # Call spread with tiny edge relative to width
        # K1=95 C=5.1, K2=100 C=0.1 → spread=5.0, width=5, edge=0
        df = _make_chain(
            strikes=[95, 100],
            call_mids=[5.1, 0.1],
            put_mids=[0.5, 3.5],
        )
        result = explore_cross_strike_spreads(df, min_edge_ratio=0.5)
        assert result.empty or not any(result["trade_type"] == "c_spread")

    def test_filter_by_spread_cost(self):
        # Edge is small relative to spread cost
        # K1=95 C=6, K2=100 C=2 → spread=4, width=5, edge=1
        # spread_cost=2, 1>4 is False
        df = _make_chain(
            strikes=[95, 100],
            call_mids=[6.0, 2.0],
            put_mids=[0.5, 3.5],
        )
        result = explore_cross_strike_spreads(df, min_edge_ratio=0.5)
        assert not any(result["trade_type"] == "c_spread")

    def test_filter_by_headroom(self):
        # Set depth to 0 so headroom is 0
        df = _make_chain(
            strikes=[95, 100],
            call_mids=[15.0, 2.0],
            put_mids=[0.5, 3.5],
            depth_bid=0,
            depth_ask=0,
        )
        result = explore_cross_strike_spreads(df, min_edge_ratio=0.5)
        assert result.empty

    def test_multiple_timestamps(self):
        df1 = _make_chain(
            timestamp=1,
            strikes=[100],
            call_mids=[10.0],
            put_mids=[1.0],
        )
        df2 = _make_chain(
            timestamp=2,
            strikes=[100],
            call_mids=[10.0],
            put_mids=[1.0],
        )
        df = pd.concat([df1, df2], ignore_index=True)
        result = explore_cross_strike_spreads(df, min_edge_ratio=0.5)
        syn_rows = result[result["trade_type"] == "synthetic_forward"]
        assert len(syn_rows) == 2

    def test_forward_override(self):
        # K=100, C=5, P=3, F=105 → syn=5-3+100=102, edge=|102-105|=3
        # Zero spread so 3>0 passes filter
        df = _make_chain(
            strikes=[100],
            call_mids=[5.0],
            put_mids=[3.0],
            spreads=[0.0],
        )
        fwd = pd.DataFrame({
            "timestamp": [1],
            "forward_price": [105.0],
            "carry_rate": [0.0],
            "n_strikes_used": [1],
        })
        result = explore_cross_strike_spreads(df, forward_df=fwd, min_edge_ratio=0.5)
        syn_rows = result[result["trade_type"] == "synthetic_forward"]
        assert len(syn_rows) == 1
        assert syn_rows.iloc[0]["theoretical_edge"] == pytest.approx(3.0)

    def test_risk_reversal_with_forward_override(self):
        # K=100, C=5, P=3, F=105 → edge=|5-3-(105-100)|=|2-5|=3
        # Zero spread so 3>0 passes filter
        df = _make_chain(
            strikes=[100],
            call_mids=[5.0],
            put_mids=[3.0],
            spreads=[0.0],
        )
        fwd = pd.DataFrame({
            "timestamp": [1],
            "forward_price": [105.0],
            "carry_rate": [0.0],
            "n_strikes_used": [1],
        })
        result = explore_cross_strike_spreads(df, forward_df=fwd, min_edge_ratio=0.5)
        rr_rows = result[result["trade_type"] == "risk_reversal"]
        assert len(rr_rows) == 1
        assert rr_rows.iloc[0]["theoretical_edge"] == pytest.approx(3.0)
