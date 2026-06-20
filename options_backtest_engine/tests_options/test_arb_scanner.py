"""Unit tests for src/options/arb_scanner.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.options.arb_scanner import scan_arbitrage
from src.options.schema import ArbViolation


def _make_chain(
    timestamp: int = 1,
    underlying_mid: float = 100.0,
    tte: float = 0.25,
    strikes: list[int] | None = None,
    call_mids: list[float] | None = None,
    put_mids: list[float] | None = None,
) -> pd.DataFrame:
    """Build a minimal normalized chain with synthetic data."""
    if strikes is None:
        strikes = [90, 95, 100, 105, 110]
    if call_mids is None:
        call_mids = [10.5, 6.5, 3.5, 1.5, 0.5]
    if put_mids is None:
        put_mids = [0.5, 1.5, 3.5, 6.5, 10.5]

    rows = []
    for K, c_mid, p_mid in zip(strikes, call_mids, put_mids):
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
                "spread": 1,
                "iv": 0.20,
                "moneyness": 0.0,
                "smile_residual": np.nan,
                "theo_residual": np.nan,
                "depth_bid": 10,
                "depth_ask": 10,
                "last_trade_price": int(p_mid),
                "last_trade_qty": 1,
                "last_trade_side": "P",
            }
        )
    return pd.DataFrame(rows)


class TestScanArbitrage:
    def test_empty_chain_returns_empty(self):
        assert scan_arbitrage(pd.DataFrame()) == []

    def test_no_violations_clean_chain(self):
        df = _make_chain()
        result = scan_arbitrage(df)
        assert result == []

    def test_call_intrinsic_floor_violation(self):
        # ITM call with mid well below intrinsic (S=100, K=90 → intrinsic=10)
        df = _make_chain(
            strikes=[90],
            call_mids=[5.0],   # intrinsic = 10, so 5 < 10 - 1.0 → violation
            put_mids=[0.5],
        )
        result = scan_arbitrage(df, tol=1.0)
        violations = [v for v in result if v.violation_type == "intrinsic_floor"]
        assert len(violations) == 1
        assert violations[0].strikes == [90]
        assert violations[0].sides == ["C"]
        assert violations[0].metrics["diff"] == 5.0

    def test_put_intrinsic_floor_violation(self):
        # ITM put with mid well below intrinsic (S=100, K=110 → intrinsic=10)
        df = _make_chain(
            strikes=[110],
            call_mids=[0.5],
            put_mids=[5.0],   # intrinsic = 10, so 5 < 10 - 1.0 → violation
        )
        result = scan_arbitrage(df, tol=1.0)
        violations = [v for v in result if v.violation_type == "intrinsic_floor"]
        assert len(violations) == 1
        assert violations[0].strikes == [110]
        assert violations[0].sides == ["P"]

    def test_put_call_parity_violation(self):
        # At K=100: C=5, P=5, S=100 → C-P=0, S-K=0 → no violation
        # Plant: C=8, P=2 → C-P=6, S-K=0 → |6| > 2.0 → violation
        df = _make_chain(
            strikes=[100],
            call_mids=[8.0],
            put_mids=[2.0],
        )
        result = scan_arbitrage(df, parity_threshold=2.0)
        assert len(result) == 1
        assert result[0].violation_type == "put_call_parity"
        assert result[0].strikes == [100]
        assert result[0].sides == ["C", "P"]
        assert result[0].metrics["diff"] == pytest.approx(6.0)

    def test_put_call_parity_with_forward_override(self):
        # C=5, P=3, K=100, F=105 → C-P-(F-K) = 2-5 = -3, abs=3 > 2
        df = _make_chain(
            strikes=[100],
            call_mids=[5.0],
            put_mids=[3.0],
        )
        fwd = pd.DataFrame({
            "timestamp": [1],
            "forward_price": [105.0],
            "carry_rate": [0.0],
            "n_strikes_used": [1],
        })
        result = scan_arbitrage(df, forward_df=fwd, parity_threshold=2.0)
        assert len(result) == 1
        assert result[0].violation_type == "put_call_parity"
        assert result[0].metrics["forward"] == 105.0

    def test_call_spread_cap_violation(self):
        # K1=95 C=15, K2=100 C=2 → spread = 13, width = 5 → 13 > 5+1 → violation
        df = _make_chain(
            strikes=[95, 100],
            call_mids=[15.0, 2.0],
            put_mids=[0.5, 3.5],
        )
        result = scan_arbitrage(df, tol=1.0)
        violations = [v for v in result if v.violation_type == "call_spread_cap"]
        assert len(violations) == 1
        assert violations[0].strikes == [95, 100]
        assert violations[0].metrics["excess"] == pytest.approx(8.0)

    def test_butterfly_negativity_violation(self):
        # K1=90 C=10, K2=100 C=2, K3=110 C=10 → 10 - 4 + 10 = 16 > 0 OK
        # Flip K2 to make butterfly negative: 10 - 2*20 + 10 = -20 < 0
        df = _make_chain(
            strikes=[90, 100, 110],
            call_mids=[10.0, 20.0, 10.0],
            put_mids=[0.5, 0.5, 0.5],
        )
        result = scan_arbitrage(df, tol=1.0)
        violations = [v for v in result if v.violation_type == "butterfly_negativity"]
        assert len(violations) == 1
        assert violations[0].strikes == [90, 100, 110]
        assert violations[0].metrics["value"] == pytest.approx(-20.0)

    def test_box_spread_violation(self):
        # Syn at K=90: 10 - 0.5 = 9.5
        # Syn at K=100: 2 - 8 = -6.0
        # (9.5 - (-6.0)) - (100-90) = 15.5 - 10 = 5.5 > 2.0 → violation
        df = _make_chain(
            strikes=[90, 100],
            call_mids=[10.0, 2.0],
            put_mids=[0.5, 8.0],
        )
        result = scan_arbitrage(df, box_threshold=2.0)
        violations = [v for v in result if v.violation_type == "box_spread"]
        assert len(violations) == 1
        assert violations[0].strikes == [90, 100]
        assert violations[0].metrics["diff"] == pytest.approx(5.5)

    def test_no_paired_skips_parity_and_box(self):
        # Only calls, no puts — build manually to avoid NaN in helper
        rows = []
        for K, c_mid in zip([90, 100], [10.0, 2.0]):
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
        result = scan_arbitrage(df)
        # Should have no parity or box violations, and no crash
        assert all(v.violation_type != "put_call_parity" for v in result)
        assert all(v.violation_type != "box_spread" for v in result)

    def test_multiple_timestamps(self):
        df1 = _make_chain(timestamp=1, call_mids=[5.0], put_mids=[0.5], strikes=[90])
        df2 = _make_chain(timestamp=2, call_mids=[5.0], put_mids=[0.5], strikes=[90])
        df = pd.concat([df1, df2], ignore_index=True)
        result = scan_arbitrage(df, tol=1.0)
        # Both timestamps should detect the intrinsic floor violation
        violations = [v for v in result if v.violation_type == "intrinsic_floor"]
        assert len(violations) == 2
        assert sorted([r.timestamp for r in violations]) == [1, 2]

    def test_missing_forward_uses_spot_proxy(self):
        df = _make_chain(
            strikes=[100],
            call_mids=[5.0],
            put_mids=[3.0],
        )
        # With S=100, K=100: C-P-(S-K) = 2-0 = 2, threshold=2 → no violation (2 > 2 is False)
        result = scan_arbitrage(df, parity_threshold=2.0)
        assert len(result) == 0
        # threshold=1.9 → violation
        result = scan_arbitrage(df, parity_threshold=1.9)
        assert len(result) == 1
        assert result[0].metrics["forward"] == 100.0

    def test_iv_none_skipped(self):
        # None of the arb checks depend on IV, but ensure we don't crash
        df = _make_chain(
            strikes=[90],
            call_mids=[5.0],
            put_mids=[0.5],
        )
        df["iv"] = None
        result = scan_arbitrage(df, tol=1.0)
        violations = [v for v in result if v.violation_type == "intrinsic_floor"]
        assert len(violations) == 1

    def test_deterministic_ordering(self):
        df = _make_chain(
            strikes=[90, 100, 110],
            call_mids=[5.0, 20.0, 5.0],
            put_mids=[0.5, 0.5, 0.5],
        )
        result1 = scan_arbitrage(df, tol=1.0)
        result2 = scan_arbitrage(df, tol=1.0)
        assert result1 == result2
