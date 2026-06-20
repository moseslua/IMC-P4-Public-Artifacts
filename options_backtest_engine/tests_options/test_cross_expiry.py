"""Unit tests for src/options/cross_expiry.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.options.cross_expiry import scan_cross_expiry_arb
from src.options.schema import OPTION_CHAIN_SCHEMA, ArbViolation


def _make_chain(rows: list[dict]) -> pd.DataFrame:
    """Build a chain DataFrame with all OPTION_CHAIN_SCHEMA columns."""
    df = pd.DataFrame(rows)
    defaults = {
        "bid": 0,
        "ask": 1,
        "spread": 1,
        "depth_bid": 10,
        "depth_ask": 10,
    }
    for col, val in defaults.items():
        if col not in df.columns:
            df[col] = val

    for col in ("smile_residual", "theo_residual", "iv"):
        if col not in df.columns:
            df[col] = np.nan

    for col in ("last_trade_price", "last_trade_qty"):
        if col not in df.columns:
            df[col] = pd.NA

    if "last_trade_side" not in df.columns:
        df["last_trade_side"] = pd.NA

    df = df[list(OPTION_CHAIN_SCHEMA.keys())]
    for col, dtype in OPTION_CHAIN_SCHEMA.items():
        if dtype == "Int64":
            df[col] = df[col].astype("Int64")
        elif dtype == "str":
            df[col] = df[col].astype("object")
        else:
            df[col] = df[col].astype(dtype)
    return df


class TestEmpty:
    def test_empty_input_returns_empty(self):
        assert scan_cross_expiry_arb(pd.DataFrame()) == []


class TestSingleExpiry:
    def test_single_expiry_returns_empty(self):
        """Single expiry has no term structure to compare."""
        rows = [
            {
                "timestamp": 1,
                "underlying_mid": 100.0,
                "strike": 100,
                "side": "C",
                "tte": 0.25,
                "mid": 4.0,
                "iv": 0.20,
                "moneyness": 0.0,
            },
        ]
        chain = _make_chain(rows)
        assert scan_cross_expiry_arb(chain) == []


class TestMispricing:
    def test_two_expiries_with_mispricing(self):
        """Three tenors with a middle outlier produce calendar-spread violations."""
        ts = 1
        S = 100.0
        T1, T2, T3 = 0.25, 0.50, 0.75
        # Perfect linear would be 0.20 -> 0.24 -> 0.28; plant an outlier at T2.
        rows = [
            # T1 — ATM
            {
                "timestamp": ts,
                "underlying_mid": S,
                "strike": 100,
                "side": "C",
                "tte": T1,
                "mid": 4.0,
                "iv": 0.20,
                "moneyness": 0.0,
            },
            # T2 — ATM (outlier)
            {
                "timestamp": ts,
                "underlying_mid": S,
                "strike": 100,
                "side": "C",
                "tte": T2,
                "mid": 5.0,
                "iv": 0.50,
                "moneyness": 0.0,
            },
            # T3 — ATM
            {
                "timestamp": ts,
                "underlying_mid": S,
                "strike": 100,
                "side": "C",
                "tte": T3,
                "mid": 6.0,
                "iv": 0.22,
                "moneyness": 0.0,
            },
        ]
        chain = _make_chain(rows)
        # Low threshold + zero fees so the outlier is caught.
        result = scan_cross_expiry_arb(chain, threshold=0.1, fee_per_leg=0.0)

        assert len(result) == 2
        assert all(v.violation_type == "calendar_spread" for v in result)
        assert all(v.timestamp == ts for v in result)

        # Verify metrics contain expected keys.
        for v in result:
            assert "residual_diff" in v.metrics
            assert "net_edge" in v.metrics
            assert "carry_cost" in v.metrics
            assert v.metrics["carry_cost"] == 0.0  # r = 0

    def test_no_mispricing_flat_term_structure(self):
        """Perfectly linear IV progression yields no violations."""
        ts = 1
        S = 100.0
        T1, T2, T3 = 0.25, 0.50, 0.75
        # IV = 0.20 + 0.08 * tte  → perfectly linear
        iv1 = 0.20 + 0.08 * T1
        iv2 = 0.20 + 0.08 * T2
        iv3 = 0.20 + 0.08 * T3
        rows = [
            {
                "timestamp": ts,
                "underlying_mid": S,
                "strike": 100,
                "side": "C",
                "tte": T1,
                "mid": 4.0,
                "iv": iv1,
                "moneyness": 0.0,
            },
            {
                "timestamp": ts,
                "underlying_mid": S,
                "strike": 100,
                "side": "C",
                "tte": T2,
                "mid": 5.0,
                "iv": iv2,
                "moneyness": 0.0,
            },
            {
                "timestamp": ts,
                "underlying_mid": S,
                "strike": 100,
                "side": "C",
                "tte": T3,
                "mid": 6.0,
                "iv": iv3,
                "moneyness": 0.0,
            },
        ]
        chain = _make_chain(rows)
        result = scan_cross_expiry_arb(chain)
        assert result == []
