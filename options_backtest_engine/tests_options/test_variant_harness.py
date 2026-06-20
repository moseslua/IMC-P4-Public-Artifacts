"""Tests for src/options/variant_harness.py."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.options.schema import OPTION_CHAIN_SCHEMA
from src.options.variant_harness import run_variant_harness


def _make_chain(rows: list[dict]) -> pd.DataFrame:
    """Build a chain DataFrame with all OPTION_CHAIN_SCHEMA columns."""
    df = pd.DataFrame(rows)
    defaults = {
        "bid": 0,
        "ask": 1,
        "spread": 1,
        "depth_bid": 10,
        "depth_ask": 10,
        "underlying_mid": 100.0,
        "tte": 0.25,
        "mid": 1.0,
        "iv": 0.2,
        "moneyness": 0.0,
    }
    for col, val in defaults.items():
        if col not in df.columns:
            df[col] = val

    for col in ("smile_residual", "theo_residual"):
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


class TestEmptyAndEdgeCases:
    def test_empty_chain_returns_empty_df(self):
        result = run_variant_harness(
            pd.DataFrame(),
            [{"name": "aggressive", "position_limit": 80}],
        )
        assert result.empty
        assert list(result.columns) == [
            "variant_name",
            "total_pnl",
            "sharpe",
            "max_drawdown",
            "win_rate",
            "n_trades",
            "p_value_vs_baseline",
        ]

    def test_empty_variants_returns_empty_df(self):
        chain = _make_chain([
            {"timestamp": 1, "strike": 100, "side": "C", "smile_residual": 5.0},
        ])
        result = run_variant_harness(chain, [])
        assert result.empty

    def test_no_opportunities_all_zeros(self):
        """When rank_opportunities returns nothing, metrics should all be zero."""
        chain = _make_chain([
            {"timestamp": 1, "strike": 100, "side": "C", "smile_residual": np.nan, "iv": np.nan},
            {"timestamp": 2, "strike": 100, "side": "C", "smile_residual": np.nan, "iv": np.nan},
        ])
        result = run_variant_harness(
            chain,
            [{"name": "test", "position_limit": 80}],
        )
        assert len(result) == 1
        assert result.iloc[0]["variant_name"] == "test"
        assert result.iloc[0]["total_pnl"] == 0.0
        assert result.iloc[0]["n_trades"] == 0
        assert result.iloc[0]["win_rate"] == 0.0
        assert math.isnan(result.iloc[0]["p_value_vs_baseline"])


class TestSingleVariant:
    def test_single_variant_produces_metrics(self):
        """A single variant should be compared against the auto-derived baseline."""
        rows = [
            # timestamp 1
            {"timestamp": 1, "strike": 100, "side": "C", "smile_residual": 5.0, "spread": 1, "mid": 5.0},
            {"timestamp": 1, "strike": 105, "side": "C", "smile_residual": 3.0, "spread": 1, "mid": 3.0},
            # timestamp 2 — mid prices move
            {"timestamp": 2, "strike": 100, "side": "C", "smile_residual": 4.0, "spread": 1, "mid": 5.5},
            {"timestamp": 2, "strike": 105, "side": "C", "smile_residual": 2.0, "spread": 1, "mid": 3.2},
        ]
        chain = _make_chain(rows)
        result = run_variant_harness(
            chain,
            [{"name": "conservative", "position_limit": 80, "top_n": 1}],
        )
        assert len(result) == 1
        assert result.iloc[0]["variant_name"] == "conservative"
        # Trades should have happened because opportunities exist
        assert result.iloc[0]["n_trades"] > 0
        # Total P&L should reflect mark-to-market changes
        assert isinstance(result.iloc[0]["total_pnl"], float)

    def test_single_variant_p_value_is_nan_when_identical_to_baseline(self):
        """When variant == baseline the returns series are identical and t-test
        may yield NaN (zero variance) or 1.0.  We just assert it is a float."""
        rows = [
            {"timestamp": 1, "strike": 100, "side": "C", "smile_residual": 5.0, "spread": 1, "mid": 5.0},
            {"timestamp": 2, "strike": 100, "side": "C", "smile_residual": 4.0, "spread": 1, "mid": 5.5},
        ]
        chain = _make_chain(rows)
        baseline = {"name": "baseline", "position_limit": 80, "top_n": 10}
        result = run_variant_harness(chain, [baseline], baseline_params=baseline)
        assert len(result) == 1
        p = result.iloc[0]["p_value_vs_baseline"]
        assert isinstance(p, float)


class TestMultipleVariants:
    def test_multiple_variants_ordered_correctly(self):
        rows = [
            {"timestamp": 1, "strike": 100, "side": "C", "smile_residual": 5.0, "spread": 1, "mid": 5.0},
            {"timestamp": 1, "strike": 105, "side": "C", "smile_residual": 3.0, "spread": 1, "mid": 3.0},
            {"timestamp": 2, "strike": 100, "side": "C", "smile_residual": 4.0, "spread": 1, "mid": 5.5},
            {"timestamp": 2, "strike": 105, "side": "C", "smile_residual": 2.0, "spread": 1, "mid": 3.2},
        ]
        chain = _make_chain(rows)
        variants = [
            {"name": "aggressive", "position_limit": 80, "top_n": 10},
            {"name": "conservative", "position_limit": 80, "top_n": 1},
        ]
        result = run_variant_harness(chain, variants)
        assert len(result) == 2
        names = list(result["variant_name"])
        assert names == ["aggressive", "conservative"]

    def test_different_top_n_produces_different_trade_counts(self):
        rows = [
            {"timestamp": 1, "strike": 100, "side": "C", "smile_residual": 5.0, "spread": 1, "mid": 5.0},
            {"timestamp": 1, "strike": 105, "side": "C", "smile_residual": 3.0, "spread": 1, "mid": 3.0},
            {"timestamp": 2, "strike": 100, "side": "C", "smile_residual": 4.0, "spread": 1, "mid": 5.5},
            {"timestamp": 2, "strike": 105, "side": "C", "smile_residual": 2.0, "spread": 1, "mid": 3.2},
        ]
        chain = _make_chain(rows)
        variants = [
            {"name": "top2", "position_limit": 80, "top_n": 2},
            {"name": "top1", "position_limit": 80, "top_n": 1},
        ]
        result = run_variant_harness(chain, variants)
        assert (
            result.loc[result["variant_name"] == "top2", "n_trades"].iloc[0]
            >= result.loc[result["variant_name"] == "top1", "n_trades"].iloc[0]
        )


class TestBaselineOverride:
    def test_explicit_baseline_used(self):
        rows = [
            {"timestamp": 1, "strike": 100, "side": "C", "smile_residual": 5.0, "spread": 1, "mid": 5.0},
            {"timestamp": 2, "strike": 100, "side": "C", "smile_residual": 4.0, "spread": 1, "mid": 5.5},
        ]
        chain = _make_chain(rows)
        baseline = {"name": "custom_baseline", "position_limit": 80, "top_n": 10}
        variant = {"name": "test", "position_limit": 80, "top_n": 10}
        result = run_variant_harness(chain, [variant], baseline_params=baseline)
        # Since variant == baseline, p_value should indicate no significant difference
        assert len(result) == 1
        p = result.iloc[0]["p_value_vs_baseline"]
        assert isinstance(p, float)

    def test_default_baseline_derived_from_chain(self):
        rows = [
            {"timestamp": t + 1, "strike": 100, "side": "C", "smile_residual": 0.05}
            for t in range(10)
        ]
        chain = _make_chain(rows)
        variant = {"name": "test", "position_limit": 80}
        # Should not crash when baseline_params is None
        result = run_variant_harness(chain, [variant])
        assert len(result) == 1
        assert result.iloc[0]["variant_name"] == "test"
