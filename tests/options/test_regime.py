"""Tests for src/options/regime.py detect_regimes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.options.regime import detect_regimes
from src.options.schema import REGIME_SCHEMA


def _make_chain(rows: list[dict]) -> pd.DataFrame:
    """Build a minimal chain DataFrame with required columns."""
    df = pd.DataFrame(rows)
    for col, dtype in {
        "timestamp": "int64",
        "underlying_mid": "float64",
        "strike": "int64",
        "side": "str",
        "tte": "float64",
        "bid": "int64",
        "ask": "int64",
        "mid": "float64",
        "spread": "int64",
        "moneyness": "float64",
        "iv": "float64",
    }.items():
        if col not in df.columns:
            df[col] = pd.Series(dtype=dtype)
        else:
            df[col] = df[col].astype(dtype)
    return df


class TestDetectRegimesSchema:
    def test_empty_input_returns_empty_with_schema(self):
        out = detect_regimes(pd.DataFrame())
        assert out.empty
        assert list(out.columns) == list(REGIME_SCHEMA.keys())
        for col, dtype in REGIME_SCHEMA.items():
            if dtype == "str":
                assert out[col].dtype.name == "object"
            else:
                assert out[col].dtype == dtype

    def test_correct_schema_on_non_empty(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "bid": 4, "ask": 6, "mid": 5.0,
             "spread": 2, "moneyness": 0.0, "iv": 0.20},
        ])
        out = detect_regimes(chain)
        assert list(out.columns) == list(REGIME_SCHEMA.keys())
        for col, dtype in REGIME_SCHEMA.items():
            if dtype == "str":
                assert out[col].dtype.name == "object"
            else:
                assert out[col].dtype == dtype


class TestSmileRegime:
    def test_stable_when_high_r2_low_residual(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 95,
             "side": "C", "tte": 0.25, "bid": 8, "ask": 10, "mid": 9.0,
             "spread": 2, "moneyness": -0.102, "iv": 0.18},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "bid": 4, "ask": 6, "mid": 5.0,
             "spread": 2, "moneyness": 0.0, "iv": 0.15},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 105,
             "side": "C", "tte": 0.25, "bid": 1, "ask": 3, "mid": 2.0,
             "spread": 2, "moneyness": 0.099, "iv": 0.17},
        ])
        fit_quality = pd.DataFrame({
            "timestamp": [1],
            "r2": [0.99],
            "max_residual": [0.01],
        })
        out = detect_regimes(chain, fit_quality)
        assert out.iloc[0]["smile_regime"] == "stable"

    def test_broken_when_low_r2(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 95,
             "side": "C", "tte": 0.25, "bid": 8, "ask": 10, "mid": 9.0,
             "spread": 2, "moneyness": -0.102, "iv": 0.50},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "bid": 4, "ask": 6, "mid": 5.0,
             "spread": 2, "moneyness": 0.0, "iv": 0.15},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 105,
             "side": "C", "tte": 0.25, "bid": 1, "ask": 3, "mid": 2.0,
             "spread": 2, "moneyness": 0.099, "iv": 0.50},
        ])
        fit_quality = pd.DataFrame({
            "timestamp": [1],
            "r2": [0.50],
            "max_residual": [0.10],
        })
        out = detect_regimes(chain, fit_quality)
        assert out.iloc[0]["smile_regime"] == "broken"

    def test_transitioning_when_moderate_r2_high_residual(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 95,
             "side": "C", "tte": 0.25, "bid": 8, "ask": 10, "mid": 9.0,
             "spread": 2, "moneyness": -0.102, "iv": 0.18},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "bid": 4, "ask": 6, "mid": 5.0,
             "spread": 2, "moneyness": 0.0, "iv": 0.15},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 105,
             "side": "C", "tte": 0.25, "bid": 1, "ask": 3, "mid": 2.0,
             "spread": 2, "moneyness": 0.099, "iv": 0.30},
        ])
        fit_quality = pd.DataFrame({
            "timestamp": [1],
            "r2": [0.80],
            "max_residual": [0.10],
        })
        out = detect_regimes(chain, fit_quality)
        assert out.iloc[0]["smile_regime"] == "transitioning"


class TestMarketRegime:
    def test_wide_when_spread_ratio_above_50bps(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "bid": 0, "ask": 10, "mid": 5.0,
             "spread": 10, "moneyness": 0.0, "iv": 0.20},
        ])
        out = detect_regimes(chain)
        assert out.iloc[0]["market_regime"] == "wide"

    def test_tight_when_spread_ratio_below_10bps(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "bid": 9999, "ask": 10000, "mid": 9999.5,
             "spread": 1, "moneyness": 0.0, "iv": 0.20},
        ])
        out = detect_regimes(chain)
        assert out.iloc[0]["market_regime"] == "tight"

    def test_normal_when_spread_ratio_between(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "bid": 499, "ask": 501, "mid": 500.0,
             "spread": 2, "moneyness": 0.0, "iv": 0.20},
        ])
        out = detect_regimes(chain)
        assert out.iloc[0]["market_regime"] == "normal"


class TestUnderlyingRegime:
    def test_single_timestamp_defaults_to_choppy(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "bid": 4, "ask": 6, "mid": 5.0,
             "spread": 2, "moneyness": 0.0, "iv": 0.20},
        ])
        out = detect_regimes(chain)
        assert out.iloc[0]["underlying_regime"] == "choppy"

    def test_trending_with_accelerating_prices(self):
        # Accelerating prices give positive return autocorrelation.
        rows = []
        prices = [100, 101, 103, 106, 110, 115]
        for t, p in enumerate(prices, start=1):
            rows.append({
                "timestamp": t, "underlying_mid": float(p), "strike": 100,
                "side": "C", "tte": 0.25, "bid": 4, "ask": 6, "mid": 5.0,
                "spread": 2, "moneyness": 0.0, "iv": 0.20,
            })
        chain = _make_chain(rows)
        fit_quality = pd.DataFrame({
            "timestamp": list(range(1, len(prices) + 1)),
            "r2": [0.99] * len(prices),
            "max_residual": [0.01] * len(prices),
        })
        out = detect_regimes(chain, fit_quality)
        # Latest tick should see enough history and classify trending.
        assert out.iloc[-1]["underlying_regime"] == "trending"

    def test_mean_reverting_with_oscillating_prices(self):
        rows = []
        prices = [100, 105, 100, 105, 100, 105]
        for t, p in enumerate(prices, start=1):
            rows.append({
                "timestamp": t, "underlying_mid": float(p), "strike": 100,
                "side": "C", "tte": 0.25, "bid": 4, "ask": 6, "mid": 5.0,
                "spread": 2, "moneyness": 0.0, "iv": 0.20,
            })
        chain = _make_chain(rows)
        fit_quality = pd.DataFrame({
            "timestamp": list(range(1, len(prices) + 1)),
            "r2": [0.99] * len(prices),
            "max_residual": [0.01] * len(prices),
        })
        out = detect_regimes(chain, fit_quality)
        assert out.iloc[-1]["underlying_regime"] == "mean_reverting"

    def test_choppy_with_mixed_returns(self):
        # Prices chosen so returns have near-zero lag-1 autocorrelation.
        rows = []
        prices = [100.0, 101.0, 101.0, 101.0, 100.0]
        for t, p in enumerate(prices, start=1):
            rows.append({
                "timestamp": t, "underlying_mid": float(p), "strike": 100,
                "side": "C", "tte": 0.25, "bid": 4, "ask": 6, "mid": 5.0,
                "spread": 2, "moneyness": 0.0, "iv": 0.20,
            })
        chain = _make_chain(rows)
        fit_quality = pd.DataFrame({
            "timestamp": list(range(1, len(prices) + 1)),
            "r2": [0.99] * len(prices),
            "max_residual": [0.01] * len(prices),
        })
        out = detect_regimes(chain, fit_quality)
        assert out.iloc[-1]["underlying_regime"] == "choppy"

    def test_missing_underlying_mid_defaults_to_choppy(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": np.nan, "strike": 100,
             "side": "C", "tte": 0.25, "bid": 4, "ask": 6, "mid": 5.0,
             "spread": 2, "moneyness": 0.0, "iv": 0.20},
            {"timestamp": 2, "underlying_mid": np.nan, "strike": 100,
             "side": "C", "tte": 0.25, "bid": 4, "ask": 6, "mid": 5.0,
             "spread": 2, "moneyness": 0.0, "iv": 0.20},
        ])
        fit_quality = pd.DataFrame({
            "timestamp": [1, 2],
            "r2": [0.99, 0.99],
            "max_residual": [0.01, 0.01],
        })
        out = detect_regimes(chain, fit_quality)
        assert out.iloc[0]["underlying_regime"] == "choppy"
        assert out.iloc[1]["underlying_regime"] == "choppy"


class TestStrategyGate:
    def test_smile_scalp_when_stable_and_not_wide(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "bid": 499, "ask": 501, "mid": 500.0,
             "spread": 2, "moneyness": 0.0, "iv": 0.20},
        ])
        fit_quality = pd.DataFrame({
            "timestamp": [1], "r2": [0.99], "max_residual": [0.01],
        })
        out = detect_regimes(chain, fit_quality)
        assert out.iloc[0]["strategy_gate"] == "smile_scalp"

    def test_cross_strike_arb_when_broken_and_wide(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "bid": 0, "ask": 10, "mid": 5.0,
             "spread": 10, "moneyness": 0.0, "iv": 0.20},
        ])
        fit_quality = pd.DataFrame({
            "timestamp": [1], "r2": [0.50], "max_residual": [0.10],
        })
        out = detect_regimes(chain, fit_quality)
        assert out.iloc[0]["strategy_gate"] == "cross_strike_arb"

    def test_no_trade_otherwise(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "bid": 0, "ask": 10, "mid": 5.0,
             "spread": 10, "moneyness": 0.0, "iv": 0.20},
        ])
        fit_quality = pd.DataFrame({
            "timestamp": [1], "r2": [0.99], "max_residual": [0.01],
        })
        out = detect_regimes(chain, fit_quality)
        # stable smile but wide market -> no_trade
        assert out.iloc[0]["strategy_gate"] == "no_trade"


class TestIntegration:
    def test_multi_timestamp_output_shape(self):
        rows = []
        for t in range(1, 6):
            rows.append({
                "timestamp": t, "underlying_mid": 100.0 + t, "strike": 100,
                "side": "C", "tte": 0.25, "bid": 4, "ask": 6, "mid": 5.0,
                "spread": 2, "moneyness": 0.0, "iv": 0.20,
            })
        chain = _make_chain(rows)
        out = detect_regimes(chain)
        assert len(out) == 5
        assert list(out.columns) == list(REGIME_SCHEMA.keys())

    def test_fit_quality_df_none_computes_internally(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 95,
             "side": "C", "tte": 0.25, "bid": 8, "ask": 10, "mid": 9.0,
             "spread": 2, "moneyness": -0.102, "iv": 0.18},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "bid": 4, "ask": 6, "mid": 5.0,
             "spread": 2, "moneyness": 0.0, "iv": 0.15},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 105,
             "side": "C", "tte": 0.25, "bid": 1, "ask": 3, "mid": 2.0,
             "spread": 2, "moneyness": 0.099, "iv": 0.17},
        ])
        out = detect_regimes(chain, fit_quality_df=None)
        assert not out.empty
        assert out.iloc[0]["smile_regime"] in ("stable", "transitioning", "broken")
