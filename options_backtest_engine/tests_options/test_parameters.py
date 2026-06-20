"""Tests for src/options/parameters.py derive_parameters."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.options.parameters import _DEFAULTS, derive_parameters
from src.options.schema import OPTION_CHAIN_SCHEMA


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
    def test_empty_input_returns_defaults(self):
        out = derive_parameters(pd.DataFrame())
        assert out == {
            **_DEFAULTS,
            "max_position_per_strike": 80 // 5,
        }

    def test_missing_smile_residual_column_returns_defaults(self):
        df = pd.DataFrame({
            "timestamp": [1, 2],
            "strike": [100, 100],
            "side": ["C", "C"],
            "mid": [5.0, 5.0],
        })
        out = derive_parameters(df)
        assert out == {
            **_DEFAULTS,
            "max_position_per_strike": 80 // 5,
        }

    def test_all_na_residuals_returns_defaults(self):
        rows = [
            {"timestamp": 1, "strike": 100, "side": "C", "smile_residual": np.nan},
            {"timestamp": 2, "strike": 100, "side": "C", "smile_residual": np.nan},
        ]
        chain = _make_chain(rows)
        out = derive_parameters(chain)
        assert out == {
            **_DEFAULTS,
            "max_position_per_strike": 80 // 5,
        }

    def test_custom_position_limit(self):
        out = derive_parameters(pd.DataFrame(), position_limit=100)
        assert out["max_position_per_strike"] == 100 // 5


class TestNormalData:
    def test_derives_thresholds_from_residuals(self):
        residuals = [0.05, -0.03, 0.04, -0.02, 0.06, -0.01]
        rows = [
            {"timestamp": t + 1, "strike": 100, "side": "C", "smile_residual": r}
            for t, r in enumerate(residuals)
        ]
        chain = _make_chain(rows)
        out = derive_parameters(chain)

        mean_abs = np.mean([abs(r) for r in residuals])
        std_abs = np.std([abs(r) for r in residuals], ddof=1)

        assert out["open_threshold"] == pytest.approx(mean_abs + 0.5 * std_abs)
        assert out["close_threshold"] == pytest.approx(mean_abs * 0.3)

    def test_open_exceeds_close(self):
        residuals = [0.05, -0.03, 0.04, -0.02, 0.06, -0.01]
        rows = [
            {"timestamp": t + 1, "strike": 100, "side": "C", "smile_residual": r}
            for t, r in enumerate(residuals)
        ]
        chain = _make_chain(rows)
        out = derive_parameters(chain)
        assert out["open_threshold"] > out["close_threshold"]

    def test_warmup_ticks_uses_half_life(self):
        # Longer OU-like series with clear mean-reversion → finite half-life.
        np.random.seed(42)
        theta = 0.02
        n = 500
        x = np.zeros(n)
        for t in range(1, n):
            x[t] = (1 - theta) * x[t - 1] + np.random.normal(0, 0.01)
        rows = [
            {"timestamp": t + 1, "strike": 100, "side": "C", "smile_residual": float(v)}
            for t, v in enumerate(x)
        ]
        chain = _make_chain(rows)
        out = derive_parameters(chain)

        # Should always be at least the floor.
        assert out["warmup_ticks"] >= 50
        # Internally computes stats (no crash) and derives a value.
        assert isinstance(out["warmup_ticks"], int)

    def test_warmup_ticks_defaults_to_50_when_no_half_life(self):
        rows = [
            {"timestamp": t + 1, "strike": 100, "side": "C", "smile_residual": 0.01}
            for t in range(3)
        ]
        chain = _make_chain(rows)
        out = derive_parameters(chain)
        assert out["warmup_ticks"] == 50

    def test_min_fit_quality_computed_from_r2(self):
        # Use a parabolic IV pattern so the smile fit yields high R².
        rows = []
        for t in range(1, 4):
            for strike, iv in [(95, 0.18), (100, 0.15), (105, 0.17)]:
                rows.append({
                    "timestamp": t,
                    "strike": strike,
                    "side": "C",
                    "moneyness": (strike - 100) / 100,
                    "iv": iv,
                    "smile_residual": 0.01,
                })
        chain = _make_chain(rows)
        out = derive_parameters(chain)

        assert out["min_fit_quality"] >= 0.70
        assert out["min_fit_quality"] <= 1.0

    def test_delta_hedge_threshold_floor_when_no_delta_column(self):
        rows = [
            {"timestamp": 1, "strike": 100, "side": "C", "smile_residual": 0.05},
        ]
        chain = _make_chain(rows)
        out = derive_parameters(chain)
        assert out["delta_hedge_threshold"] == 3.0

    def test_delta_hedge_threshold_uses_chain_delta(self):
        rows = [
            {"timestamp": 1, "strike": 100, "side": "C", "smile_residual": 0.05},
        ]
        chain = _make_chain(rows)
        chain["delta"] = 25.0
        out = derive_parameters(chain)
        assert out["delta_hedge_threshold"] == pytest.approx(max(3.0, abs(25.0) * 0.2))


class TestMissingOptionalArgs:
    def test_stats_df_none_computes_internally(self):
        residuals = [0.1, -0.1, 0.1, -0.1, 0.1, -0.1, 0.1, -0.1]
        rows = [
            {"timestamp": t + 1, "strike": 100, "side": "C", "smile_residual": r}
            for t, r in enumerate(residuals)
        ]
        chain = _make_chain(rows)
        out = derive_parameters(chain, stats_df=None, fit_quality_df=None)

        assert "open_threshold" in out
        assert "close_threshold" in out
        assert "warmup_ticks" in out
        assert "min_fit_quality" in out
        assert out["warmup_ticks"] >= 50

    def test_fit_quality_df_none_computes_internally(self):
        rows = []
        for t in range(1, 4):
            for strike, iv in [(95, 0.18), (100, 0.15), (105, 0.17)]:
                rows.append({
                    "timestamp": t,
                    "strike": strike,
                    "side": "C",
                    "moneyness": (strike - 100) / 100,
                    "iv": iv,
                    "smile_residual": 0.01,
                })
        chain = _make_chain(rows)
        out = derive_parameters(chain, stats_df=None, fit_quality_df=None)

        assert out["min_fit_quality"] >= 0.70
        assert out["min_fit_quality"] <= 1.0


class TestWithPrecomputedDataframes:
    def test_uses_provided_stats_df(self):
        rows = [
            {"timestamp": 1, "strike": 100, "side": "C", "smile_residual": 0.05},
        ]
        chain = _make_chain(rows)
        stats = pd.DataFrame({
            "strike": [100],
            "side": ["C"],
            "half_life": [30.0],
        })
        out = derive_parameters(chain, stats_df=stats)
        assert out["warmup_ticks"] == max(50, int(round(2 * 30.0)))

    def test_uses_provided_fit_quality_df(self):
        rows = [
            {"timestamp": 1, "strike": 100, "side": "C", "smile_residual": 0.05},
        ]
        chain = _make_chain(rows)
        fit = pd.DataFrame({
            "timestamp": [1],
            "r2": [0.90],
        })
        out = derive_parameters(chain, fit_quality_df=fit)
        assert out["min_fit_quality"] == pytest.approx(max(0.70, 0.90 - 0.1))

    def test_empty_stats_df_falls_back_to_defaults(self):
        rows = [
            {"timestamp": 1, "strike": 100, "side": "C", "smile_residual": 0.05},
        ]
        chain = _make_chain(rows)
        out = derive_parameters(chain, stats_df=pd.DataFrame(), fit_quality_df=pd.DataFrame())
        assert out["warmup_ticks"] == _DEFAULTS["warmup_ticks"]
        assert out["min_fit_quality"] == _DEFAULTS["min_fit_quality"]
