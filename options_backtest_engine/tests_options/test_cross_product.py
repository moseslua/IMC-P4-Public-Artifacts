"""Unit tests for src/options/cross_product.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.options.cross_product import monitor_cross_product


def _make_df(data: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(data)


class TestMonitorCrossProduct:
    def test_empty_input_returns_empty(self):
        result = monitor_cross_product(pd.DataFrame())
        assert result.empty
        assert list(result.columns) == [
            "timestamp",
            "product_pair",
            "realized_corr",
            "implied_corr_proxy",
            "dispersion_signal",
        ]

    def test_single_product_returns_empty(self):
        df = _make_df(
            [
                {"timestamp": 1, "product": "A", "underlying_mid": 100.0},
                {"timestamp": 2, "product": "A", "underlying_mid": 101.0},
            ]
        )
        result = monitor_cross_product(df, window=2)
        assert result.empty

    def test_two_products_positive_correlation(self):
        # A and B move together → positive correlation
        df = _make_df(
            [
                {"timestamp": 1, "product": "A", "underlying_mid": 100.0},
                {"timestamp": 2, "product": "A", "underlying_mid": 101.0},
                {"timestamp": 3, "product": "A", "underlying_mid": 102.0},
                {"timestamp": 4, "product": "A", "underlying_mid": 103.0},
                {"timestamp": 1, "product": "B", "underlying_mid": 200.0},
                {"timestamp": 2, "product": "B", "underlying_mid": 202.0},
                {"timestamp": 3, "product": "B", "underlying_mid": 204.0},
                {"timestamp": 4, "product": "B", "underlying_mid": 206.0},
            ]
        )
        result = monitor_cross_product(df, window=3)
        # At t=4 we have 3 return ticks (t=2,3,4) for each product
        row = result[result["timestamp"] == 4]
        assert len(row) == 1
        assert row.iloc[0]["product_pair"] == "A/B"
        assert row.iloc[0]["realized_corr"] == pytest.approx(1.0, abs=0.01)
        assert row.iloc[0]["dispersion_signal"] == "high"
        assert np.isnan(row.iloc[0]["implied_corr_proxy"])

    def test_two_products_negative_correlation(self):
        # A goes up, B goes down → negative correlation
        df = _make_df(
            [
                {"timestamp": 1, "product": "A", "underlying_mid": 100.0},
                {"timestamp": 2, "product": "A", "underlying_mid": 110.0},
                {"timestamp": 3, "product": "A", "underlying_mid": 120.0},
                {"timestamp": 4, "product": "A", "underlying_mid": 90.0},
                {"timestamp": 1, "product": "B", "underlying_mid": 200.0},
                {"timestamp": 2, "product": "B", "underlying_mid": 190.0},
                {"timestamp": 3, "product": "B", "underlying_mid": 180.0},
                {"timestamp": 4, "product": "B", "underlying_mid": 210.0},
            ]
        )
        result = monitor_cross_product(df, window=3)
        row = result[result["timestamp"] == 4]
        assert len(row) == 1
        assert row.iloc[0]["realized_corr"] < -0.8
        assert row.iloc[0]["dispersion_signal"] == "high"

    def test_missing_returns_derived_from_mid(self):
        df = _make_df(
            [
                {"timestamp": 1, "product": "A", "underlying_mid": 100.0},
                {"timestamp": 2, "product": "A", "underlying_mid": 101.0},
                {"timestamp": 3, "product": "A", "underlying_mid": 102.0},
                {"timestamp": 1, "product": "B", "underlying_mid": 200.0},
                {"timestamp": 2, "product": "B", "underlying_mid": 201.0},
                {"timestamp": 3, "product": "B", "underlying_mid": 202.0},
            ]
        )
        # No "returns" column provided — should be derived from underlying_mid
        result = monitor_cross_product(df, window=2)
        # t=3 is the first timestamp with 2 return observations per product
        row = result[result["timestamp"] == 3]
        assert len(row) == 1
        assert row.iloc[0]["product_pair"] == "A/B"
        assert row.iloc[0]["realized_corr"] == pytest.approx(1.0, abs=0.01)

    def test_provided_returns_used_directly(self):
        # Strong positive correlation with pre-computed returns
        df = _make_df(
            [
                {"timestamp": 1, "product": "A", "underlying_mid": 100.0, "returns": 0.01},
                {"timestamp": 2, "product": "A", "underlying_mid": 101.0, "returns": 0.02},
                {"timestamp": 3, "product": "A", "underlying_mid": 102.0, "returns": 0.015},
                {"timestamp": 1, "product": "B", "underlying_mid": 200.0, "returns": 0.005},
                {"timestamp": 2, "product": "B", "underlying_mid": 201.0, "returns": 0.010},
                {"timestamp": 3, "product": "B", "underlying_mid": 202.0, "returns": 0.007},
            ]
        )
        result = monitor_cross_product(df, window=2)
        row = result[result["timestamp"] == 3]
        assert len(row) == 1
        assert row.iloc[0]["realized_corr"] == pytest.approx(1.0, abs=0.01)

    def test_fewer_ticks_than_window_produces_nan(self):
        # Only 2 ticks, window=5 → no valid correlations
        df = _make_df(
            [
                {"timestamp": 1, "product": "A", "underlying_mid": 100.0},
                {"timestamp": 2, "product": "A", "underlying_mid": 101.0},
                {"timestamp": 1, "product": "B", "underlying_mid": 200.0},
                {"timestamp": 2, "product": "B", "underlying_mid": 201.0},
            ]
        )
        result = monitor_cross_product(df, window=5)
        assert result.empty

    def test_medium_correlation_regime(self):
        # Construct a dataset with moderate correlation
        np.random.seed(42)
        n = 21
        # Create two series with correlation ~0.5
        x = np.random.randn(n)
        y = 0.5 * x + np.sqrt(1 - 0.5 ** 2) * np.random.randn(n)

        rows = []
        mid_a, mid_b = 100.0, 200.0
        for i in range(n):
            mid_a *= 1 + x[i] * 0.01
            mid_b *= 1 + y[i] * 0.01
            rows.append({"timestamp": i, "product": "A", "underlying_mid": mid_a})
            rows.append({"timestamp": i, "product": "B", "underlying_mid": mid_b})

        df = pd.DataFrame(rows)
        result = monitor_cross_product(df, window=20)
        # Should have at least one row at timestamp 20 (21st tick, 20 returns)
        assert not result.empty
        last_row = result.iloc[-1]
        assert last_row["dispersion_signal"] == "medium"

    def test_low_correlation_regime(self):
        # Construct a dataset with near-zero correlation
        np.random.seed(7)
        n = 21
        x = np.random.randn(n)
        y = np.random.randn(n)

        rows = []
        mid_a, mid_b = 100.0, 200.0
        for i in range(n):
            mid_a *= 1 + x[i] * 0.01
            mid_b *= 1 + y[i] * 0.01
            rows.append({"timestamp": i, "product": "A", "underlying_mid": mid_a})
            rows.append({"timestamp": i, "product": "B", "underlying_mid": mid_b})

        df = pd.DataFrame(rows)
        result = monitor_cross_product(df, window=20)
        assert not result.empty
        last_row = result.iloc[-1]
        assert last_row["dispersion_signal"] == "low"
