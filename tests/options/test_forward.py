"""Tests for src/options/forward.py extract_forward."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.options.forward import extract_forward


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


class TestExtractForwardEmpty:
    def test_empty_input_returns_empty_with_schema(self):
        out = extract_forward(pd.DataFrame())
        assert out.empty
        assert list(out.columns) == [
            "timestamp",
            "forward_price",
            "carry_rate",
            "n_strikes_used",
        ]


class TestExtractForwardSinglePaired:
    def test_single_paired_strike(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "bid": 4, "ask": 6, "mid": 5.0,
             "spread": 2, "moneyness": 0.0, "iv": 0.20},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "P", "tte": 0.25, "bid": 2, "ask": 4, "mid": 3.0,
             "spread": 2, "moneyness": 0.0, "iv": 0.20},
        ])
        out = extract_forward(chain)
        assert len(out) == 1
        # F = K + C - P = 100 + 5 - 3 = 102
        assert out.iloc[0]["forward_price"] == pytest.approx(102.0)
        assert out.iloc[0]["n_strikes_used"] == 1


class TestExtractForwardMultiplePaired:
    def test_multiple_paired_strikes_takes_median(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 95,
             "side": "C", "tte": 0.25, "bid": 8, "ask": 10, "mid": 9.0,
             "spread": 2, "moneyness": -0.1, "iv": 0.20},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 95,
             "side": "P", "tte": 0.25, "bid": 1, "ask": 3, "mid": 2.0,
             "spread": 2, "moneyness": -0.1, "iv": 0.20},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.25, "bid": 4, "ask": 6, "mid": 5.0,
             "spread": 2, "moneyness": 0.0, "iv": 0.20},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "P", "tte": 0.25, "bid": 2, "ask": 4, "mid": 3.0,
             "spread": 2, "moneyness": 0.0, "iv": 0.20},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 105,
             "side": "C", "tte": 0.25, "bid": 1, "ask": 3, "mid": 2.0,
             "spread": 2, "moneyness": 0.1, "iv": 0.20},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 105,
             "side": "P", "tte": 0.25, "bid": 5, "ask": 7, "mid": 6.0,
             "spread": 2, "moneyness": 0.1, "iv": 0.20},
        ])
        out = extract_forward(chain)
        assert len(out) == 1
        # F95 = 95 + 9 - 2 = 102
        # F100 = 100 + 5 - 3 = 102
        # F105 = 105 + 2 - 6 = 101
        # median = 102
        assert out.iloc[0]["forward_price"] == pytest.approx(102.0)
        assert out.iloc[0]["n_strikes_used"] == 3


class TestExtractForwardTteZero:
    def test_tte_zero_uses_underlying_mid(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "C", "tte": 0.0, "bid": 4, "ask": 6, "mid": 5.0,
             "spread": 2, "moneyness": 0.0, "iv": 0.20},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 100,
             "side": "P", "tte": 0.0, "bid": 2, "ask": 4, "mid": 3.0,
             "spread": 2, "moneyness": 0.0, "iv": 0.20},
        ])
        out = extract_forward(chain)
        assert len(out) == 1
        assert out.iloc[0]["forward_price"] == pytest.approx(100.0)
        assert pd.isna(out.iloc[0]["carry_rate"])

    def test_tte_zero_with_external_underlying(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 99.0, "strike": 100,
             "side": "C", "tte": 0.0, "bid": 4, "ask": 6, "mid": 5.0,
             "spread": 2, "moneyness": 0.0, "iv": 0.20},
            {"timestamp": 1, "underlying_mid": 99.0, "strike": 100,
             "side": "P", "tte": 0.0, "bid": 2, "ask": 4, "mid": 3.0,
             "spread": 2, "moneyness": 0.0, "iv": 0.20},
        ])
        spot = pd.Series({1: 101.0})
        out = extract_forward(chain, underlying_mid=spot)
        assert len(out) == 1
        assert out.iloc[0]["forward_price"] == pytest.approx(101.0)


class TestExtractForwardMissingUnderlying:
    def test_missing_underlying_yields_nan_carry_rate(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": np.nan, "strike": 100,
             "side": "C", "tte": 0.25, "bid": 4, "ask": 6, "mid": 5.0,
             "spread": 2, "moneyness": 0.0, "iv": 0.20},
            {"timestamp": 1, "underlying_mid": np.nan, "strike": 100,
             "side": "P", "tte": 0.25, "bid": 2, "ask": 4, "mid": 3.0,
             "spread": 2, "moneyness": 0.0, "iv": 0.20},
        ])
        out = extract_forward(chain)
        assert len(out) == 1
        assert out.iloc[0]["forward_price"] == pytest.approx(102.0)
        assert pd.isna(out.iloc[0]["carry_rate"])


class TestExtractForwardNoPaired:
    def test_no_paired_strikes_yields_nan(self):
        chain = _make_chain([
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 95,
             "side": "C", "tte": 0.25, "bid": 4, "ask": 6, "mid": 5.0,
             "spread": 2, "moneyness": -0.1, "iv": 0.20},
            {"timestamp": 1, "underlying_mid": 100.0, "strike": 105,
             "side": "P", "tte": 0.25, "bid": 2, "ask": 4, "mid": 3.0,
             "spread": 2, "moneyness": 0.1, "iv": 0.20},
        ])
        out = extract_forward(chain)
        assert len(out) == 1
        assert pd.isna(out.iloc[0]["forward_price"])
        assert pd.isna(out.iloc[0]["carry_rate"])
        assert out.iloc[0]["n_strikes_used"] == 0
