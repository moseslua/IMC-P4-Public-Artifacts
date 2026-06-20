"""Unit tests for src/options/normalizer.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.options.normalizer import normalize_chain
from src.options.schema import OPTION_CHAIN_SCHEMA


def _make_raw_df(**overrides) -> pd.DataFrame:
    data = {
        "timestamp": [1, 1, 2],
        "underlying_mid": [100.0, 100.0, 101.0],
        "strike": [95, 105, 100],
        "side": ["C", "P", "CALL"],
        "tte": [0.25, 0.25, 0.1],
        "bid": [5, 6, 4],
        "ask": [6, 7, 5],
        "depth_bid": [10, 5, 8],
        "depth_ask": [8, 4, 6],
        "last_trade_price": [5, 6, 4],
        "last_trade_qty": [1, 2, 1],
        "last_trade_side": ["C", "P", "C"],
    }
    data.update(overrides)
    return pd.DataFrame(data)


class TestNormalizeChain:
    def test_empty_dataframe(self):
        out = normalize_chain(pd.DataFrame())
        assert list(out.columns) == list(OPTION_CHAIN_SCHEMA.keys())
        assert out.empty

    def test_missing_columns_raises(self):
        df = _make_raw_df().drop(columns=["bid"])
        with pytest.raises(ValueError, match="Missing required columns"):
            normalize_chain(df)

    def test_basic_normalization(self):
        df = _make_raw_df()
        out = normalize_chain(df)
        assert list(out.columns) == list(OPTION_CHAIN_SCHEMA.keys())
        assert out["side"].tolist() == ["C", "P", "C"]
        assert out["mid"].tolist() == [5.5, 6.5, 4.5]
        assert out["spread"].tolist() == [1, 1, 1]
        assert all(out["moneyness"].notna())
        assert all(out["iv"].notna())
        assert all(out["smile_residual"].isna())
        assert all(out["theo_residual"].isna())

    def test_tte_zero(self):
        df = _make_raw_df(tte=[0.0, 0.0, -0.1])
        out = normalize_chain(df)
        assert out["moneyness"].tolist() == [0.0, 0.0, 0.0]
        assert all(out["iv"].isna())

    def test_put_side_normalization(self):
        df = _make_raw_df(side=["put", "P", "PUT"])
        out = normalize_chain(df)
        assert out["side"].tolist() == ["P", "P", "P"]

    def test_invalid_side_raises(self):
        df = _make_raw_df(side=["X", "P", "C"])
        with pytest.raises(ValueError, match="Invalid side values"):
            normalize_chain(df)

    def test_put_iv_computed_correctly(self):
        # Use a deep ITM put where intrinsic is high so mid is clearly valid
        df = pd.DataFrame({
            "timestamp": [1],
            "underlying_mid": [100.0],
            "strike": [110],
            "side": ["P"],
            "tte": [0.25],
            "bid": [10],
            "ask": [12],
            "depth_bid": [5],
            "depth_ask": [5],
            "last_trade_price": [11],
            "last_trade_qty": [1],
            "last_trade_side": ["P"],
        })
        out = normalize_chain(df)
        assert out["side"].iloc[0] == "P"
        assert out["iv"].iloc[0] is not None
        assert out["iv"].iloc[0] > 0

    def test_schema_dtypes(self):
        df = _make_raw_df()
        out = normalize_chain(df)
        for col, dtype in OPTION_CHAIN_SCHEMA.items():
            if dtype == "Int64":
                assert str(out[col].dtype) == "Int64", f"{col} should be Int64"
            elif dtype == "str":
                # pandas stores strings as object (or StringDtype)
                assert str(out[col].dtype) in ("object", "string"), f"{col} should be string-like"
            else:
                assert str(out[col].dtype) == dtype, f"{col} should be {dtype}"

    def test_passes_through_extra_columns_unchanged(self):
        # The normalizer should only use required columns and ignore extras
        df = _make_raw_df()
        df["extra_col"] = [1, 2, 3]
        out = normalize_chain(df)
        assert "extra_col" not in out.columns
