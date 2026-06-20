"""Tests for src/options/smile.py."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.analyzer.options_pricer import bs_call, bs_put, smile_iv
from src.options.schema import OPTION_CHAIN_SCHEMA
from src.options.smile import fit_smiles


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

    # Reorder to schema and coerce dtypes.
    df = df[list(OPTION_CHAIN_SCHEMA.keys())]
    for col, dtype in OPTION_CHAIN_SCHEMA.items():
        if dtype == "Int64":
            df[col] = df[col].astype("Int64")
        elif dtype == "str":
            df[col] = df[col].astype("object")
        else:
            df[col] = df[col].astype(dtype)
    return df


class TestFitSmilesEmpty:
    def test_empty_input(self):
        empty = pd.DataFrame(columns=list(OPTION_CHAIN_SCHEMA.keys()))
        out_chain, out_fit = fit_smiles(empty)
        assert out_chain.empty
        assert out_fit.empty

        assert list(out_fit.columns) == [
            "timestamp",
            "r2",
            "rmse",
            "max_residual",
            "n_points",
            "a",
            "b",
            "c",
        ]

    def test_empty_no_columns(self):
        out_chain, out_fit = fit_smiles(pd.DataFrame())
        assert out_chain.empty
        assert out_fit.empty


class TestFitSmilesBasic:
    def test_perfect_parabolic_smile(self):
        ts = 1
        S = 100.0
        T = 0.25
        a, b, c = 0.1, 0.0, 0.2
        strikes = [90, 95, 100, 105, 110]
        moneyness = [math.log(k / S) / math.sqrt(T) for k in strikes]
        ivs = [smile_iv(m, (a, b, c)) for m in moneyness]

        rows = []
        for k, m, iv in zip(strikes, moneyness, ivs):
            mid, _ = bs_call(S, k, T, iv)
            rows.append(
                {
                    "timestamp": ts,
                    "underlying_mid": S,
                    "strike": k,
                    "side": "C",
                    "tte": T,
                    "mid": mid,
                    "iv": iv,
                    "moneyness": m,
                    "bid": int(mid),
                    "ask": int(mid) + 1,
                }
            )

        chain = _make_chain(rows)
        out_chain, out_fit = fit_smiles(chain)

        assert len(out_fit) == 1
        assert out_fit.iloc[0]["r2"] > 0.999
        assert out_fit.iloc[0]["rmse"] < 1e-6
        assert out_fit.iloc[0]["n_points"] == 5
        assert np.allclose(out_chain["smile_residual"], 0.0, atol=1e-6)
        assert np.allclose(out_chain["theo_residual"], 0.0, atol=1e-6)

    def test_perfect_parabolic_put(self):
        ts = 1
        S = 100.0
        T = 0.25
        a, b, c = 0.05, 0.02, 0.18
        strikes = [90, 95, 100, 105, 110]
        moneyness = [math.log(k / S) / math.sqrt(T) for k in strikes]
        ivs = [smile_iv(m, (a, b, c)) for m in moneyness]

        rows = []
        for k, m, iv in zip(strikes, moneyness, ivs):
            mid, _ = bs_put(S, k, T, iv)
            rows.append(
                {
                    "timestamp": ts,
                    "underlying_mid": S,
                    "strike": k,
                    "side": "P",
                    "tte": T,
                    "mid": mid,
                    "iv": iv,
                    "moneyness": m,
                }
            )

        chain = _make_chain(rows)
        out_chain, out_fit = fit_smiles(chain)

        assert len(out_fit) == 1
        assert out_fit.iloc[0]["r2"] > 0.999
        assert np.allclose(out_chain["theo_residual"], 0.0, atol=1e-6)

    def test_insufficient_points_no_fit(self):
        rows = [
            {
                "timestamp": 1,
                "underlying_mid": 100.0,
                "strike": 100,
                "side": "C",
                "tte": 0.25,
                "mid": 4.0,
                "iv": 0.2,
                "moneyness": 0.0,
            },
            {
                "timestamp": 1,
                "underlying_mid": 100.0,
                "strike": 105,
                "side": "C",
                "tte": 0.25,
                "mid": 2.0,
                "iv": 0.22,
                "moneyness": 0.5,
            },
        ]
        chain = _make_chain(rows)
        out_chain, out_fit = fit_smiles(chain)

        assert out_fit.empty
        assert out_chain["smile_residual"].isna().all()
        assert out_chain["theo_residual"].isna().all()

    def test_mixed_valid_invalid_iv(self):
        rows = [
            {
                "timestamp": 1,
                "underlying_mid": 100.0,
                "strike": 90,
                "side": "C",
                "tte": 0.25,
                "mid": 10.0,
                "iv": 0.25,
                "moneyness": -0.67,
            },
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
            {
                "timestamp": 1,
                "underlying_mid": 100.0,
                "strike": 110,
                "side": "C",
                "tte": 0.25,
                "mid": 1.0,
                "iv": 0.18,
                "moneyness": 0.63,
            },
            {
                "timestamp": 1,
                "underlying_mid": 100.0,
                "strike": 115,
                "side": "C",
                "tte": 0.0,
                "mid": 0.0,
                "iv": None,
                "moneyness": 0.0,
            },
        ]
        chain = _make_chain(rows)
        out_chain, out_fit = fit_smiles(chain)

        assert len(out_fit) == 1
        assert out_fit.iloc[0]["n_points"] == 3
        # Row with invalid IV keeps NaN smile_residual.
        assert pd.isna(out_chain.iloc[3]["smile_residual"])
        # But theo_residual is computed for every row in a fitted timestamp.
        assert pd.notna(out_chain.iloc[3]["theo_residual"])

    def test_multiple_timestamps(self):
        rows_ts1 = [
            {
                "timestamp": 1,
                "underlying_mid": 100.0,
                "strike": 90,
                "side": "C",
                "tte": 0.25,
                "mid": 10.0,
                "iv": 0.25,
                "moneyness": -0.67,
            },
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
            {
                "timestamp": 1,
                "underlying_mid": 100.0,
                "strike": 110,
                "side": "C",
                "tte": 0.25,
                "mid": 1.0,
                "iv": 0.18,
                "moneyness": 0.63,
            },
        ]
        rows_ts2 = [
            {
                "timestamp": 2,
                "underlying_mid": 101.0,
                "strike": 95,
                "side": "P",
                "tte": 0.25,
                "mid": 2.0,
                "iv": 0.22,
                "moneyness": -0.60,
            },
            {
                "timestamp": 2,
                "underlying_mid": 101.0,
                "strike": 101,
                "side": "P",
                "tte": 0.25,
                "mid": 3.5,
                "iv": 0.19,
                "moneyness": 0.0,
            },
            {
                "timestamp": 2,
                "underlying_mid": 101.0,
                "strike": 105,
                "side": "P",
                "tte": 0.25,
                "mid": 5.0,
                "iv": 0.21,
                "moneyness": 0.28,
            },
        ]
        chain = _make_chain(rows_ts1 + rows_ts2)
        out_chain, out_fit = fit_smiles(chain)

        assert len(out_fit) == 2
        assert set(out_fit["timestamp"].tolist()) == {1, 2}
        assert out_chain["smile_residual"].notna().sum() == 6

    def test_all_ivs_identical(self):
        rows = [
            {
                "timestamp": 1,
                "underlying_mid": 100.0,
                "strike": 90,
                "side": "C",
                "tte": 0.25,
                "mid": 10.0,
                "iv": 0.20,
                "moneyness": -0.67,
            },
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
            {
                "timestamp": 1,
                "underlying_mid": 100.0,
                "strike": 110,
                "side": "C",
                "tte": 0.25,
                "mid": 1.0,
                "iv": 0.20,
                "moneyness": 0.63,
            },
        ]
        chain = _make_chain(rows)
        out_chain, out_fit = fit_smiles(chain)

        assert len(out_fit) == 1
        assert out_fit.iloc[0]["r2"] == 1.0
        assert out_fit.iloc[0]["rmse"] < 1e-10
        assert np.allclose(out_chain["smile_residual"], 0.0, atol=1e-10)

    def test_fit_quality_dtypes(self):
        rows = [
            {
                "timestamp": 1,
                "underlying_mid": 100.0,
                "strike": 90,
                "side": "C",
                "tte": 0.25,
                "mid": 10.0,
                "iv": 0.25,
                "moneyness": -0.67,
            },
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
            {
                "timestamp": 1,
                "underlying_mid": 100.0,
                "strike": 110,
                "side": "C",
                "tte": 0.25,
                "mid": 1.0,
                "iv": 0.18,
                "moneyness": 0.63,
            },
        ]
        chain = _make_chain(rows)
        _out_chain, out_fit = fit_smiles(chain)


        assert str(out_fit["timestamp"].dtype) == "int64"
        assert str(out_fit["r2"].dtype).startswith("float")
        assert str(out_fit["rmse"].dtype).startswith("float")
        assert str(out_fit["max_residual"].dtype).startswith("float")
        assert str(out_fit["n_points"].dtype) == "int64"
        assert str(out_fit["a"].dtype).startswith("float")
        assert str(out_fit["b"].dtype).startswith("float")
        assert str(out_fit["c"].dtype).startswith("float")
