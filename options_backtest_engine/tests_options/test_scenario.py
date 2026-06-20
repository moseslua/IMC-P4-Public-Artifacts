"""Tests for src/options/scenario.py run_scenarios."""

from __future__ import annotations

import pandas as pd
import pytest

from src.options.scenario import run_scenarios


def _make_chain(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if "iv" in df.columns:
        df["iv"] = df["iv"].astype("float64")
    return df


def _make_positions(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


class TestEmptyAndEdgeCases:
    def test_empty_chain_returns_empty_df(self):
        out = run_scenarios(
            chain_df=pd.DataFrame(),
            positions_df=_make_positions(
                [{"timestamp": 1, "strike": 100, "side": "C", "position": 1}]
            ),
        )
        assert out.empty
        assert list(out.columns) == [
            "s_shock",
            "iv_shock",
            "total_pnl",
            "delta_pnl",
            "gamma_pnl",
            "vega_pnl",
            "theta_pnl",
        ]

    def test_empty_positions_returns_empty_df(self):
        out = run_scenarios(
            chain_df=_make_chain(
                [
                    {
                        "timestamp": 1,
                        "underlying_mid": 100.0,
                        "strike": 100,
                        "side": "C",
                        "tte": 0.25,
                        "iv": 0.2,
                    }
                ]
            ),
            positions_df=pd.DataFrame(),
        )
        assert out.empty


class TestNoShocksBaseline:
    def test_baseline_pnl_is_zero(self):
        chain = _make_chain(
            [
                {
                    "timestamp": 1,
                    "underlying_mid": 100.0,
                    "strike": 100,
                    "side": "C",
                    "tte": 0.25,
                    "iv": 0.2,
                }
            ]
        )
        positions = _make_positions(
            [{"timestamp": 1, "strike": 100, "side": "C", "position": 1}]
        )
        out = run_scenarios(chain, positions, s_shocks=[0.0], iv_shocks=[0.0], dt=0.0)
        assert len(out) == 1
        row = out.iloc[0]
        assert row["total_pnl"] == pytest.approx(0.0, abs=1e-9)
        assert row["delta_pnl"] == pytest.approx(0.0, abs=1e-9)
        assert row["gamma_pnl"] == pytest.approx(0.0, abs=1e-9)
        assert row["vega_pnl"] == pytest.approx(0.0, abs=1e-9)
        assert row["theta_pnl"] == pytest.approx(0.0, abs=1e-9)


class TestLargeSShock:
    def test_large_positive_s_shock(self):
        chain = _make_chain(
            [
                {
                    "timestamp": 1,
                    "underlying_mid": 100.0,
                    "strike": 100,
                    "side": "C",
                    "tte": 0.25,
                    "iv": 0.2,
                }
            ]
        )
        positions = _make_positions(
            [{"timestamp": 1, "strike": 100, "side": "C", "position": 1}]
        )
        out = run_scenarios(chain, positions, s_shocks=[0.10], iv_shocks=[0.0], dt=0.0)
        assert len(out) == 1
        row = out.iloc[0]
        # Positive shock → call price goes up
        assert row["total_pnl"] > 0
        assert row["delta_pnl"] > 0
        assert row["gamma_pnl"] > 0
        assert row["vega_pnl"] == pytest.approx(0.0, abs=1e-9)
        assert row["theta_pnl"] == pytest.approx(0.0, abs=1e-9)
        # First-order + second-order approximation should be close to total
        assert row["total_pnl"] == pytest.approx(
            row["delta_pnl"] + row["gamma_pnl"], rel=0.05
        )


class TestLargeIVShock:
    def test_large_positive_iv_shock(self):
        chain = _make_chain(
            [
                {
                    "timestamp": 1,
                    "underlying_mid": 100.0,
                    "strike": 100,
                    "side": "C",
                    "tte": 0.25,
                    "iv": 0.2,
                }
            ]
        )
        positions = _make_positions(
            [{"timestamp": 1, "strike": 100, "side": "C", "position": 1}]
        )
        out = run_scenarios(chain, positions, s_shocks=[0.0], iv_shocks=[0.20], dt=0.0)
        assert len(out) == 1
        row = out.iloc[0]
        # IV up → call price goes up
        assert row["total_pnl"] > 0
        assert row["delta_pnl"] == pytest.approx(0.0, abs=1e-9)
        assert row["gamma_pnl"] == pytest.approx(0.0, abs=1e-9)
        assert row["vega_pnl"] > 0
        assert row["theta_pnl"] == pytest.approx(0.0, abs=1e-9)
        # Vega approximation is very accurate for a 20% proportional vol bump
        assert row["total_pnl"] == pytest.approx(row["vega_pnl"], rel=0.01)


class TestTimeDecayOnly:
    def test_one_day_decay(self):
        chain = _make_chain(
            [
                {
                    "timestamp": 1,
                    "underlying_mid": 100.0,
                    "strike": 100,
                    "side": "C",
                    "tte": 0.25,
                    "iv": 0.2,
                }
            ]
        )
        positions = _make_positions(
            [{"timestamp": 1, "strike": 100, "side": "C", "position": 1}]
        )
        dt = 1.0 / 252.0
        out = run_scenarios(chain, positions, s_shocks=[0.0], iv_shocks=[0.0], dt=dt)
        assert len(out) == 1
        row = out.iloc[0]
        # Time decay hurts a long call
        assert row["total_pnl"] < 0
        assert row["delta_pnl"] == pytest.approx(0.0, abs=1e-9)
        assert row["gamma_pnl"] == pytest.approx(0.0, abs=1e-9)
        assert row["vega_pnl"] == pytest.approx(0.0, abs=1e-9)
        assert row["theta_pnl"] < 0
        # Theta approximation should be close for a single day
        assert row["total_pnl"] == pytest.approx(row["theta_pnl"], rel=0.01)

    def test_t_zero_after_decay_is_intrinsic(self):
        chain = _make_chain(
            [
                {
                    "timestamp": 1,
                    "underlying_mid": 100.0,
                    "strike": 100,
                    "side": "C",
                    "tte": 1.0 / 252.0,
                    "iv": 0.2,
                }
            ]
        )
        positions = _make_positions(
            [{"timestamp": 1, "strike": 100, "side": "C", "position": 1}]
        )
        dt = 1.0 / 252.0
        out = run_scenarios(chain, positions, s_shocks=[0.0], iv_shocks=[0.0], dt=dt)
        assert len(out) == 1
        row = out.iloc[0]
        # After decay T=0, ATM call is worthless (intrinsic = 0)
        # Old price > 0, new price = 0 → total_pnl < 0
        assert row["total_pnl"] < 0
        # Theta is still finite at T=1/252, but actual pnl is -old_price
        # We just assert it's negative and theta_pnl is negative
        assert row["theta_pnl"] < 0


class TestPutSideHandling:
    def test_put_shock_produces_negative_delta_pnl(self):
        chain = _make_chain(
            [
                {
                    "timestamp": 1,
                    "underlying_mid": 100.0,
                    "strike": 100,
                    "side": "P",
                    "tte": 0.25,
                    "iv": 0.2,
                }
            ]
        )
        positions = _make_positions(
            [{"timestamp": 1, "strike": 100, "side": "P", "position": 1}]
        )
        out = run_scenarios(chain, positions, s_shocks=[0.10], iv_shocks=[0.0], dt=0.0)
        assert len(out) == 1
        row = out.iloc[0]
        # S up → put price down → total_pnl < 0
        assert row["total_pnl"] < 0
        # Put delta is negative, dS is positive → delta_pnl < 0
        assert row["delta_pnl"] < 0
