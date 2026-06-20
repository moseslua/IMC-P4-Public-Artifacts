"""Tests for the Round 3 historical options backtester."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from src.options.historical_backtester import (
    HistoricalOptionsBacktestConfig,
    HistoricalOptionsContext,
    IntrinsicLinkStrategy,
    RidgeDistilledSignalStrategy,
    load_r3_historical_option_chain,
    make_historical_options_strategy,
    run_historical_options_backtest,
)

PRICE_COLUMNS = [
    "day",
    "timestamp",
    "product",
    "bid_price_1",
    "bid_volume_1",
    "bid_price_2",
    "bid_volume_2",
    "bid_price_3",
    "bid_volume_3",
    "ask_price_1",
    "ask_volume_1",
    "ask_price_2",
    "ask_volume_2",
    "ask_price_3",
    "ask_volume_3",
    "mid_price",
    "profit_and_loss",
]


def _price_row(
    *,
    day: int,
    timestamp: int,
    product: str,
    bid: int,
    bid_volume: int,
    ask: int,
    ask_volume: int,
) -> dict:
    return {
        "day": day,
        "timestamp": timestamp,
        "product": product,
        "bid_price_1": bid,
        "bid_volume_1": bid_volume,
        "bid_price_2": pd.NA,
        "bid_volume_2": pd.NA,
        "bid_price_3": pd.NA,
        "bid_volume_3": pd.NA,
        "ask_price_1": ask,
        "ask_volume_1": ask_volume,
        "ask_price_2": pd.NA,
        "ask_volume_2": pd.NA,
        "ask_price_3": pd.NA,
        "ask_volume_3": pd.NA,
        "mid_price": (bid + ask) / 2,
        "profit_and_loss": 0.0,
    }


def _write_synthetic_r3_history(root: Path) -> None:
    rows = [
        _price_row(
            day=0,
            timestamp=0,
            product="VELVETFRUIT_EXTRACT",
            bid=4999,
            bid_volume=100,
            ask=5001,
            ask_volume=100,
        ),
        _price_row(
            day=0,
            timestamp=0,
            product="HYDROGEL_PACK",
            bid=9999,
            bid_volume=100,
            ask=10001,
            ask_volume=100,
        ),
        _price_row(
            day=0,
            timestamp=0,
            product="VEV_4000",
            bid=940,
            bid_volume=10,
            ask=950,
            ask_volume=10,
        ),
        _price_row(
            day=0,
            timestamp=0,
            product="VEV_4500",
            bid=440,
            bid_volume=10,
            ask=450,
            ask_volume=10,
        ),
        _price_row(
            day=0,
            timestamp=100,
            product="VELVETFRUIT_EXTRACT",
            bid=5049,
            bid_volume=100,
            ask=5051,
            ask_volume=100,
        ),
        _price_row(
            day=0,
            timestamp=100,
            product="HYDROGEL_PACK",
            bid=10009,
            bid_volume=100,
            ask=10011,
            ask_volume=100,
        ),
        _price_row(
            day=0,
            timestamp=100,
            product="VEV_4000",
            bid=1048,
            bid_volume=10,
            ask=1058,
            ask_volume=10,
        ),
        _price_row(
            day=0,
            timestamp=100,
            product="VEV_4500",
            bid=548,
            bid_volume=10,
            ask=558,
            ask_volume=10,
        ),
    ]
    pd.DataFrame(rows, columns=PRICE_COLUMNS).to_csv(
        root / "prices_round_3_day_0.csv",
        sep=";",
        index=False,
    )
    pd.DataFrame(
        columns=["timestamp", "buyer", "seller", "symbol", "currency", "price", "quantity"]
    ).to_csv(root / "trades_round_3_day_0.csv", sep=";", index=False)


def test_load_r3_historical_option_chain_uses_day_aware_tte(tmp_path: Path) -> None:
    _write_synthetic_r3_history(tmp_path)

    chain = load_r3_historical_option_chain(tmp_path, days=(0,))

    assert set(chain["product"]) == {"VEV_4000", "VEV_4500"}
    assert set(chain["day"]) == {0}
    first = chain[(chain["timestamp"] == 0) & (chain["product"] == "VEV_4000")].iloc[0]
    assert first["strike"] == 4000
    assert first["tte"] == pytest.approx(8 / 250)
    assert first["parity_edge"] == pytest.approx(-55.0)
    assert first["depth_ask"] == 10
    assert first["aux_mid"] == pytest.approx(10000.0)


def test_factory_builds_ridge_distilled_strategy() -> None:
    strategy = make_historical_options_strategy(
        "ridge-distilled",
        entry_edge=0.1,
        exit_edge=0.02,
        max_position=9,
    )

    assert isinstance(strategy, RidgeDistilledSignalStrategy)
    assert strategy.entry_score == pytest.approx(0.1)
    assert strategy.exit_score == pytest.approx(0.02)
    assert strategy.max_abs_position == 9


def test_ridge_distilled_strategy_uses_online_features() -> None:
    strategy = RidgeDistilledSignalStrategy(
        entry_score=0.01,
        exit_score=0.0,
        max_abs_position=9,
    )
    targets: dict[str, int] = {}

    for tick in range(16):
        rows = []
        for product, base_mid, residual_sign in (
            ("VEV_5000", 110.0, -1.0),
            ("VEV_5100", 70.0, 0.4),
            ("VEV_5200", 42.0, 0.2),
            ("VEV_5300", 25.0, -0.1),
        ):
            curve = 0.08 * tick * tick if product == "VEV_5000" else 0.02 * tick
            rows.append(
                {
                    "day": 0,
                    "timestamp": tick * 100,
                    "product": product,
                    "underlying_mid": 5000.0 + tick,
                    "aux_mid": 10000.0 + tick * 2.0,
                    "strike": int(product.split("_")[1]),
                    "tte": 8 / 250,
                    "bid": base_mid + curve - 1.0,
                    "ask": base_mid + curve + 1.0,
                    "mid": base_mid + curve,
                    "spread": 2.0,
                    "iv": 0.20 + tick * 0.001,
                    "smile_residual": residual_sign * tick * 0.01,
                    "theo_residual": 0.0,
                    "depth_bid": 20,
                    "depth_ask": 20,
                    "last_trade_price": pd.NA,
                    "last_trade_qty": pd.NA,
                    "last_trade_side": None,
                    "parity_edge": 0.0,
                }
            )
        ctx = HistoricalOptionsContext(
            day=0,
            timestamp=tick * 100,
            chain=pd.DataFrame(rows),
            positions={},
            cash=0.0,
        )
        targets = strategy.target_positions(ctx)

    assert targets["VEV_5000"] > 0
    assert abs(targets["VEV_5000"]) <= 9


def test_ridge_distilled_backtest_path_runs_with_smile_fit(tmp_path: Path) -> None:
    rows = []
    for tick in range(18):
        timestamp = tick * 100
        underlying_mid = 5000 + tick
        aux_mid = 10000 + tick * 2
        rows.extend(
            [
                _price_row(
                    day=0,
                    timestamp=timestamp,
                    product="VELVETFRUIT_EXTRACT",
                    bid=underlying_mid - 1,
                    bid_volume=100,
                    ask=underlying_mid + 1,
                    ask_volume=100,
                ),
                _price_row(
                    day=0,
                    timestamp=timestamp,
                    product="HYDROGEL_PACK",
                    bid=aux_mid - 1,
                    bid_volume=100,
                    ask=aux_mid + 1,
                    ask_volume=100,
                ),
            ]
        )
        for strike in (5000, 5100, 5200, 5300):
            price = max(5, 120 - (strike - 5000) // 3 + tick)
            rows.append(
                _price_row(
                    day=0,
                    timestamp=timestamp,
                    product=f"VEV_{strike}",
                    bid=price - 1,
                    bid_volume=20,
                    ask=price + 1,
                    ask_volume=20,
                )
            )

    pd.DataFrame(rows, columns=PRICE_COLUMNS).to_csv(
        tmp_path / "prices_round_3_day_0.csv",
        sep=";",
        index=False,
    )
    pd.DataFrame(
        columns=["timestamp", "buyer", "seller", "symbol", "currency", "price", "quantity"]
    ).to_csv(tmp_path / "trades_round_3_day_0.csv", sep=";", index=False)

    result = run_historical_options_backtest(
        HistoricalOptionsBacktestConfig(data_dir=tmp_path, days=(0,)),
        RidgeDistilledSignalStrategy(entry_score=0.01, exit_score=0.0, max_abs_position=4),
    )

    assert result.summary["strategy"] == "ridge-distilled"
    assert result.summary["config"]["fit_smile"] is True
    assert result.summary["chain_rows"] == 72
    assert set(result.trades["product"].unique()) <= {
        "VEV_5000",
        "VEV_5100",
        "VEV_5200",
        "VEV_5300",
    }


def test_intrinsic_link_backtest_crosses_executable_quotes(tmp_path: Path) -> None:
    _write_synthetic_r3_history(tmp_path)

    result = run_historical_options_backtest(
        HistoricalOptionsBacktestConfig(
            data_dir=tmp_path,
            days=(0,),
            max_trade_size=5,
            max_position_per_option=5,
        ),
        IntrinsicLinkStrategy(entry_edge=25, exit_edge=5, max_abs_position=5),
    )

    assert result.summary["total_pnl"] == pytest.approx(980.0)
    assert result.summary["day_pnl"] == {"0": pytest.approx(980.0)}
    assert result.summary["num_trades"] == 4
    assert result.trades["side"].tolist() == ["BUY", "BUY", "SELL", "SELL"]
    assert result.equity_curve["total_pnl"].iloc[-1] == pytest.approx(980.0)

    out = result.write(tmp_path / "out")
    assert (out / "summary.json").exists()
    assert (out / "equity_curve.csv").exists()
    summary = json.loads((out / "summary.json").read_text())
    assert summary["total_pnl"] == pytest.approx(980.0)


def test_cli_options_backtest_writes_artifacts(tmp_path: Path) -> None:
    _write_synthetic_r3_history(tmp_path)
    out_dir = tmp_path / "cli-out"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.cli",
            "options-backtest",
            "--data-dir",
            str(tmp_path),
            "--day",
            "0",
            "--entry-edge",
            "25",
            "--exit-edge",
            "5",
            "--max-position",
            "5",
            "--max-trade-size",
            "5",
            "--out-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "Historical options backtest" in result.stdout
    summary = json.loads((out_dir / "summary.json").read_text())
    assert summary["total_pnl"] == pytest.approx(980.0)
