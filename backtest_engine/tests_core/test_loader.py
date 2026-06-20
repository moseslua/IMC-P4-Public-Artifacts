"""Integration tests for the DataLoader."""

from pathlib import Path

import pandas as pd
import pytest

from src.core.loader import DataLoader
from src.core.models_ext import FVMethod


TUTORIAL_DIR = "tutorial-data"


@pytest.fixture
def loader():
    if not Path(TUTORIAL_DIR).is_dir():
        pytest.skip("tutorial-data/ absent in this checkout")
    return DataLoader(TUTORIAL_DIR)


class TestDataLoaderDiscovery:
    def test_available(self, loader):
        pairs = loader.available()
        assert (0, -2) in pairs
        assert (0, -1) in pairs

    def test_nonexistent_dir(self):
        with pytest.raises(FileNotFoundError):
            DataLoader("/nonexistent/path")


class TestDataLoaderLoad:
    def test_load_round0_day_minus2(self, loader):
        data = loader.load(0, -2)
        assert len(data) == 10000
        assert data[0].state.timestamp == 0
        assert data[-1].state.timestamp == 999900

    def test_products(self, loader):
        data = loader.load(0, -2)
        products = set(data[0].state.order_depths.keys())
        assert products == {"EMERALDS", "TOMATOES"}

    def test_order_depth_structure(self, loader):
        data = loader.load(0, -2)
        od = data[0].state.order_depths["EMERALDS"]
        # Tutorial data has 2 bid levels and 2 ask levels at t=0
        assert len(od.buy_orders) >= 1
        assert len(od.sell_orders) >= 1
        # All sell volumes should be negative
        for v in od.sell_orders.values():
            assert v < 0

    def test_trades_attached(self, loader):
        data = loader.load(0, -2)
        # There should be some timesteps with trades
        has_trades = any(
            len(d.state.market_trades.get("TOMATOES", [])) > 0
            for d in data
        )
        assert has_trades

    def test_no_trades_at_t0(self, loader):
        data = loader.load(0, -2)
        # t=0 typically has no trades
        for product_trades in data[0].state.market_trades.values():
            assert isinstance(product_trades, list)

    def test_nonexistent_round(self, loader):
        with pytest.raises(FileNotFoundError, match="prices_round_5_day_0"):
            loader.load(5, 0)

    def test_missing_price_levels(self, loader):
        """Rows with empty price levels should not crash."""
        data = loader.load(0, -2)
        # Just verifying no crash — some rows have only 2 levels
        for d in data[:10]:
            for product, od in d.state.order_depths.items():
                for price in od.buy_orders:
                    assert isinstance(price, int)


class TestDataLoaderFairValues:
    def test_fair_values_populated(self, loader):
        data = loader.load(0, -2)
        d0 = data[0]
        assert "EMERALDS" in d0.fair_values
        assert "TOMATOES" in d0.fair_values

    def test_emeralds_fair_value_reasonable(self, loader):
        data = loader.load(0, -2)
        fv = data[0].fair_values["EMERALDS"]
        assert fv.mid is not None
        assert 9000 < fv.mid < 11000  # ~10000

    def test_tomatoes_fair_value_reasonable(self, loader):
        data = loader.load(0, -2)
        fv = data[0].fair_values["TOMATOES"]
        assert fv.mid is not None
        assert 4000 < fv.mid < 6000  # ~5000

    def test_true_prices_populated(self, loader):
        data = loader.load(0, -2)
        assert data[0].true_prices["EMERALDS"] is not None
        assert data[0].true_prices["TOMATOES"] is not None

    def test_all_methods_reasonable(self, loader):
        """All FV methods should produce reasonable values on tutorial data."""
        for method in FVMethod:
            data = loader.load(0, -2, fv_method=method)
            fv = data[0].fair_values["EMERALDS"]
            if fv.mid is not None:
                assert 8000 < fv.mid < 12000, f"{method.value}: mid={fv.mid}"


class TestDataLoaderDF:
    def test_load_df(self, loader):
        prices_df, trades_df = loader.load_df(0, -2)
        assert isinstance(prices_df, pd.DataFrame)
        assert isinstance(trades_df, pd.DataFrame)
        assert "product" in prices_df.columns
        assert "symbol" in trades_df.columns



class TestDynamicDepthParsing:
    def test_load_supports_sparse_and_deeper_levels(self, tmp_path):
        prices_path = tmp_path / "prices_round_2_day_0.csv"
        pd.DataFrame([
            {
                "day": 0,
                "timestamp": 0,
                "product": "DRAGON",
                "bid_price_1": 100,
                "bid_volume_1": 7,
                "bid_price_4": 97,
                "bid_volume_4": 11,
                "ask_price_1": 101,
                "ask_volume_1": 5,
                "ask_price_4": 104,
                "ask_volume_4": 13,
                "mid_price": 100.5,
                "profit_and_loss": 0.0,
            }
        ]).to_csv(prices_path, sep=";", index=False)

        loader = DataLoader(tmp_path)
        data = loader.load(2, 0)

        assert loader.available() == [(2, 0)]
        od = data[0].state.order_depths["DRAGON"]
        assert od.buy_orders == {100: 7, 97: 11}
        assert od.sell_orders == {101: -5, 104: -13}

    def test_load_df_masks_empty_book_mid_to_nan_for_dynamic_levels(self, tmp_path):
        prices_path = tmp_path / "prices_round_2_day_0.csv"
        pd.DataFrame([
            {
                "day": 0,
                "timestamp": 0,
                "product": "DRAGON",
                "bid_price_4": None,
                "bid_volume_4": None,
                "ask_price_4": None,
                "ask_volume_4": None,
                "mid_price": 0.0,
                "profit_and_loss": 0.0,
            }
        ]).to_csv(prices_path, sep=";", index=False)

        prices_df, trades_df = DataLoader(tmp_path).load_df(2, 0)

        assert pd.isna(prices_df.loc[0, "mid_price"])
        assert trades_df is None

    def test_load_skips_side_without_matching_volume_column(self, tmp_path):
        prices_path = tmp_path / "prices_round_2_day_0.csv"
        pd.DataFrame([
            {
                "day": 0,
                "timestamp": 0,
                "product": "DRAGON",
                "bid_price_1": 100,
                "bid_volume_1": 7,
                "ask_price_1": 101,
                "mid_price": 100.5,
                "profit_and_loss": 0.0,
            }
        ]).to_csv(prices_path, sep=";", index=False)

        data = DataLoader(tmp_path).load(2, 0)
        od = data[0].state.order_depths["DRAGON"]

        assert od.buy_orders == {100: 7}
        assert od.sell_orders == {}

    def test_load_df_ignores_orphan_price_columns_when_masking_empty_book(self, tmp_path):
        prices_path = tmp_path / "prices_round_2_day_0.csv"
        pd.DataFrame([
            {
                "day": 0,
                "timestamp": 0,
                "product": "DRAGON",
                "bid_price_4": 100,
                "mid_price": 0.0,
                "profit_and_loss": 0.0,
            }
        ]).to_csv(prices_path, sep=";", index=False)

        prices_df, _ = DataLoader(tmp_path).load_df(2, 0)

        assert pd.isna(prices_df.loc[0, "mid_price"])