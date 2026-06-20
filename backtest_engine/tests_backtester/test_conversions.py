"""Unit tests for conversion mechanics."""

import pytest

from src.core.models import ConversionObservation, Observation
from src.backtester.conversions import process_conversion


@pytest.fixture
def obs():
    return Observation(
        conversionObservations={
            "MAC": ConversionObservation(
                bidPrice=100.0,
                askPrice=102.0,
                transportFees=1.0,
                exportTariff=0.5,
                importTariff=0.5,
                sugarPrice=50.0,
                sunlightIndex=2000.0,
            )
        }
    )


class TestConversion:
    def test_within_limit(self, obs):
        actual, pnl = process_conversion(5, "MAC", 20, obs, 10)
        assert actual == 5

    def test_exceeds_limit_clamped(self, obs):
        actual, pnl = process_conversion(15, "MAC", 20, obs, 10)
        assert actual == 10

    def test_wrong_direction_blocked(self, obs):
        # Position is long, trying to convert negative (wrong direction)
        actual, pnl = process_conversion(-5, "MAC", 20, obs, 10)
        assert actual == 0
        assert pnl == 0.0

    def test_clamped_to_position(self, obs):
        actual, pnl = process_conversion(5, "MAC", 3, obs, 10)
        assert actual == 3

    def test_pnl_sell_externally(self, obs):
        actual, pnl = process_conversion(5, "MAC", 10, obs, 10)
        assert actual == 5
        # pnl = 5 * (100.0 - 1.0 - 0.5) = 5 * 98.5 = 492.5
        assert pnl == pytest.approx(492.5)

    def test_pnl_buy_externally(self, obs):
        # Short position, convert negative
        actual, pnl = process_conversion(-5, "MAC", -10, obs, 10)
        assert actual == -5
        # pnl = 5 * -(102.0 + 1.0 + 0.5) = 5 * -103.5 = -517.5
        assert pnl == pytest.approx(-517.5)

    def test_no_conversion_observation(self):
        obs = Observation()
        actual, pnl = process_conversion(5, "MAC", 10, obs, 10)
        assert actual == 0
        assert pnl == 0.0

    def test_zero_position(self, obs):
        actual, pnl = process_conversion(5, "MAC", 0, obs, 10)
        assert actual == 0

    def test_zero_conversions(self, obs):
        actual, pnl = process_conversion(0, "MAC", 10, obs, 10)
        assert actual == 0
