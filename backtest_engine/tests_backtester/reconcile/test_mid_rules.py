"""Unit tests for the shared portal-equivalent mid-price rule."""

from src.core.models import OrderDepth
from src.backtester.reconcile.mid_rules import portal_mid


def test_two_sided_book_midpoint():
    od = OrderDepth(buy_orders={12990: 25}, sell_orders={13007: -9})
    assert portal_mid(od) == 12998.5


def test_bid_only_book():
    od = OrderDepth(buy_orders={9998: 21}, sell_orders={})
    assert portal_mid(od) == 9998.0


def test_ask_only_book():
    od = OrderDepth(buy_orders={}, sell_orders={10016: -15})
    assert portal_mid(od) == 10016.0


def test_empty_book():
    od = OrderDepth(buy_orders={}, sell_orders={})
    assert portal_mid(od) is None


def test_none_input():
    assert portal_mid(None) is None


def test_multi_level_uses_best():
    od = OrderDepth(
        buy_orders={12990: 25, 12985: 10},
        sell_orders={13007: -9, 13010: -22},
    )
    assert portal_mid(od) == 12998.5
