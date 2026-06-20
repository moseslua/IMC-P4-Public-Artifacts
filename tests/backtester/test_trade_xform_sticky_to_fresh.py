"""Unit + property tests for `sticky_to_fresh`."""

from __future__ import annotations

import random

from src.core.models import Trade
from src.backtester.trade_xform import sticky_to_fresh


def _t(symbol: str, price: int, qty: int, ts: int,
       buyer: str = "", seller: str = "") -> Trade:
    return Trade(symbol=symbol, price=price, quantity=qty,
                 buyer=buyer, seller=seller, timestamp=ts)


class TestStickyToFresh:
    def test_first_tick_all_fresh(self):
        """prev=None → every trade in curr is fresh."""
        curr = {"OSM": [_t("OSM", 100, 5, 0)]}
        fresh = sticky_to_fresh(curr, None)
        assert fresh == {"OSM": [_t("OSM", 100, 5, 0)]}

    def test_first_tick_empty_prev_dict(self):
        """prev={} behaves like prev=None."""
        curr = {"OSM": [_t("OSM", 100, 5, 0)]}
        fresh = sticky_to_fresh(curr, {})
        assert fresh == {"OSM": [_t("OSM", 100, 5, 0)]}

    def test_identical_sticky_returns_empty(self):
        """curr == prev → fresh[sym] is an empty list for every symbol."""
        curr = {"OSM": [_t("OSM", 100, 5, 0), _t("OSM", 101, 3, 10)]}
        prev = {"OSM": [_t("OSM", 100, 5, 0), _t("OSM", 101, 3, 10)]}
        fresh = sticky_to_fresh(curr, prev)
        assert fresh == {"OSM": []}

    def test_sticky_with_reordered_prev_still_empty(self):
        """Trade identity is by tuple, not order."""
        a = _t("OSM", 100, 5, 0)
        b = _t("OSM", 101, 3, 10)
        fresh = sticky_to_fresh({"OSM": [a, b]}, {"OSM": [b, a]})
        assert fresh == {"OSM": []}

    def test_new_trade_appended_only_new_is_fresh(self):
        """Adding one trade to a sticky snapshot yields exactly that trade."""
        prev = {"OSM": [_t("OSM", 100, 5, 0)]}
        curr = {"OSM": [_t("OSM", 100, 5, 0), _t("OSM", 101, 3, 2)]}
        fresh = sticky_to_fresh(curr, prev)
        assert fresh == {"OSM": [_t("OSM", 101, 3, 2)]}

    def test_symbol_only_in_prev_absent_from_result(self):
        """Result is keyed on `curr`, not on `prev`."""
        prev = {"OSM": [_t("OSM", 100, 5, 0)]}
        curr = {"PEP": [_t("PEP", 200, 7, 5)]}
        fresh = sticky_to_fresh(curr, prev)
        assert "OSM" not in fresh
        assert fresh["PEP"] == [_t("PEP", 200, 7, 5)]

    def test_symbol_only_in_curr_passes_through(self):
        prev = {"OSM": []}
        curr = {"PEP": [_t("PEP", 200, 7, 5)]}
        fresh = sticky_to_fresh(curr, prev)
        assert fresh == {"PEP": [_t("PEP", 200, 7, 5)]}

    def test_per_symbol_isolation(self):
        """Fresh-diff is computed per-symbol; activity in one doesn't
        contaminate the other."""
        prev = {"OSM": [_t("OSM", 100, 5, 0)],
                "PEP": [_t("PEP", 200, 7, 0)]}
        curr = {"OSM": [_t("OSM", 100, 5, 0), _t("OSM", 102, 2, 5)],
                "PEP": [_t("PEP", 200, 7, 0)]}  # PEP sticky
        fresh = sticky_to_fresh(curr, prev)
        assert fresh["OSM"] == [_t("OSM", 102, 2, 5)]
        assert fresh["PEP"] == []

    def test_empty_curr_returns_empty(self):
        assert sticky_to_fresh({}, {"OSM": [_t("OSM", 100, 5, 0)]}) == {}

    def test_curr_none(self):
        assert sticky_to_fresh(None, None) == {}

    def test_different_buyer_seller_are_different_trades(self):
        """Trade identity includes buyer+seller; same price/qty/ts with
        different counterparty is a NEW trade."""
        prev = {"OSM": [_t("OSM", 100, 5, 0, buyer="a", seller="b")]}
        curr = {"OSM": [_t("OSM", 100, 5, 0, buyer="c", seller="d")]}
        fresh = sticky_to_fresh(curr, prev)
        assert len(fresh["OSM"]) == 1
        assert fresh["OSM"][0].buyer == "c"


class TestStickyToFreshProperty:
    """Property: `prev ∪ sticky_to_fresh(curr, prev)` covers all of `curr`
    (modulo ordering) and `fresh` contains exactly the trades in `curr`
    that weren't in `prev`.

    Stated more precisely: for any disjoint streams, set-wise:
        set(curr[sym]) == set(prev[sym]) ∪ set(fresh[sym])
    and
        set(prev[sym]) ∩ set(fresh[sym]) == ∅
    """

    def test_property_random_streams(self):
        rnd = random.Random(42)
        for trial in range(100):
            # Build a random prev + a curr that shares some trades and
            # optionally adds new ones.
            n_prev = rnd.randint(0, 8)
            prev_trades = [
                _t("X", rnd.randint(90, 110), rnd.randint(1, 10),
                   rnd.randint(0, 1000))
                for _ in range(n_prev)
            ]
            # curr = some subset of prev (retained sticky) + fresh new trades
            keep = rnd.sample(prev_trades, k=rnd.randint(0, len(prev_trades)))
            n_new = rnd.randint(0, 5)
            new_trades = [
                _t("X", rnd.randint(90, 110), rnd.randint(1, 10),
                   rnd.randint(1001, 2000))
                for _ in range(n_new)
            ]
            curr_trades = keep + new_trades
            # Shuffle to verify order-independence
            rnd.shuffle(curr_trades)

            prev = {"X": prev_trades}
            curr = {"X": curr_trades}
            fresh = sticky_to_fresh(curr, prev)

            def key(t: Trade) -> tuple:
                return (t.symbol, t.price, t.quantity,
                        t.buyer, t.seller, t.timestamp)

            prev_keys = {key(t) for t in prev_trades}
            curr_keys = {key(t) for t in curr_trades}
            fresh_keys = {key(t) for t in fresh["X"]}

            # fresh ⊆ curr
            assert fresh_keys.issubset(curr_keys), (
                f"trial {trial}: fresh contains non-curr trades"
            )
            # fresh ∩ prev = ∅
            assert fresh_keys.isdisjoint(prev_keys), (
                f"trial {trial}: fresh contains trades already in prev"
            )
            # prev ∪ fresh ⊇ curr (no curr trade was missed)
            assert curr_keys.issubset(prev_keys | fresh_keys), (
                f"trial {trial}: some curr trade missing from prev∪fresh"
            )
