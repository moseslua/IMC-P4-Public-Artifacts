"""Unit tests for `synthesize_aggressor_trades`."""

from src.backtester.trade_xform import synthesize_aggressor_trades


def _row(buyer: str, seller: str, price: int = 100, qty: int = 5,
         ts: int = 0, symbol: str = "OSM") -> dict:
    return {
        "buyer": buyer,
        "seller": seller,
        "price": price,
        "quantity": qty,
        "timestamp": ts,
        "symbol": symbol,
    }


class TestSynthesizeAggressorTrades:
    def test_bot_as_buyer_becomes_bot_aggressor_seller(self):
        """buyer=SUBMISSION → buyer='', seller='BOT_AGGRESSOR'."""
        inp = [_row(buyer="SUBMISSION", seller="bot42", price=100, qty=5)]
        out = synthesize_aggressor_trades(inp)
        assert len(out) == 1
        assert out[0]["buyer"] == ""
        assert out[0]["seller"] == "BOT_AGGRESSOR"
        assert out[0]["price"] == 100
        assert out[0]["quantity"] == 5

    def test_bot_as_seller_becomes_bot_aggressor_buyer(self):
        """seller=SUBMISSION → buyer='BOT_AGGRESSOR', seller=''."""
        inp = [_row(buyer="bot7", seller="SUBMISSION", price=100, qty=5)]
        out = synthesize_aggressor_trades(inp)
        assert len(out) == 1
        assert out[0]["buyer"] == "BOT_AGGRESSOR"
        assert out[0]["seller"] == ""

    def test_bot_bot_passes_through(self):
        """Neither SUBMISSION → unchanged."""
        inp = [_row(buyer="botA", seller="botB", price=101, qty=3)]
        out = synthesize_aggressor_trades(inp)
        assert len(out) == 1
        assert out[0]["buyer"] == "botA"
        assert out[0]["seller"] == "botB"
        assert out[0]["price"] == 101

    def test_both_submission_dropped(self):
        """SUBMISSION/SUBMISSION self-trade → removed."""
        inp = [_row(buyer="SUBMISSION", seller="SUBMISSION")]
        out = synthesize_aggressor_trades(inp)
        assert out == []

    def test_input_not_mutated(self):
        """Returned rows are copies; input list and dicts are unchanged."""
        original = _row(buyer="SUBMISSION", seller="bot42")
        snapshot = dict(original)
        inp = [original]
        synthesize_aggressor_trades(inp)
        assert original == snapshot, "input dict mutated"
        assert inp == [snapshot], "input list mutated"

    def test_missing_buyer_seller_treated_as_bot_bot(self):
        """Empty/missing buyer and seller → passes through (bot-bot)."""
        inp = [_row(buyer="", seller="")]
        out = synthesize_aggressor_trades(inp)
        assert len(out) == 1
        assert out[0]["buyer"] == ""
        assert out[0]["seller"] == ""

    def test_mixed_batch_preserves_order(self):
        """Order is preserved across the four cases; dropped rows don't shift."""
        inp = [
            _row(buyer="botA", seller="botB", ts=0),          # bot-bot
            _row(buyer="SUBMISSION", seller="bot42", ts=1),   # bot-seller
            _row(buyer="SUBMISSION", seller="SUBMISSION", ts=2),  # drop
            _row(buyer="bot7", seller="SUBMISSION", ts=3),    # bot-buyer
        ]
        out = synthesize_aggressor_trades(inp)
        assert [r["timestamp"] for r in out] == [0, 1, 3]
        assert out[1]["seller"] == "BOT_AGGRESSOR"
        assert out[2]["buyer"] == "BOT_AGGRESSOR"

    def test_preserves_price_qty_ts_symbol(self):
        """Non-buyer/seller fields are preserved verbatim."""
        inp = [_row(buyer="SUBMISSION", seller="bot", price=12345,
                    qty=7, ts=99900, symbol="PEPPER")]
        out = synthesize_aggressor_trades(inp)
        assert out[0]["price"] == 12345
        assert out[0]["quantity"] == 7
        assert out[0]["timestamp"] == 99900
        assert out[0]["symbol"] == "PEPPER"

    def test_empty_input(self):
        assert synthesize_aggressor_trades([]) == []

    def test_extra_keys_preserved(self):
        """Unknown keys in the input row pass through (tradeHistory schema
        evolution tolerance)."""
        inp = [{"buyer": "SUBMISSION", "seller": "bot", "price": 100,
                "quantity": 1, "timestamp": 0, "symbol": "X",
                "currency": "SEASHELLS", "extra": "foo"}]
        out = synthesize_aggressor_trades(inp)
        assert out[0]["currency"] == "SEASHELLS"
        assert out[0]["extra"] == "foo"
