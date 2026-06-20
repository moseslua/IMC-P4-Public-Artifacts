"""Trade-stream normalization primitives.

Two pure transforms that both operate on the per-tick trade streams
Prosperity gives us — consumed by the canonical Logger (sticky-to-fresh
diff, §C) and by the reconciliation harness / strategy-replay extractor
(SUBMISSION-to-BOT_AGGRESSOR synthesis, §B).

Rationale: IMC's portal delivers `state.market_trades` with "latest trade
per product, carried forward until replaced" semantics (empirically verified
on sub 282720: 46 of 50 consecutive ticks had identical state[5]). And the
portal's `tradeHistory` tags trades against us with `buyer == "SUBMISSION"`
or `seller == "SUBMISSION"`, which erases the aggressor flow from the
perspective of a new variant simulated against the same book. Both are fixed
at the boundary, not in strategy code.

See `docs/backtester-refresh-plan.md` for the full analysis.
"""

from __future__ import annotations

from src.core.models import Trade


BOT_AGGRESSOR = "BOT_AGGRESSOR"


def synthesize_aggressor_trades(history: list[dict]) -> list[dict]:
    """Promote SUBMISSION-involving rows in `tradeHistory` to synthetic aggressors.

    Three cases in the input (each row is a `tradeHistory` dict with at
    minimum `buyer`, `seller`, `price`, `quantity`, `timestamp`, `symbol`):

        - `buyer == "SUBMISSION"` — the bot was the *seller* aggressor;
          we (buyer) were passive. Emit with `buyer = ""`,
          `seller = "BOT_AGGRESSOR"`, preserving price / qty / ts / symbol.
        - `seller == "SUBMISSION"` — the bot was the *buyer* aggressor;
          we (seller) were passive. Emit with `buyer = "BOT_AGGRESSOR"`,
          `seller = ""`.
        - Both SUBMISSION — self-trade, not a real exchange event. Drop.
        - Neither SUBMISSION — bot-bot trade. Pass through unchanged.

    The input list is never mutated; a new list of fresh dicts is returned.

    Why: a new variant simulated against the extracted tradeHistory needs
    to *see* the aggressor flow that was intercepted by the shipped run,
    or its interception-dependent alpha is systematically under-reported
    (Mechanism B in `docs/backtester-refresh-plan.md`). The synthesis gives
    additive-counterfactual replay a trustworthy trade stream. Subtractive
    counterfactuals ("what if we quoted less?") remain unreliable because
    bot re-routing isn't simulated.
    """
    out: list[dict] = []
    for row in history:
        buyer = str(row.get("buyer", "") or "")
        seller = str(row.get("seller", "") or "")
        if buyer == "SUBMISSION" and seller == "SUBMISSION":
            continue
        if buyer == "SUBMISSION":
            new_row = dict(row)
            new_row["buyer"] = ""
            new_row["seller"] = BOT_AGGRESSOR
            out.append(new_row)
            continue
        if seller == "SUBMISSION":
            new_row = dict(row)
            new_row["buyer"] = BOT_AGGRESSOR
            new_row["seller"] = ""
            out.append(new_row)
            continue
        out.append(dict(row))
    return out


def sticky_to_fresh(
    curr: dict[str, list[Trade]] | None,
    prev: dict[str, list[Trade]] | None,
) -> dict[str, list[Trade]]:
    """Return only trades in `curr` not present in `prev`.

    Trade identity is the 6-tuple `(symbol, price, quantity, buyer, seller,
    timestamp)`. `prev=None` is treated as empty (first-tick semantics — all
    of `curr` is fresh). Symbols present only in `prev` do not appear in the
    result.

    Motivation: portal's `state.market_trades` is sticky-per-product (keeps
    the last trade around across many ticks until replaced). A Logger that
    diffs each tick against the prior snapshot recovers per-tick-fresh
    semantics — useful both for strategy flow logic (Level B) and for
    reconstructing an honest state[5] in the downloaded log (Level A).
    """
    prev_map: dict[str, set[tuple]] = {}
    if prev:
        for sym, trades in prev.items():
            prev_map[sym] = {_trade_key(t) for t in trades}

    fresh: dict[str, list[Trade]] = {}
    if not curr:
        return fresh
    for sym, trades in curr.items():
        prev_keys = prev_map.get(sym, set())
        fresh[sym] = [t for t in trades if _trade_key(t) not in prev_keys]
    return fresh


def _trade_key(t: Trade) -> tuple:
    return (t.symbol, t.price, t.quantity, t.buyer, t.seller, t.timestamp)
