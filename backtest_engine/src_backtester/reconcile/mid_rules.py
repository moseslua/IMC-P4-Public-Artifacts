"""Portal-equivalent mid-price rule.

Matches the rule the portal uses to populate `activitiesLog.mid_price`:
- Both sides present -> (best_bid + best_ask) / 2.0
- Bid-only           -> best_bid (as float)
- Ask-only           -> best_ask (as float)
- Empty              -> None

Our former engine._compute_mid returned None on any one-sided book, which
diverged from the portal on those ticks and drifted PnL. This module is
the single source of truth for mid-price across engine + reconcile.
"""

from __future__ import annotations

from src.core.models import OrderDepth


def portal_mid(od: OrderDepth | None) -> float | None:
    """Return the portal's activitiesLog mid_price for this book."""
    if od is None:
        return None
    best_bid = max(od.buy_orders.keys()) if od.buy_orders else None
    best_ask = min(od.sell_orders.keys()) if od.sell_orders else None
    if best_bid is not None and best_ask is not None:
        return (best_bid + best_ask) / 2.0
    if best_bid is not None:
        return float(best_bid)
    if best_ask is not None:
        return float(best_ask)
    return None
