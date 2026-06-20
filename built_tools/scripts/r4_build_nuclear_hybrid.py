"""Build a nuclear-aggressive R4 combined strategy file."""
from __future__ import annotations
import base64, bz2, textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "strategies" / "r4_nuclear_hybrid_v3.py"

MODULES = {
    "hybrid": ROOT / "strategies" / "r4_vev_hybrid_normal_crash_opt.py",
    "hydrogel": ROOT / "strategies" / "r4_hydrogel_vev_leading_trader.py",
    "deep_itm": ROOT / "strategies" / "r4_deep_itm_parity_alpha.py",
}

HYBRID_REPLACEMENTS = [
    ("INVENTORY_Z = 0.80", "INVENTORY_Z = 0.50"),
    ("PROBE_Z = 1.10", "PROBE_Z = 0.70"),
    ("NORMAL_Z = 1.60", "NORMAL_Z = 1.10"),
    ("AGGRESSIVE_Z = 2.20", "AGGRESSIVE_Z = 1.60"),
    ("INVENTORY_THRESHOLD = 2.20", "INVENTORY_THRESHOLD = 1.40"),
    ("PROBE_THRESHOLD = 3.00", "PROBE_THRESHOLD = 2.00"),
    ("NORMAL_THRESHOLD = 4.50", "NORMAL_THRESHOLD = 3.00"),
    ("ADD_THRESHOLD = 6.25", "ADD_THRESHOLD = 4.00"),
    ("INVENTORY_UNIT = 10", "INVENTORY_UNIT = 35"),
    ("PROBE_UNIT = 20", "PROBE_UNIT = 75"),
    ("NORMAL_UNIT = 50", "NORMAL_UNIT = 160"),
    ("AGGRESSIVE_UNIT = 90", "AGGRESSIVE_UNIT = 250"),
    ("PASSIVE_LEG_CLIP = 30", "PASSIVE_LEG_CLIP = 160"),
    ("BUY_SLEEVE_CLIP = 30", "BUY_SLEEVE_CLIP = 160"),
    ('    "VEV_5200": 80,', '    "VEV_5200": 290,'),
    ('    "VEV_5300": 150,', '    "VEV_5300": 300,'),
    ('    "VEV_5400": 90,', '    "VEV_5400": 290,'),
    ("CRASH_SHORT_CLIP = 12", "CRASH_SHORT_CLIP = 35"),
    ("CRASH_DEEP_SHORT_CLIP = 45", "CRASH_DEEP_SHORT_CLIP = 90"),
    ("CRASH_PANIC_SHORT_CLIP = 70", "CRASH_PANIC_SHORT_CLIP = 140"),
    ('    "VELVETFRUIT_EXTRACT": -120,', '    "VELVETFRUIT_EXTRACT": -200,'),
    ('    "VEV_5000": -90,', '    "VEV_5000": -280,'),
    ('    "VEV_5100": -120,', '    "VEV_5100": -290,'),
    ('    "VEV_5200": -80,', '    "VEV_5200": -290,'),
    ('    "VEV_5300": -80,', '    "VEV_5300": -290,'),
    # CRASH_SHORT_CAPS VEV_5400 -> add VEV_5500
    ('    "VEV_5400": -40,', '    "VEV_5400": -120,\n    "VEV_5500": -80,'),
    ('    "VEV_5000": -220,', '    "VEV_5000": -300,'),
    ('    "VEV_5100": -260,', '    "VEV_5100": -300,'),
    ('    "VEV_5200": -240,', '    "VEV_5200": -300,'),
    ('    "VEV_5300": -240,', '    "VEV_5300": -300,'),
    # CRASH_DEEP_SHORT_CAPS VEV_5400 -> add VEV_5500
    ('    "VEV_5400": -45,', '    "VEV_5400": -120,\n    "VEV_5500": -120,'),
    # CRASH_PANIC_SHORT_CAPS VEV_5400 -> add VEV_5500
    ('    "VEV_5400": -55,', '    "VEV_5400": -130,\n    "VEV_5500": -160,'),
    ("SHORT_MR_CAP = -14", "SHORT_MR_CAP = -50"),
    ("SHORT_MR_CLIP = 2", "SHORT_MR_CLIP = 10"),
]

HYDROGEL_REPLACEMENTS = [
    ("PROBE_TARGET = 60", "PROBE_TARGET = 150"),
    ("NORMAL_TARGET = 120", "NORMAL_TARGET = 200"),
    ("STRONG_TARGET = 180", "STRONG_TARGET = 200"),
    ("MAX_ORDER_SIZE = 35", "MAX_ORDER_SIZE = 75"),
    ("FLATTEN_ORDER_SIZE = 80", "FLATTEN_ORDER_SIZE = 100"),
    ("MM_BASE_ORDER_SIZE = 24", "MM_BASE_ORDER_SIZE = 50"),
    ("MM_PROBE_LEAN_SIZE = 28", "MM_PROBE_LEAN_SIZE = 55"),
    ("MM_NORMAL_LEAN_SIZE = 34", "MM_NORMAL_LEAN_SIZE = 65"),
    ("MM_STRONG_LEAN_SIZE = 40", "MM_STRONG_LEAN_SIZE = 75"),
    ("MM_PROBE_FADE_SIZE = 18", "MM_PROBE_FADE_SIZE = 40"),
    ("MM_NORMAL_FADE_SIZE = 14", "MM_NORMAL_FADE_SIZE = 32"),
    ("MM_STRONG_FADE_SIZE = 8", "MM_STRONG_FADE_SIZE = 20"),
    ("MICRO_THRESHOLD = 0.10", "MICRO_THRESHOLD = 0.05"),
    ("OBI_THRESHOLD = 0.08", "OBI_THRESHOLD = 0.04"),
    ("SHOCK_THRESHOLD = 0.25", "SHOCK_THRESHOLD = 0.15"),
    ("PRICE_Z_THRESHOLD = 0.35", "PRICE_Z_THRESHOLD = 0.20"),
    ("HYDRO_DIFF_TICK_THRESHOLD = 0.75", "HYDRO_DIFF_TICK_THRESHOLD = 0.50"),
    ("GKW_CONTEXT_Z = 0.95", "GKW_CONTEXT_Z = 0.70"),
    ("GKW_PRESSURE_THRESHOLD = 0.05", "GKW_PRESSURE_THRESHOLD = 0.03"),
]

DEEP_ITM_REPLACEMENTS = [
    ("GAP_ENTRY_Z = 2.0", "GAP_ENTRY_Z = 1.4"),
    ("GAP_EXIT_Z = 0.45", "GAP_EXIT_Z = 0.30"),
    ("GAP_STOP_Z = 3.8", "GAP_STOP_Z = 4.5"),
    ('    "VEV_4000": 48,', '    "VEV_4000": 180,'),
    ('    "VEV_4500": 36,', '    "VEV_4500": 150,'),
    ('    "VEV_4000": 32,', '    "VEV_4000": 130,'),
    ('    "VEV_4500": 24,', '    "VEV_4500": 100,'),
    ('    "VEV_4000": 18,', '    "VEV_4000": 80,'),
    ('    "VEV_4500": 14,', '    "VEV_4500": 70,'),
    ("TAKE_CLIP = 8", "TAKE_CLIP = 30"),
    ("PASSIVE_CLIP = 18", "PASSIVE_CLIP = 55"),
    ("HEDGE_CLIP = 36", "HEDGE_CLIP = 100"),
]


def _apply_replacements(raw: str, replacements: list[tuple[str, str]]) -> str:
    for old, new in replacements:
        if old not in raw:
            raise ValueError(f"Replacement target not found: {old!r}")
        raw = raw.replace(old, new, 1)
    return raw


def _payload(path: Path, replacements: list[tuple[str, str]]) -> str:
    raw = path.read_text(encoding="utf-8")
    modified = _apply_replacements(raw, replacements)
    encoded = base64.b85encode(bz2.compress(modified.encode("utf-8"), compresslevel=9)).decode("ascii")
    return "\n".join(f'    b"{chunk}"' for chunk in textwrap.wrap(encoded, width=88))


def _render() -> str:
    template = '''"""Nuclear-aggressive R4 hybrid.
Generated by ``scripts/r4_build_nuclear_hybrid.py``. Do not edit manually.
"""
from __future__ import annotations
import base64, bz2, json, math
try:
    from datamodel import Order, OrderDepth, Symbol, TradingState
except ImportError:
    from src.core.models import Order, OrderDepth, TradingState
    Symbol = str

def _load_embedded_module(payload: bytes) -> dict[str, object]:
    namespace: dict[str, object] = {}
    source = bz2.decompress(base64.b85decode(payload)).decode("utf-8")
    exec(compile(source, "<embedded-r4-strategy>", "exec"), namespace)
    return namespace

_HYBRID_PAYLOAD = (
@@HYBRID_PAYLOAD@@
)
_HYDROGEL_520066_PAYLOAD = (
@@HYDROGEL_PAYLOAD@@
)
_DEEP_ITM_PAYLOAD = (
@@DEEP_ITM_PAYLOAD@@
)

HybridTrader = _load_embedded_module(_HYBRID_PAYLOAD)["Trader"]
Hydrogel520066Trader = _load_embedded_module(_HYDROGEL_520066_PAYLOAD)["Trader"]
DeepItmTrader = _load_embedded_module(_DEEP_ITM_PAYLOAD)["Trader"]

VELVET = "VELVETFRUIT_EXTRACT"
HYDROGEL = "HYDROGEL_PACK"

HYBRID_PRODUCTS: frozenset[str] = frozenset(
    {VELVET, "VEV_5000", "VEV_5100", "VEV_5200", "VEV_5300", "VEV_5400", "VEV_5500"}
)
HYDROGEL_PRODUCTS: frozenset[str] = frozenset({HYDROGEL})
DEEP_ITM_PRODUCTS: frozenset[str] = frozenset({"VEV_4000", "VEV_4500"})

POSITION_LIMITS: dict[str, int] = {
    VELVET: 200, HYDROGEL: 200,
    "VEV_4000": 300, "VEV_4500": 300,
    "VEV_5000": 300, "VEV_5100": 300, "VEV_5200": 300,
    "VEV_5300": 300, "VEV_5400": 300, "VEV_5500": 300,
}

COUNTERPARTY_VELVET_BULL_VETO_HOLD = 7
COUNTERPARTY_VELVET_FOLLOW_QTY = 150
COUNTERPARTY_VELVET_FOLLOW_MAX_POSITION = 200
COUNTERPARTY_OTM_PRODUCTS: frozenset[str] = frozenset(
    {"VEV_5300", "VEV_5400", "VEV_5500", "VEV_6000", "VEV_6500"}
)
COUNTERPARTY_MAX_SPREAD: dict[str, float] = {
    VELVET: 8.0, "VEV_5300": 8.0, "VEV_5400": 8.0,
    "VEV_5500": 12.0, "VEV_6000": 16.0, "VEV_6500": 16.0,
}

def _load_state(raw: str) -> dict[str, str]:
    empty = {"hybrid": "", "hydrogel": "", "deep_itm": "", "counterparty": "", "nuclear": ""}
    if not raw:
        return empty
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return empty
    if not isinstance(parsed, dict):
        return empty
    return {
        "hybrid": str(parsed.get("hybrid", "")),
        "hydrogel": str(parsed.get("hydrogel", "")),
        "deep_itm": str(parsed.get("deep_itm", "")),
        "counterparty": str(parsed.get("counterparty", "")),
        "nuclear": str(parsed.get("nuclear", "")),
    }

def _dump_state(state: dict[str, str]) -> str:
    return json.dumps(
        {
            "hybrid": state.get("hybrid", ""),
            "hydrogel": state.get("hydrogel", ""),
            "deep_itm": state.get("deep_itm", ""),
            "counterparty": state.get("counterparty", ""),
            "nuclear": state.get("nuclear", ""),
        },
        separators=(",", ":"),
    )

def _state_with_trader_data(state: TradingState, trader_data: str) -> TradingState:
    return TradingState(
        trader_data,
        state.timestamp,
        getattr(state, "listings", {}),
        state.order_depths,
        getattr(state, "own_trades", {}),
        state.market_trades,
        state.position,
        getattr(state, "observations", None),
    )

def _load_counterparty_state(raw: str) -> dict[str, object]:
    empty: dict[str, object] = {
        "prev_keys": [],
        "last_ts": -1,
        "velvet_bull_qty": 0,
        "velvet_bull_age": COUNTERPARTY_VELVET_BULL_VETO_HOLD + 1,
        "otm_sell_qty": {},
    }
    if not raw:
        return empty
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return empty
    if not isinstance(parsed, dict):
        return empty
    out = dict(empty)
    prev_keys = parsed.get("prev_keys", [])
    if isinstance(prev_keys, list):
        out["prev_keys"] = [str(key) for key in prev_keys[-500:]]
    for key in ("last_ts", "velvet_bull_qty", "velvet_bull_age"):
        try:
            out[key] = int(parsed.get(key, out[key]))
        except (TypeError, ValueError):
            pass
    otm_sell_qty = parsed.get("otm_sell_qty", {})
    if isinstance(otm_sell_qty, dict):
        cleaned: dict[str, int] = {}
        for product, qty in otm_sell_qty.items():
            product_s = str(product)
            if product_s not in COUNTERPARTY_OTM_PRODUCTS:
                continue
            try:
                qty_i = int(qty)
            except (TypeError, ValueError):
                continue
            if qty_i != 0:
                cleaned[product_s] = qty_i
        out["otm_sell_qty"] = cleaned
    return out

def _dump_counterparty_state(state: dict[str, object]) -> str:
    return json.dumps(
        {
            "prev_keys": [str(key) for key in list(state.get("prev_keys", []))[-500:]],
            "last_ts": int(state.get("last_ts", -1) or -1),
            "velvet_bull_qty": int(state.get("velvet_bull_qty", 0) or 0),
            "velvet_bull_age": int(
                state.get("velvet_bull_age", COUNTERPARTY_VELVET_BULL_VETO_HOLD + 1)
                or 0
            ),
            "otm_sell_qty": {
                str(product): int(qty)
                for product, qty in dict(state.get("otm_sell_qty", {})).items()
                if int(qty) != 0
            },
        },
        separators=(",", ":"),
    )

def _best_bid_ask(depth):
    if depth is None:
        return None, None
    bid = max(depth.buy_orders) if depth.buy_orders else None
    ask = min(depth.sell_orders) if depth.sell_orders else None
    return bid, ask

def _quote(depth):
    bid, ask = _best_bid_ask(depth)
    if depth is None or bid is None or ask is None or ask < bid:
        return None
    bid_depth = abs(int(depth.buy_orders.get(bid, 0)))
    ask_depth = abs(int(depth.sell_orders.get(ask, 0)))
    if bid_depth + ask_depth <= 0:
        return None
    return {
        "bid": float(bid), "ask": float(ask),
        "mid": (float(bid) + float(ask)) / 2.0,
        "spread": float(ask - bid),
        "bid_depth": float(bid_depth), "ask_depth": float(ask_depth),
    }

def _quote_ok(product, quote):
    if quote is None:
        return False
    if quote["bid_depth"] <= 0 or quote["ask_depth"] <= 0:
        return False
    max_spread = COUNTERPARTY_MAX_SPREAD.get(product, 8.0)
    if quote["spread"] > max_spread:
        return False
    if quote["mid"] > 0 and quote["spread"] / quote["mid"] > 0.45:
        return False
    return True

def _trade_key(symbol, trade):
    return "|".join(
        str(value)
        for value in (
            symbol,
            getattr(trade, "price", ""),
            getattr(trade, "quantity", ""),
            getattr(trade, "buyer", ""),
            getattr(trade, "seller", ""),
            getattr(trade, "timestamp", ""),
        )
    )

def _clamp_order(order, position, pending):
    limit = POSITION_LIMITS.get(order.symbol, 0)
    if limit <= 0 or order.quantity == 0:
        return None
    projected = int(position.get(order.symbol, 0)) + pending.get(order.symbol, 0)
    if order.quantity > 0:
        qty = min(int(order.quantity), max(0, limit - projected))
    else:
        qty = -min(-int(order.quantity), max(0, projected + limit))
    if qty == 0:
        return None
    pending[order.symbol] = pending.get(order.symbol, 0) + qty
    return Order(order.symbol, int(order.price), int(qty))

def _merge_orders(combined, pending, position, child_orders, owned_products):
    for symbol, orders in child_orders.items():
        if str(symbol) not in owned_products:
            continue
        for order in orders:
            clamped = _clamp_order(order, position, pending)
            if clamped is not None:
                combined.setdefault(clamped.symbol, []).append(clamped)

def _counterparty_trade_signals(state, cp_state, quotes):
    timestamp = int(getattr(state, "timestamp", 0))
    last_ts = int(cp_state.get("last_ts", -1) or -1)
    if last_ts >= 0 and timestamp < last_ts:
        cp_state["prev_keys"] = []
        cp_state["velvet_bull_qty"] = 0
        cp_state["velvet_bull_age"] = COUNTERPARTY_VELVET_BULL_VETO_HOLD + 1
        cp_state["otm_sell_qty"] = {}
    cp_state["last_ts"] = timestamp

    current_keys = set()
    previous_keys = set(str(key) for key in list(cp_state.get("prev_keys", [])))
    signals = {"velvet_bull_qty": 0, "otm_sell_qty": {}}
    otm_sell_qty = {}

    for symbol, trades in (state.market_trades or {}).items():
        symbol_s = str(symbol)
        quote = quotes.get(symbol_s)
        for trade in trades:
            key = _trade_key(symbol_s, trade)
            current_keys.add(key)
            if key in previous_keys or not _quote_ok(symbol_s, quote):
                continue
            assert quote is not None
            try:
                price = float(getattr(trade, "price"))
                qty = abs(int(getattr(trade, "quantity")))
            except (TypeError, ValueError):
                continue
            if qty <= 0 or not math.isfinite(price):
                continue
            buyer = str(getattr(trade, "buyer", "") or "")
            seller = str(getattr(trade, "seller", "") or "")
            if price > quote["mid"]:
                taker = buyer
                maker = seller
                side = 1
            elif price < quote["mid"]:
                taker = seller
                maker = buyer
                side = -1
            else:
                continue

            if symbol_s == VELVET:
                if side > 0 and (taker == "Mark 67" or maker in {"Mark 49", "Mark 22"}):
                    signals["velvet_bull_qty"] = int(signals["velvet_bull_qty"]) + qty
            elif (
                side < 0
                and taker == "Mark 22"
                and symbol_s in {"VEV_5300", "VEV_5400", "VEV_5500", "VEV_6000", "VEV_6500"}
            ):
                product = "VEV_5500" if symbol_s in {"VEV_6000", "VEV_6500"} else symbol_s
                otm_sell_qty[product] = otm_sell_qty.get(product, 0) + qty

    signals["otm_sell_qty"] = otm_sell_qty
    cp_state["prev_keys"] = sorted(current_keys)[-500:]
    return signals, cp_state

def _apply_counterparty_overlay(combined, pending, position, state, raw_cp_state):
    cp_state = _load_counterparty_state(raw_cp_state)
    quotes = {
        product: _quote(state.order_depths.get(product))
        for product in (
            VELVET, "VEV_5300", "VEV_5400", "VEV_5500", "VEV_6000", "VEV_6500"
        )
    }
    signals, cp_state = _counterparty_trade_signals(state, cp_state, quotes)

    velvet_signal_qty = int(signals.get("velvet_bull_qty", 0) or 0)
    if velvet_signal_qty > 0:
        cp_state["velvet_bull_qty"] = velvet_signal_qty
        cp_state["velvet_bull_age"] = 0
    else:
        velvet_bull_age = int(
            cp_state.get("velvet_bull_age", COUNTERPARTY_VELVET_BULL_VETO_HOLD + 1)
            or 0
        ) + 1
        cp_state["velvet_bull_age"] = velvet_bull_age
        if velvet_bull_age > COUNTERPARTY_VELVET_BULL_VETO_HOLD:
            cp_state["velvet_bull_qty"] = 0

    cp_state["otm_sell_qty"] = {
        str(product): int(qty)
        for product, qty in dict(signals.get("otm_sell_qty", {})).items()
        if int(qty) != 0
    }

    if int(cp_state.get("velvet_bull_qty", 0) or 0) > 0 and pending.get(VELVET, 0) < 0:
        kept_orders = []
        removed_qty = 0
        for order in combined.get(VELVET, []):
            if int(order.quantity) < 0:
                removed_qty += int(order.quantity)
            else:
                kept_orders.append(order)
        if kept_orders:
            combined[VELVET] = kept_orders
        else:
            combined.pop(VELVET, None)
        pending[VELVET] = pending.get(VELVET, 0) - removed_qty

    velvet_quote = quotes.get(VELVET)
    if (
        velvet_signal_qty > 0
        and pending.get(VELVET, 0) <= 0
        and _quote_ok(VELVET, velvet_quote)
    ):
        assert velvet_quote is not None
        projected = int(position.get(VELVET, 0)) + pending.get(VELVET, 0)
        follow_headroom = max(0, COUNTERPARTY_VELVET_FOLLOW_MAX_POSITION - projected)
        follow_qty = min(
            velvet_signal_qty,
            COUNTERPARTY_VELVET_FOLLOW_QTY,
            follow_headroom,
        )
        if follow_qty > 0:
            order = _clamp_order(
                Order(VELVET, int(velvet_quote["ask"]), int(follow_qty)),
                position,
                pending,
            )
            if order is not None:
                combined.setdefault(VELVET, []).append(order)

    return _dump_counterparty_state(cp_state)

# ===== NUCLEAR OVERLAY: sibling-style HYDROGEL, deep ITM, wings =====
ITM_STRIKES = {"VEV_4000": 4000, "VEV_4500": 4500}
WINGS = ["VEV_6000", "VEV_6500"]

def _nuclear_overlay(combined, pending, position, state, raw_nuclear_state):
    ns = {}
    if raw_nuclear_state:
        try:
            ns = json.loads(raw_nuclear_state)
            if not isinstance(ns, dict):
                ns = {}
        except (TypeError, ValueError):
            ns = {}

    # Persisted state
    vh = ns.get("v", [])
    hh = ns.get("h", [])
    m67 = int(ns.get("m67", 999)) + 1

    v_depth = state.order_depths.get(VELVET)
    h_depth = state.order_depths.get(HYDROGEL)
    v_mid = None
    h_mid = None
    if v_depth and v_depth.buy_orders and v_depth.sell_orders:
        v_mid = (max(v_depth.buy_orders) + min(v_depth.sell_orders)) / 2.0
    if h_depth and h_depth.buy_orders and h_depth.sell_orders:
        h_mid = (max(h_depth.buy_orders) + min(h_depth.sell_orders)) / 2.0

    if v_mid is not None:
        vh.append(float(v_mid))
    if h_mid is not None:
        hh.append(float(h_mid))
    vh = vh[-128:]
    hh = hh[-128:]

    for sym, trades in (state.market_trades or {}).items():
        for t in trades:
            if getattr(t, "buyer", "") == "Mark 67" and sym == VELVET:
                m67 = 0

    # VELVET trend
    vt = 0
    if len(vh) >= 15:
        s = sum(vh[-5:]) / 5.0
        l = sum(vh[-15:]) / 15.0
        vt = 1 if s > l + 0.8 else (-1 if s < l - 0.8 else 0)

    m67_active = m67 <= 15

    # --- HYDROGEL: sibling-style aggressive MR + momentum ---
    if h_depth is not None:
        pos = int(position.get(HYDROGEL, 0))
        bid, ask = _best_bid_ask(h_depth)
        if bid is not None and ask is not None and ask > bid:
            h_sig = 0
            if len(hh) >= 4:
                c1 = hh[-1] - hh[-2]
                c2 = hh[-2] - hh[-3]
                if c1 > 4 and c2 > 4:
                    h_sig = 1
                elif c1 < -4 and c2 < -4:
                    h_sig = -1
                elif c1 > 4 and c2 < 1:
                    h_sig = -1
                elif c1 < -4 and c2 > -1:
                    h_sig = 1

            if h_sig == 1:
                bsz, ssz = 180, 20
            elif h_sig == -1:
                bsz, ssz = 20, 180
            else:
                bsz, ssz = 100, 100

            if pos > 160:
                bsz, ssz = 0, 200
            elif pos < -160:
                bsz, ssz = 200, 0

            bpx = bid + 1
            spx = ask - 1
            if bpx < ask:
                order = _clamp_order(Order(HYDROGEL, int(bpx), bsz), position, pending)
                if order is not None:
                    combined.setdefault(HYDROGEL, []).append(order)
            if spx > bid:
                order = _clamp_order(Order(HYDROGEL, int(spx), -ssz), position, pending)
                if order is not None:
                    combined.setdefault(HYDROGEL, []).append(order)

    # --- Deep ITM: simple intrinsic dislocation ---
    if v_mid is not None:
        for sym, strike in ITM_STRIKES.items():
            depth = state.order_depths.get(sym)
            if depth is None:
                continue
            pos = int(position.get(sym, 0))
            b, a = _best_bid_ask(depth)
            if b is None or a is None:
                continue
            intr = v_mid - strike
            if intr <= 0:
                continue
            if a <= intr - 1:
                order = _clamp_order(Order(sym, int(a), 200), position, pending)
                if order is not None:
                    combined.setdefault(sym, []).append(order)
            if b >= intr + 1:
                order = _clamp_order(Order(sym, int(b), -200), position, pending)
                if order is not None:
                    combined.setdefault(sym, []).append(order)
            bpx = min(int(b) + 1, int(math.floor(intr - 1)))
            spx = max(int(a) - 1, int(math.ceil(intr + 1)))
            if bpx < a and bpx > b:
                order = _clamp_order(Order(sym, bpx, 80), position, pending)
                if order is not None:
                    combined.setdefault(sym, []).append(order)
            if spx > b and spx < a:
                order = _clamp_order(Order(sym, spx, -80), position, pending)
                if order is not None:
                    combined.setdefault(sym, []).append(order)

    # --- Wings: free lottery bids at 0 ---
    for sym in WINGS:
        depth = state.order_depths.get(sym)
        if depth is None:
            continue
        pos = int(position.get(sym, 0))
        if pos < 280:
            order = _clamp_order(Order(sym, 0, 280 - pos), position, pending)
            if order is not None:
                combined.setdefault(sym, []).append(order)

    # --- Middle strikes: ride VELVET ---
    for sym in ("VEV_5000", "VEV_5100", "VEV_5200", "VEV_5300"):
        depth = state.order_depths.get(sym)
        if depth is None:
            continue
        pos = int(position.get(sym, 0))
        b, a = _best_bid_ask(depth)
        if b is None or a is None or a <= b:
            continue
        moneyness = v_mid - int(sym.split("_")[1]) if v_mid is not None else 0
        if m67_active or vt == 1:
            bpx = b + 1
            if bpx < a:
                order = _clamp_order(Order(sym, bpx, 80), position, pending)
                if order is not None:
                    combined.setdefault(sym, []).append(order)
            if pos > 150:
                spx = a - 1
                if spx > b:
                    order = _clamp_order(Order(sym, spx, -(pos - 100)), position, pending)
                    if order is not None:
                        combined.setdefault(sym, []).append(order)
        elif vt == -1:
            if pos > 0:
                spx = a - 1
                if spx > b:
                    order = _clamp_order(Order(sym, spx, -pos), position, pending)
                    if order is not None:
                        combined.setdefault(sym, []).append(order)
        else:
            bpx = b + 1
            spx = a - 1
            if bpx < a:
                order = _clamp_order(Order(sym, bpx, 25), position, pending)
                if order is not None:
                    combined.setdefault(sym, []).append(order)
            if spx > b:
                order = _clamp_order(Order(sym, spx, -25), position, pending)
                if order is not None:
                    combined.setdefault(sym, []).append(order)

    next_ns = {"v": vh, "h": hh, "m67": m67}
    return json.dumps(next_ns, separators=(",", ":"))

class Trader:
    def __init__(self):
        self._hybrid = HybridTrader()
        self._hydrogel = Hydrogel520066Trader()
        self._deep_itm = DeepItmTrader()

    def run(self, state):
        model = _load_state(state.traderData)
        combined = {}
        pending = {}

        # Nuclear overlay runs FIRST so it gets priority on HYDROGEL and deep ITM
        nuclear_data = _nuclear_overlay(combined, pending, state.position, state, model.get("nuclear", ""))

        hybrid_orders, _, hybrid_data = self._hybrid.run(
            _state_with_trader_data(state, model["hybrid"])
        )
        _merge_orders(combined, pending, state.position, hybrid_orders, HYBRID_PRODUCTS)

        hydrogel_orders, _, hydrogel_data = self._hydrogel.run(
            _state_with_trader_data(state, model["hydrogel"])
        )
        _merge_orders(combined, pending, state.position, hydrogel_orders, HYDROGEL_PRODUCTS)

        deep_orders, _, deep_data = self._deep_itm.run(
            _state_with_trader_data(state, model["deep_itm"])
        )
        _merge_orders(combined, pending, state.position, deep_orders, DEEP_ITM_PRODUCTS)

        counterparty_data = _apply_counterparty_overlay(
            combined,
            pending,
            state.position,
            state,
            model["counterparty"],
        )

        next_state = {
            "hybrid": hybrid_data,
            "hydrogel": hydrogel_data,
            "deep_itm": deep_data,
            "counterparty": counterparty_data,
            "nuclear": nuclear_data,
        }
        return combined, 0, _dump_state(next_state)
'''
    return (
        template.replace("@@HYBRID_PAYLOAD@@", _payload(MODULES["hybrid"], HYBRID_REPLACEMENTS))
        .replace("@@HYDROGEL_PAYLOAD@@", _payload(MODULES["hydrogel"], HYDROGEL_REPLACEMENTS))
        .replace("@@DEEP_ITM_PAYLOAD@@", _payload(MODULES["deep_itm"], DEEP_ITM_REPLACEMENTS))
    )

def main() -> None:
    OUT.write_text(_render(), encoding="utf-8")
    print(OUT)

if __name__ == "__main__":
    main()
