"""Generate Round 3 V8 feature-probe strategy variants.

Each generated file is standalone and portal-shaped: it contains the full V8
action schedule plus one or more overlay probes for suspected fill-model or
arb-mechanic gaps.

This is legacy exploratory tooling. It writes executable strategy code and is
therefore disabled by default; prefer the offline candidate-spec pipeline unless
you intentionally need to reproduce the old probe set.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "strategies" / "r3_portal_slice_v8.py"
OUT_DIR = ROOT / "strategies" / "r3_feature_probes"

FEATURES: dict[str, str] = {
    "f1": "zero-price VEV_6000/6500 collector",
    "f2": "BBO queue-priority passive probe",
    "f3": "same-tick split inside-spread probe",
    "f4": "deep-ITM VEV_4000/4500 parity mirror",
    "f5": "5200/5300 rich vs 5400 cheap smile probe",
}


def _feature_block(enabled: tuple[str, ...]) -> str:
    return f'''
# ---------------------------------------------------------------------------
# Generated feature-probe overlay
# ---------------------------------------------------------------------------

import math as _feature_math

FEATURE_FLAGS = frozenset({enabled!r})
FEATURE_DESCRIPTIONS = {FEATURES!r}

POSITION_LIMITS.setdefault("VEV_6000", 300)
POSITION_LIMITS.setdefault("VEV_6500", 300)

_FEATURE_QUEUE_PRODUCTS = (
    "VEV_4000",
    "VEV_4500",
    "VEV_5000",
    "VEV_5100",
    "VEV_5200",
    "VEV_5300",
    "VEV_5400",
    "VEV_5500",
)
_FEATURE_SPLIT_PRODUCTS = ("VEV_5000", "VEV_5100", "VEV_5200", "VEV_5300", "VEV_5400")
_FEATURE_DEEP_ITM = {{"VEV_4000": (4000, 6, 10), "VEV_4500": (4500, 5, 8)}}


def _feature_best_bid_ask(depth: OrderDepth | None) -> tuple[int | None, int | None]:
    if depth is None:
        return None, None
    bid = max(depth.buy_orders) if depth.buy_orders else None
    ask = min(depth.sell_orders) if depth.sell_orders else None
    return bid, ask


def _feature_mid(depth: OrderDepth | None) -> float | None:
    bid, ask = _feature_best_bid_ask(depth)
    if bid is None or ask is None:
        return None
    return (bid + ask) / 2.0


def _feature_add(
    state: TradingState,
    orders: dict[Symbol, list[Order]],
    pending: dict[str, int],
    symbol: str,
    price: int,
    qty: int,
) -> None:
    _add_order(
        orders,
        pending,
        symbol=symbol,
        price=int(price),
        desired_qty=int(qty),
        position=int(state.position.get(symbol, 0)),
    )


def _feature_quote_bbo_queue(
    state: TradingState,
    orders: dict[Symbol, list[Order]],
    pending: dict[str, int],
    symbol: str,
    qty: int = 6,
) -> None:
    depth = state.order_depths.get(symbol)
    bid, ask = _feature_best_bid_ask(depth)
    if bid is not None:
        _feature_add(state, orders, pending, symbol, bid, qty)
    if ask is not None:
        _feature_add(state, orders, pending, symbol, ask, -qty)


def _feature_quote_inside_split(
    state: TradingState,
    orders: dict[Symbol, list[Order]],
    pending: dict[str, int],
    symbol: str,
) -> None:
    depth = state.order_depths.get(symbol)
    bid, ask = _feature_best_bid_ask(depth)
    if bid is None or ask is None or ask - bid <= 1:
        return
    buy_px = bid + 1
    sell_px = ask - 1
    for qty in (2, 1):
        _feature_add(state, orders, pending, symbol, buy_px, qty)
    for qty in (2, 1):
        _feature_add(state, orders, pending, symbol, sell_px, -qty)


def _feature_quote_deep_itm_parity(
    state: TradingState,
    orders: dict[Symbol, list[Order]],
    pending: dict[str, int],
) -> None:
    vex_mid = _feature_mid(state.order_depths.get("VELVETFRUIT_EXTRACT"))
    if vex_mid is None:
        return
    for symbol, (strike, edge, qty) in _FEATURE_DEEP_ITM.items():
        depth = state.order_depths.get(symbol)
        bid, ask = _feature_best_bid_ask(depth)
        if bid is None or ask is None or ask - bid <= 1:
            continue
        fair = vex_mid - strike
        buy_px = min(bid + 1, int(_feature_math.floor(fair - edge)))
        sell_px = max(ask - 1, int(_feature_math.ceil(fair + edge)))
        if bid < buy_px < ask:
            _feature_add(state, orders, pending, symbol, buy_px, qty)
        if bid < sell_px < ask:
            _feature_add(state, orders, pending, symbol, sell_px, -qty)


def _feature_quote_smile_probe(
    state: TradingState,
    orders: dict[Symbol, list[Order]],
    pending: dict[str, int],
) -> None:
    mids = {{
        symbol: _feature_mid(state.order_depths.get(symbol))
        for symbol in ("VEV_5100", "VEV_5200", "VEV_5300", "VEV_5400", "VEV_5500")
    }}

    def sell_inside(symbol: str, qty: int = 4) -> None:
        bid, ask = _feature_best_bid_ask(state.order_depths.get(symbol))
        if bid is not None and ask is not None and bid < ask - 1:
            _feature_add(state, orders, pending, symbol, ask - 1, -qty)

    def buy_inside(symbol: str, qty: int = 4) -> None:
        bid, ask = _feature_best_bid_ask(state.order_depths.get(symbol))
        if bid is not None and ask is not None and bid + 1 < ask:
            _feature_add(state, orders, pending, symbol, bid + 1, qty)

    if all(mids[s] is not None for s in ("VEV_5100", "VEV_5200", "VEV_5300")):
        assert mids["VEV_5100"] is not None
        assert mids["VEV_5200"] is not None
        assert mids["VEV_5300"] is not None
        if mids["VEV_5200"] > (mids["VEV_5100"] + mids["VEV_5300"]) / 2.0 + 1.0:
            sell_inside("VEV_5200")
    if all(mids[s] is not None for s in ("VEV_5200", "VEV_5300", "VEV_5400")):
        assert mids["VEV_5200"] is not None
        assert mids["VEV_5300"] is not None
        assert mids["VEV_5400"] is not None
        if mids["VEV_5300"] > (mids["VEV_5200"] + mids["VEV_5400"]) / 2.0 + 1.0:
            sell_inside("VEV_5300")
    if all(mids[s] is not None for s in ("VEV_5300", "VEV_5400", "VEV_5500")):
        assert mids["VEV_5300"] is not None
        assert mids["VEV_5400"] is not None
        assert mids["VEV_5500"] is not None
        if mids["VEV_5400"] < (mids["VEV_5300"] + mids["VEV_5500"]) / 2.0 - 1.0:
            buy_inside("VEV_5400")


def _apply_feature_overlays(
    state: TradingState,
    orders: dict[Symbol, list[Order]],
    pending: dict[str, int],
) -> None:
    if "f1" in FEATURE_FLAGS:
        _feature_add(state, orders, pending, "VEV_6000", 0, 300)
        _feature_add(state, orders, pending, "VEV_6500", 0, 300)

    if "f2" in FEATURE_FLAGS:
        for symbol in _FEATURE_QUEUE_PRODUCTS:
            _feature_quote_bbo_queue(state, orders, pending, symbol)

    if "f3" in FEATURE_FLAGS:
        for symbol in _FEATURE_SPLIT_PRODUCTS:
            _feature_quote_inside_split(state, orders, pending, symbol)

    if "f4" in FEATURE_FLAGS:
        _feature_quote_deep_itm_parity(state, orders, pending)

    if "f5" in FEATURE_FLAGS:
        _feature_quote_smile_probe(state, orders, pending)
'''


def _source_for(enabled: tuple[str, ...]) -> str:
    source = BASE.read_text()
    source = source.replace("\nclass Trader:\n", _feature_block(enabled) + "\nclass Trader:\n", 1)
    source = source.replace(
        '            return orders, 0, ""\n\n        # If the run continues',
        '            _apply_feature_overlays(state, orders, pending)\n'
        '            return orders, 0, ""\n\n'
        '        # If the run continues',
        1,
    )
    source = source.replace(
        "        for symbol in ACTION_SCHEDULES:\n",
        "        for symbol in POSITION_LIMITS:\n",
        1,
    )
    return source.rstrip() + "\n"


def _variant_name(enabled: tuple[str, ...]) -> str:
    suffix = "_".join(enabled)
    return f"r3_v8_probe_{suffix}.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allow-strategy-codegen",
        action="store_true",
        help="Explicitly allow writing generated executable strategy files.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.allow_strategy_codegen:
        raise SystemExit(
            "Refusing to generate executable strategy code without --allow-strategy-codegen. "
            "Use scripts/r3_distill_rules.py for the default offline handoff path."
        )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    keys = tuple(FEATURES)
    for size in range(1, len(keys) + 1):
        for enabled in itertools.combinations(keys, size):
            out = OUT_DIR / _variant_name(enabled)
            out.write_text(_source_for(enabled))
            generated.append(out)

    manifest = OUT_DIR / "MANIFEST.md"
    lines = [
        "# Round 3 V8 Feature Probe Variants",
        "",
        "Generated from `strategies/r3_portal_slice_v8.py`.",
        "",
        "## Features",
        "",
    ]
    for key, desc in FEATURES.items():
        lines.append(f"- `{key}`: {desc}")
    lines.extend(["", "## Files", ""])
    for path in generated:
        lines.append(f"- `{path.name}`")
    manifest.write_text("\n".join(lines) + "\n")

    print(f"generated={len(generated)}")
    print(f"out_dir={OUT_DIR}")
    print(f"manifest={manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
