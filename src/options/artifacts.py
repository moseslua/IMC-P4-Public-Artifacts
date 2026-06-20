"""Build persisted options analytics artifacts from a backtest run directory."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.options.arb_scanner import scan_arbitrage
from src.options.detectors import detect_all
from src.options.execution import fit_slippage_model, score_liquidity
from src.options.forward import extract_forward
from src.options.greeks import compute_greeks
from src.options.normalizer import normalize_chain
from src.options.opportunities import rank_opportunities
from src.options.pnl_attribution import attribute_pnl
from src.options.regime import detect_regimes
from src.options.schema import ArbViolation, UnusualActivity
from src.options.smile import fit_smiles


@dataclass(frozen=True, slots=True)
class OptionProductSpec:
    """Metadata needed to interpret one quoted option product."""

    product: str
    strike: int
    side: str
    tte: float
    underlying_product: str
    position_limit: int = 80


@dataclass(frozen=True, slots=True)
class OptionsArtifactBuildResult:
    """Summary of artifacts written by :func:`build_options_artifacts`."""

    run_dir: Path
    rows: int
    option_products: list[str]
    paths: dict[str, Path]


_SIDE_ALIASES = {
    "C": "C",
    "CALL": "C",
    "P": "P",
    "PUT": "P",
}

_SIDE_STRIKE_PATTERNS = [
    re.compile(r"(?:^|[_\-.])(?P<side>CALL|PUT|C|P)[_\-.]?(?P<strike>\d+)(?:$|[_\-.])"),
    re.compile(r"(?:^|[_\-.])(?P<strike>\d+)[_\-.]?(?P<side>CALL|PUT|C|P)(?:$|[_\-.])"),
]


def parse_option_product(
    product: str,
    *,
    underlying_product: str,
    tte: float,
    default_side: str | None = None,
    position_limit: int = 80,
) -> OptionProductSpec | None:
    """Infer option metadata from a product name.

    Supported generic forms include ``CALL_100``, ``100_CALL``, ``C100``,
    ``100P``, and names with separators around those tokens. If the product
    has a strike but no side token, ``default_side`` may be supplied.
    """
    if product == underlying_product:
        return None

    normalized = product.upper()
    strike: int | None = None
    side: str | None = None

    for pattern in _SIDE_STRIKE_PATTERNS:
        match = pattern.search(normalized)
        if match is None:
            continue
        strike = int(match.group("strike"))
        side = _SIDE_ALIASES[match.group("side")]
        break

    if strike is None:
        strike_match = re.search(r"(?P<strike>\d+)(?!.*\d)", normalized)
        if strike_match is None:
            return None
        strike = int(strike_match.group("strike"))

    if side is None and default_side is not None:
        side = _SIDE_ALIASES.get(default_side.upper())

    if side is None:
        return None

    return OptionProductSpec(
        product=product,
        strike=strike,
        side=side,
        tte=tte,
        underlying_product=underlying_product,
        position_limit=position_limit,
    )


def parse_option_spec_arg(
    value: str,
    *,
    default_underlying: str,
    default_tte: float,
    default_position_limit: int = 80,
) -> OptionProductSpec:
    """Parse ``PRODUCT:STRIKE:SIDE[:TTE][:UNDERLYING][:LIMIT]`` CLI values."""
    parts = value.split(":")
    if len(parts) < 3:
        raise ValueError(
            "--option must be PRODUCT:STRIKE:SIDE[:TTE][:UNDERLYING][:LIMIT]"
        )
    product, strike_raw, side_raw = parts[:3]
    side = _SIDE_ALIASES.get(side_raw.upper())
    if side is None:
        raise ValueError(f"invalid option side for {product}: {side_raw}")
    tte = float(parts[3]) if len(parts) >= 4 and parts[3] else default_tte
    underlying = parts[4] if len(parts) >= 5 and parts[4] else default_underlying
    limit = (
        int(parts[5])
        if len(parts) >= 6 and parts[5]
        else default_position_limit
    )
    return OptionProductSpec(
        product=product,
        strike=int(strike_raw),
        side=side,
        tte=tte,
        underlying_product=underlying,
        position_limit=limit,
    )


def infer_option_specs(
    products: Iterable[str],
    *,
    underlying_product: str,
    tte: float,
    default_side: str | None = None,
    position_limit: int = 80,
) -> list[OptionProductSpec]:
    """Infer option specs for all products that look like option symbols."""
    specs = []
    for product in sorted(set(products)):
        spec = parse_option_product(
            product,
            underlying_product=underlying_product,
            tte=tte,
            default_side=default_side,
            position_limit=position_limit,
        )
        if spec is not None:
            specs.append(spec)
    return specs


def build_options_artifacts(
    run_dir: str | Path,
    *,
    underlying_product: str,
    tte: float,
    option_specs: list[OptionProductSpec] | None = None,
    default_side: str | None = None,
    position_limit: int = 80,
) -> OptionsArtifactBuildResult:
    """Build and persist the full options analytics artifact bundle.

    The input run directory must contain `orderbook.parquet` or
    `orderbook.csv`. `events` and `market_trades` artifacts are optional but
    improve underlying alignment, positions, last trades, and attribution.
    """
    root = Path(run_dir)
    orderbook = _read_table(root, "orderbook")
    events = _read_table(root, "events", required=False)
    market_trades = _read_table(root, "market_trades", required=False)
    fills = _read_fills(root)

    if option_specs is None:
        products = orderbook["product"].dropna().astype(str).unique().tolist()
        option_specs = infer_option_specs(
            products,
            underlying_product=underlying_product,
            tte=tte,
            default_side=default_side,
            position_limit=position_limit,
        )
    if not option_specs:
        raise ValueError("no option products found; pass --option or --default-side")

    raw_chain = build_raw_chain_from_run_artifacts(
        orderbook,
        events,
        market_trades,
        option_specs,
    )
    if raw_chain.empty:
        raise ValueError("no complete option quote rows found in run artifacts")

    chain = normalize_chain(raw_chain)
    chain, fit_quality = fit_smiles(chain)
    forward = extract_forward(chain)
    positions = build_positions_frame(events, option_specs)
    greeks = compute_greeks(chain, positions)
    opportunities = rank_opportunities(chain, positions, position_limit=position_limit)
    regime = detect_regimes(chain, fit_quality)
    alerts = _alerts_to_frame(detect_all(chain))
    violations = _violations_to_frame(scan_arbitrage(chain, forward))
    pnl_attr = attribute_pnl(chain, positions, greeks)
    liquidity = score_liquidity(chain)
    fills_df = build_option_fills_frame(fills, option_specs)
    slippage_model = fit_slippage_model(chain, fills_df)

    paths = {
        "options_snapshot": root / "options_snapshot.parquet",
        "portfolio_greeks": root / "portfolio_greeks.parquet",
        "opportunity_feed": root / "opportunity_feed.parquet",
        "regime_state": root / "regime_state.parquet",
        "unusual_activity": root / "unusual_activity.parquet",
        "pnl_attribution": root / "pnl_attribution.parquet",
        "arb_violations": root / "arb_violations.parquet",
        "forward_curve": root / "forward_curve.parquet",
        "smile_fit_quality": root / "smile_fit_quality.parquet",
        "liquidity_scores": root / "liquidity_scores.parquet",
        "option_fills": root / "option_fills.parquet",
    }
    _write_table(chain, paths["options_snapshot"])
    _write_table(greeks, paths["portfolio_greeks"])
    _write_table(opportunities, paths["opportunity_feed"])
    _write_table(regime, paths["regime_state"])
    _write_table(alerts, paths["unusual_activity"])
    _write_table(pnl_attr, paths["pnl_attribution"])
    _write_table(violations, paths["arb_violations"])
    _write_table(forward, paths["forward_curve"])
    _write_table(fit_quality, paths["smile_fit_quality"])
    _write_table(liquidity, paths["liquidity_scores"])
    _write_table(fills_df, paths["option_fills"])

    option_meta_path = root / "option_specs.json"
    option_meta_path.write_text(
        json.dumps([asdict(spec) for spec in option_specs], indent=2, sort_keys=True)
    )
    slippage_path = root / "slippage_model.json"
    slippage_path.write_text(json.dumps(slippage_model, indent=2, sort_keys=True))
    build_meta_path = root / "options_artifact_meta.json"
    build_meta_path.write_text(
        json.dumps(
            {
                "underlying_product": underlying_product,
                "option_products": [spec.product for spec in option_specs],
                "rows": int(len(chain)),
                "artifacts": {name: str(path.name) for name, path in paths.items()},
            },
            indent=2,
            sort_keys=True,
        )
    )
    paths["option_specs"] = option_meta_path
    paths["slippage_model"] = slippage_path
    paths["options_artifact_meta"] = build_meta_path

    return OptionsArtifactBuildResult(
        run_dir=root,
        rows=int(len(chain)),
        option_products=[spec.product for spec in option_specs],
        paths=paths,
    )


def build_raw_chain_from_run_artifacts(
    orderbook: pd.DataFrame,
    events: pd.DataFrame,
    market_trades: pd.DataFrame,
    specs: list[OptionProductSpec],
) -> pd.DataFrame:
    """Construct the raw chain rows consumed by :func:`normalize_chain`."""
    spec_by_product = {spec.product: spec for spec in specs}
    quote_df = _best_quotes(orderbook)
    option_quotes = quote_df[quote_df["product"].isin(spec_by_product)].copy()
    if option_quotes.empty:
        return pd.DataFrame()

    underlying_by_key = _underlying_mid_lookup(
        orderbook,
        events,
        {spec.underlying_product for spec in specs},
    )
    trade_lookup = _last_trade_lookup(market_trades)

    rows: list[dict] = []
    for _, quote in option_quotes.iterrows():
        spec = spec_by_product[str(quote["product"])]
        key = (int(quote["timestamp"]), spec.underlying_product)
        underlying_mid = underlying_by_key.get(key)
        if underlying_mid is None or pd.isna(underlying_mid):
            continue
        trade = trade_lookup.get((int(quote["timestamp"]), spec.product), {})
        rows.append(
            {
                "timestamp": int(quote["timestamp"]),
                "underlying_mid": float(underlying_mid),
                "strike": int(spec.strike),
                "side": spec.side,
                "tte": float(spec.tte),
                "bid": float(quote["bid"]),
                "ask": float(quote["ask"]),
                "depth_bid": int(quote["depth_bid"]),
                "depth_ask": int(quote["depth_ask"]),
                "last_trade_price": trade.get("last_trade_price"),
                "last_trade_qty": trade.get("last_trade_qty"),
                "last_trade_side": trade.get("last_trade_side"),
            }
        )
    return pd.DataFrame(rows)


def build_positions_frame(
    events: pd.DataFrame,
    specs: list[OptionProductSpec],
) -> pd.DataFrame:
    """Map event positions from product names to (strike, side)."""
    columns = ["timestamp", "strike", "side", "position"]
    if events.empty or not {"timestamp", "product", "position"} <= set(events.columns):
        return pd.DataFrame(columns=columns)
    spec_by_product = {spec.product: spec for spec in specs}
    rows = []
    for _, row in events.iterrows():
        spec = spec_by_product.get(str(row["product"]))
        if spec is None:
            continue
        rows.append(
            {
                "timestamp": int(row["timestamp"]),
                "strike": int(spec.strike),
                "side": spec.side,
                "position": int(row["position"]),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def build_option_fills_frame(
    fills: list[dict],
    specs: list[OptionProductSpec],
) -> pd.DataFrame:
    """Map `fills.json` rows to option strike/side rows."""
    columns = ["timestamp", "strike", "side", "fill_price", "size"]
    if not fills:
        return pd.DataFrame(columns=columns)
    spec_by_product = {spec.product: spec for spec in specs}
    rows = []
    for fill in fills:
        spec = spec_by_product.get(str(fill.get("symbol", "")))
        if spec is None:
            continue
        rows.append(
            {
                "timestamp": int(fill["timestamp"]),
                "strike": int(spec.strike),
                "side": spec.side,
                "fill_price": float(fill["price"]),
                "size": abs(int(fill["quantity"])),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def _best_quotes(orderbook: pd.DataFrame) -> pd.DataFrame:
    required = {"timestamp", "product", "side", "level", "price", "volume"}
    if orderbook.empty or not required <= set(orderbook.columns):
        raise ValueError(f"orderbook artifact missing required columns: {sorted(required)}")
    best = orderbook[orderbook["level"] == 0].copy()
    bids = best[best["side"] == "bid"].rename(
        columns={"price": "bid", "volume": "depth_bid"}
    )
    asks = best[best["side"] == "ask"].rename(
        columns={"price": "ask", "volume": "depth_ask"}
    )
    quotes = bids[["timestamp", "product", "bid", "depth_bid"]].merge(
        asks[["timestamp", "product", "ask", "depth_ask"]],
        on=["timestamp", "product"],
        how="inner",
    )
    return quotes.sort_values(["timestamp", "product"]).reset_index(drop=True)


def _underlying_mid_lookup(
    orderbook: pd.DataFrame,
    events: pd.DataFrame,
    underlying_products: set[str],
) -> dict[tuple[int, str], float]:
    lookup: dict[tuple[int, str], float] = {}
    if not events.empty and {"timestamp", "product", "mid_price"} <= set(events.columns):
        rows = events[events["product"].isin(underlying_products)]
        for _, row in rows.iterrows():
            mid = row.get("mid_price")
            if pd.notna(mid) and float(mid) > 0:
                lookup[(int(row["timestamp"]), str(row["product"]))] = float(mid)

    quote_df = _best_quotes(orderbook)
    rows = quote_df[quote_df["product"].isin(underlying_products)]
    for _, row in rows.iterrows():
        key = (int(row["timestamp"]), str(row["product"]))
        lookup.setdefault(key, (float(row["bid"]) + float(row["ask"])) / 2.0)
    return lookup


def _last_trade_lookup(market_trades: pd.DataFrame) -> dict[tuple[int, str], dict]:
    if market_trades.empty or not {"timestamp", "symbol", "price", "quantity"} <= set(
        market_trades.columns
    ):
        return {}
    lookup = {}
    for _, row in market_trades.sort_values("timestamp").iterrows():
        buyer = str(row.get("buyer", ""))
        seller = str(row.get("seller", ""))
        side = "buy" if buyer else "sell" if seller else None
        lookup[(int(row["timestamp"]), str(row["symbol"]))] = {
            "last_trade_price": int(row["price"]),
            "last_trade_qty": int(row["quantity"]),
            "last_trade_side": side,
        }
    return lookup


def _alerts_to_frame(alerts: list[UnusualActivity]) -> pd.DataFrame:
    columns = [
        "timestamp",
        "alert_type",
        "severity",
        "strikes",
        "sides",
        "description",
        "metrics",
        "related_opportunities",
    ]
    return pd.DataFrame([asdict(alert) for alert in alerts], columns=columns)


def _violations_to_frame(violations: list[ArbViolation]) -> pd.DataFrame:
    columns = ["timestamp", "violation_type", "strikes", "sides", "description", "metrics"]
    return pd.DataFrame([asdict(violation) for violation in violations], columns=columns)


def _read_table(root: Path, stem: str, *, required: bool = True) -> pd.DataFrame:
    parquet = root / f"{stem}.parquet"
    csv = root / f"{stem}.csv"
    if parquet.exists():
        return pd.read_parquet(parquet)
    if csv.exists():
        return pd.read_csv(csv)
    if required:
        raise FileNotFoundError(f"missing {stem}.parquet or {stem}.csv in {root}")
    return pd.DataFrame()


def _read_fills(root: Path) -> list[dict]:
    path = root / "fills.json"
    if not path.exists():
        return []
    return json.loads(path.read_text())


def _write_table(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
