"""Bid/ask event backtester for the VEV alpha engine."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.vev_alpha.config import VevAlphaConfig
from src.vev_alpha.signals import VevSignalEngine


@dataclass(slots=True)
class VevBacktestResult:
    """Backtest result tables and summary."""

    summary: dict[str, object]
    equity_curve: pd.DataFrame
    trades: pd.DataFrame
    decisions: pd.DataFrame
    positions: pd.DataFrame = field(repr=False)

    def write(self, output_dir: str | Path) -> Path:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.equity_curve.to_csv(out / "equity_curve.csv", index=False)
        self.trades.to_csv(out / "trades.csv", index=False)
        self.decisions.to_csv(out / "decisions.csv", index=False)
        self.positions.to_csv(out / "positions.csv", index=False)
        (out / "summary.json").write_text(json.dumps(self.summary, indent=2, sort_keys=True) + "\n")
        return out


def run_event_backtest(
    features: pd.DataFrame,
    config: VevAlphaConfig | None = None,
    *,
    engine: VevSignalEngine | None = None,
) -> VevBacktestResult:
    """Replay target-position decisions using executable top-of-book prices."""
    config = config or VevAlphaConfig()
    engine = engine or VevSignalEngine(config)
    if features.empty:
        return VevBacktestResult(
            summary=_empty_summary(),
            equity_curve=pd.DataFrame(),
            trades=pd.DataFrame(),
            decisions=pd.DataFrame(),
            positions=pd.DataFrame(),
        )

    cash = 0.0
    positions: dict[str, int] = {}
    current_day: int | None = None
    prior_days_pnl = 0.0
    last_row: pd.Series | None = None
    day_pnl: dict[int, float] = {}
    trade_rows: list[dict[str, object]] = []
    equity_rows: list[dict[str, object]] = []
    decision_rows: list[dict[str, object]] = []
    position_rows: list[dict[str, object]] = []

    products = tuple(config.position_limits)
    for row in features.sort_values(["day", "timestamp"]).itertuples(index=False):
        tick = pd.Series(row._asdict())
        day = int(tick["day"])
        timestamp = int(tick["timestamp"])
        if current_day is None:
            current_day = day
        elif day != current_day:
            if last_row is not None:
                final_pnl = _mark_to_market(cash, positions, last_row)
                day_pnl[current_day] = final_pnl
                prior_days_pnl += final_pnl
            cash = 0.0
            positions = {}
            engine.reset()
            current_day = day

        decision = engine.decide(tick)
        if config.execution_style == "passive_atomic":
            cash = _execute_passive_atomic_targets(
                tick,
                decision.targets,
                positions,
                cash,
                config,
                trade_rows,
                decision,
            )
        else:
            cash = _execute_targets(
                tick,
                decision.targets,
                positions,
                cash,
                config,
                trade_rows,
                decision,
            )
        tick_pnl = _mark_to_market(cash, positions, tick)
        equity_rows.append(
            {
                "day": day,
                "timestamp": timestamp,
                "cash": cash,
                "day_pnl": tick_pnl,
                "total_pnl": prior_days_pnl + tick_pnl,
                "gross_position": sum(abs(qty) for qty in positions.values()),
                "net_position": sum(positions.values()),
            }
        )
        decision_rows.append(
            {
                "day": day,
                "timestamp": timestamp,
                "quality_pass": decision.quality_pass,
                "targets": json.dumps(decision.targets, sort_keys=True),
                "modules": ",".join(sorted(decision.module_targets)),
                "reasons": "|".join(decision.reasons),
                **decision.scores,
            }
        )
        for product in products:
            position_rows.append(
                {
                    "day": day,
                    "timestamp": timestamp,
                    "product": product,
                    "position": int(positions.get(product, 0)),
                }
            )
        last_row = tick

    if current_day is not None and last_row is not None:
        day_pnl[current_day] = _mark_to_market(cash, positions, last_row)

    equity = pd.DataFrame(equity_rows)
    trades = pd.DataFrame(trade_rows)
    decisions = pd.DataFrame(decision_rows)
    positions_df = pd.DataFrame(position_rows)
    summary = {
        "strategy": "vev-surface-residual-alpha",
        "days": [int(day) for day in sorted(day_pnl)],
        "day_pnl": {str(day): float(pnl) for day, pnl in sorted(day_pnl.items())},
        "total_pnl": float(sum(day_pnl.values())),
        "num_trades": int(len(trades)),
        "trade_volume": int(trades["quantity"].sum()) if not trades.empty else 0,
        "pnl_by_product": _pnl_by_product(trades, positions_df, features),
        "module_counts": (
            decisions["modules"].value_counts().to_dict() if not decisions.empty else {}
        ),
        **_equity_metrics(equity),
    }
    return VevBacktestResult(summary, equity, trades, decisions, positions_df)


def _execute_targets(
    row: pd.Series,
    targets: dict[str, int],
    positions: dict[str, int],
    cash: float,
    config: VevAlphaConfig,
    trade_rows: list[dict[str, object]],
    decision,
) -> float:
    desired = dict(targets)
    for product, target in sorted(desired.items()):
        limit = int(config.position_limits.get(product, 0))
        if limit <= 0:
            target = 0
        target = max(-limit, min(limit, int(target)))
        current = int(positions.get(product, 0))
        delta = target - current
        if delta == 0:
            continue
        quality = bool(row.get(f"{product}_quality_pass", False))
        if not quality:
            continue
        if delta > 0:
            price = _finite(row.get(f"{product}_ask"))
            depth = _finite(row.get(f"{product}_ask_depth"))
            qty = min(delta, config.max_trade_size, max(0, int(depth)))
            side = "BUY"
            if qty <= 0 or not math.isfinite(price):
                continue
            cash -= price * qty
            positions[product] = current + qty
        else:
            price = _finite(row.get(f"{product}_bid"))
            depth = _finite(row.get(f"{product}_bid_depth"))
            qty = min(-delta, config.max_trade_size, max(0, int(depth)))
            side = "SELL"
            if qty <= 0 or not math.isfinite(price):
                continue
            cash += price * qty
            positions[product] = current - qty
        if positions.get(product) == 0:
            positions.pop(product, None)
        trade_rows.append(
            {
                "day": int(row["day"]),
                "timestamp": int(row["timestamp"]),
                "product": product,
                "side": side,
                "price": float(price),
                "quantity": int(qty),
                "position_after": int(positions.get(product, 0)),
                "mid": _finite(row.get(f"{product}_mid")),
                "modules": ",".join(sorted(decision.module_targets)),
                "reasons": "|".join(decision.reasons),
                "alpha_score": float(decision.scores.get("alpha_score", 0.0)),
            }
        )
    return cash


def _execute_passive_atomic_targets(
    row: pd.Series,
    targets: dict[str, int],
    positions: dict[str, int],
    cash: float,
    config: VevAlphaConfig,
    trade_rows: list[dict[str, object]],
    decision,
) -> float:
    """Passive IOC-style atomic structure execution.

    A structure only fills when every leg has executable displayed depth at our
    passive limit.  If ``passive_requires_trade_evidence`` is enabled, same-tick
    trade-through evidence is also required.  Partial fills are allowed only as
    a common ratio across all legs, which keeps the structure shape intact.
    """
    specs: list[dict[str, object]] = []
    for product, target in sorted(targets.items()):
        limit = int(config.position_limits.get(product, 0))
        if limit <= 0:
            target = 0
        target = max(-limit, min(limit, int(target)))
        current = int(positions.get(product, 0))
        delta = target - current
        if delta == 0:
            continue
        if not bool(row.get(f"{product}_quality_pass", False)):
            return cash
        is_buy = delta > 0
        price_col = "bid" if is_buy else "ask"
        depth_col = "bid_depth" if is_buy else "ask_depth"
        price = _finite(row.get(f"{product}_{price_col}"))
        depth = _finite(row.get(f"{product}_{depth_col}"))
        last_trade = _finite(row.get(f"{product}_last_trade_price"))
        last_volume = _finite(row.get(f"{product}_last_trade_volume"))
        crosses_limit = last_trade <= price if is_buy else last_trade >= price
        if not math.isfinite(price) or not math.isfinite(depth):
            return cash
        queue_capacity = int(math.floor(depth * config.passive_depth_fill_fraction))
        if config.passive_requires_trade_evidence:
            if (
                not math.isfinite(last_trade)
                or not math.isfinite(last_volume)
                or not crosses_limit
            ):
                return cash
            queue_capacity = min(queue_capacity, int(last_volume))
        fill_capacity = min(abs(delta), config.max_trade_size, max(0, queue_capacity))
        if fill_capacity <= 0:
            return cash
        specs.append(
            {
                "product": product,
                "delta": int(delta),
                "price": float(price),
                "capacity": int(fill_capacity),
            }
        )
    if not specs:
        return cash

    fill_ratio = min(float(spec["capacity"]) / abs(int(spec["delta"])) for spec in specs)
    if fill_ratio < config.passive_min_fill_ratio:
        return cash
    fill_ratio = min(1.0, fill_ratio)
    for spec in specs:
        product = str(spec["product"])
        delta = int(spec["delta"])
        side = "BUY" if delta > 0 else "SELL"
        qty = max(1, min(abs(delta), int(math.floor(abs(delta) * fill_ratio))))
        current = int(positions.get(product, 0))
        price = float(spec["price"])
        if delta > 0:
            cash -= price * qty
            positions[product] = current + qty
        else:
            cash += price * qty
            positions[product] = current - qty
        if positions.get(product) == 0:
            positions.pop(product, None)
        trade_rows.append(
            {
                "day": int(row["day"]),
                "timestamp": int(row["timestamp"]),
                "product": product,
                "side": side,
                "price": price,
                "quantity": int(qty),
                "position_after": int(positions.get(product, 0)),
                "mid": _finite(row.get(f"{product}_mid")),
                "modules": ",".join(sorted(decision.module_targets)),
                "reasons": "|".join(decision.reasons),
                "alpha_score": float(decision.scores.get("alpha_score", 0.0)),
                "execution_style": "passive_atomic",
                "atomic_fill_ratio": float(fill_ratio),
            }
        )
    return cash


def _mark_to_market(cash: float, positions: dict[str, int], row: pd.Series) -> float:
    mtm = cash
    for product, qty in positions.items():
        mid = _finite(row.get(f"{product}_mid"))
        if math.isfinite(mid):
            mtm += qty * mid
    return float(mtm)


def _max_drawdown(equity: pd.DataFrame) -> float:
    if equity.empty or "total_pnl" not in equity:
        return 0.0
    peak = equity["total_pnl"].cummax()
    dd = peak - equity["total_pnl"]
    return float(dd.max()) if not dd.empty else 0.0


def _equity_metrics(equity: pd.DataFrame) -> dict[str, float]:
    if equity.empty or "total_pnl" not in equity:
        return {
            "max_drawdown": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "hit_rate": 0.0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
            "pnl_after_removing_top_5_ticks": 0.0,
        }
    pnl = equity["total_pnl"].astype(float)
    returns = pnl.diff().fillna(0.0)
    wins = returns[returns > 0]
    losses = returns[returns < 0]
    std = returns.std(ddof=0)
    downside = losses.std(ddof=0)
    top_five = returns.nlargest(min(5, len(returns)))
    return {
        "max_drawdown": _max_drawdown(equity),
        "sharpe": float(returns.mean() / std) if std > 1e-12 else 0.0,
        "sortino": float(returns.mean() / downside) if downside > 1e-12 else 0.0,
        "hit_rate": float((returns > 0).mean()) if len(returns) else 0.0,
        "avg_win": float(wins.mean()) if not wins.empty else 0.0,
        "avg_loss": float(losses.mean()) if not losses.empty else 0.0,
        "turnover": float(returns.abs().sum()),
        "pnl_after_removing_top_5_ticks": float(returns.sum() - top_five.sum()),
    }


def _pnl_by_product(
    trades: pd.DataFrame,
    positions: pd.DataFrame,
    features: pd.DataFrame,
) -> dict[str, float]:
    if trades.empty:
        return {}
    cash_flow = trades["price"] * trades["quantity"]
    signed_cash = cash_flow.where(trades["side"] == "SELL", -cash_flow)
    cash_by_day_product = signed_cash.groupby([trades["day"], trades["product"]]).sum()
    final_positions = (
        positions.sort_values(["day", "timestamp"])
        .groupby(["day", "product"], as_index=True)["position"]
        .last()
    )
    final_rows = features.sort_values(["day", "timestamp"]).groupby("day").tail(1)
    marks: dict[tuple[int, str], float] = {}
    for row in final_rows.itertuples(index=False):
        data = row._asdict()
        day = int(data["day"])
        for product in positions["product"].unique():
            mid = _finite(data.get(f"{product}_mid"))
            if math.isfinite(mid):
                marks[(day, str(product))] = mid

    pnl_by_product: dict[str, float] = {}
    keys = set(cash_by_day_product.index) | set(final_positions.index)
    for day, product in keys:
        cash = float(cash_by_day_product.get((day, product), 0.0))
        position = int(final_positions.get((day, product), 0))
        mark = marks.get((int(day), str(product)), math.nan)
        pnl = cash + (position * mark if math.isfinite(mark) else 0.0)
        pnl_by_product[str(product)] = pnl_by_product.get(str(product), 0.0) + float(pnl)
    return dict(sorted(pnl_by_product.items()))


def _finite(value: object) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if math.isfinite(number) else math.nan


def _empty_summary() -> dict[str, object]:
    return {
        "strategy": "vev-surface-residual-alpha",
        "days": [],
        "day_pnl": {},
        "total_pnl": 0.0,
        "max_drawdown": 0.0,
        "sharpe": 0.0,
        "sortino": 0.0,
        "hit_rate": 0.0,
        "avg_win": 0.0,
        "avg_loss": 0.0,
        "turnover": 0.0,
        "pnl_after_removing_top_5_ticks": 0.0,
        "num_trades": 0,
        "trade_volume": 0,
        "pnl_by_product": {},
        "module_counts": {},
    }
