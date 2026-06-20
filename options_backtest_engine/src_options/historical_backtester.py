"""Historical Round 3 options backtester.

This module is intentionally separate from :mod:`src.backtester.engine`.
The main engine replays IMC ``Trader`` classes against order-book snapshots;
this harness replays option-chain research rules directly against the Round 3
historical CSVs with executable bid/ask fills, day-aware TTE, and R3 limits.
"""

from __future__ import annotations

import json
import math
import re
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Mapping, Protocol

import pandas as pd

from src.options.normalizer import normalize_chain
from src.options.r3 import (
    R3_AUX_PRODUCT,
    R3_OPTION_POSITION_LIMIT,
    R3_OPTION_PRODUCTS,
    R3_OPTION_SIDE,
    R3_ROUND,
    R3_UNDERLYING_POSITION_LIMIT,
    R3_UNDERLYING_PRODUCT,
    r3_tte_for_day,
)
from src.options.smile import fit_smiles

_PRICE_LEVEL_PATTERN = re.compile(r"(bid|ask)_price_(\d+)$")


@dataclass(frozen=True, slots=True)
class HistoricalOptionsBacktestConfig:
    """Configuration for the historical options research backtester."""

    data_dir: str | Path = "ROUND_3"
    days: tuple[int, ...] | None = None
    underlying_product: str = R3_UNDERLYING_PRODUCT
    aux_product: str = R3_AUX_PRODUCT
    option_products: tuple[str, ...] = R3_OPTION_PRODUCTS
    option_limit: int = R3_OPTION_POSITION_LIMIT
    underlying_limit: int = R3_UNDERLYING_POSITION_LIMIT
    max_trade_size: int = 25
    max_position_per_option: int | None = None
    enforce_top_of_book_depth: bool = True
    reset_each_day: bool = True
    fit_smile: bool = False


@dataclass(frozen=True, slots=True)
class HistoricalOptionsContext:
    """Per-tick input passed to a historical options strategy."""

    day: int
    timestamp: int
    chain: pd.DataFrame
    positions: Mapping[str, int]
    cash: float


class HistoricalOptionsStrategy(Protocol):
    """Simple target-position strategy protocol for this harness."""

    name: str
    requires_smile: bool

    def target_positions(self, ctx: HistoricalOptionsContext) -> dict[str, int]:
        """Return desired absolute positions by product for the current tick."""
        ...


@dataclass(frozen=True, slots=True)
class IntrinsicLinkStrategy:
    """Trade deep-ITM call parity: ``option_mid + strike ~= underlying_mid``."""

    entry_edge: float = 5.0
    exit_edge: float = 2.0
    max_abs_position: int = R3_OPTION_POSITION_LIMIT
    option_products: tuple[str, ...] = ("VEV_4000", "VEV_4500")
    name: str = "intrinsic-link"
    requires_smile: bool = False

    def target_positions(self, ctx: HistoricalOptionsContext) -> dict[str, int]:
        targets: dict[str, int] = {}
        allowed = set(self.option_products)
        for row in ctx.chain.itertuples(index=False):
            product = str(row.product)
            if product not in allowed:
                continue
            edge = float(row.parity_edge)
            current = int(ctx.positions.get(product, 0))
            if edge <= -self.entry_edge:
                target = self.max_abs_position
            elif edge >= self.entry_edge:
                target = -self.max_abs_position
            elif abs(edge) <= self.exit_edge:
                target = 0
            else:
                target = current
            targets[product] = target
        return targets


@dataclass(frozen=True, slots=True)
class SmileResidualStrategy:
    """Contrarian trade against fitted option fair-value residuals."""

    entry_edge: float = 5.0
    exit_edge: float = 1.0
    max_abs_position: int = 25
    name: str = "smile-residual"
    requires_smile: bool = True

    def target_positions(self, ctx: HistoricalOptionsContext) -> dict[str, int]:
        targets: dict[str, int] = {}
        for row in ctx.chain.itertuples(index=False):
            residual = getattr(row, "theo_residual", math.nan)
            if pd.isna(residual):
                continue
            product = str(row.product)
            current = int(ctx.positions.get(product, 0))
            residual = float(residual)
            if residual <= -self.entry_edge:
                target = self.max_abs_position
            elif residual >= self.entry_edge:
                target = -self.max_abs_position
            elif abs(residual) <= self.exit_edge:
                target = 0
            else:
                target = current
            targets[product] = target
        return targets


_RIDGE_PRODUCTS: tuple[str, ...] = ("VEV_5000", "VEV_5100", "VEV_5200", "VEV_5300")
_RIDGE_HISTORY_LIMIT = 240
_RIDGE_SCORE_CLIP = 4.0
_RIDGE_COEFFICIENTS: dict[str, dict[str, float]] = {
    "VEV_5000": {
        "iv_resid_5000": -2.620486,
        "hgp_minus_vfe_level_z": 2.283431,
        "vev_5000_ret_z_10": 2.013804,
        "iv_resid_5300": -1.280157,
        "iv_level_mid": 1.119346,
        "vev_5100_ret_z_10": -1.113409,
        "iv_resid_5200": -0.997202,
        "iv_resid_5100": -0.679125,
        "vev_5300_ret_z_10": -0.631138,
        "hgp_ret_z_200": -0.503056,
        "vfe_ret_z_10": -0.353597,
        "vfe_ret_z_100": 0.242225,
    },
    "VEV_5100": {
        "vev_5000_ret_z_10": 2.552187,
        "iv_resid_5000": -2.090391,
        "hgp_minus_vfe_level_z": 1.996031,
        "vev_5100_ret_z_10": -1.923028,
        "iv_resid_5300": -1.051171,
        "iv_level_mid": 0.914756,
        "iv_resid_5200": -0.779119,
        "iv_resid_5100": -0.555266,
        "vev_5300_ret_z_10": -0.518539,
        "hgp_ret_z_200": -0.434842,
        "vfe_ret_z_50": -0.261980,
        "vfe_ret_z_100": 0.225606,
    },
    "VEV_5200": {
        "vev_5000_ret_z_10": 2.013761,
        "iv_resid_5000": -1.710796,
        "hgp_minus_vfe_level_z": 1.451700,
        "iv_resid_5300": -0.781536,
        "vev_5100_ret_z_10": -0.780951,
        "iv_level_mid": 0.731021,
        "iv_resid_5200": -0.719293,
        "vev_5200_ret_z_10": -0.654159,
        "vev_5300_ret_z_10": -0.434206,
        "iv_resid_5100": -0.410579,
        "hgp_ret_z_200": -0.304030,
        "vfe_ret_z_100": 0.173593,
    },
    "VEV_5300": {
        "vev_5000_ret_z_10": 1.186887,
        "iv_resid_5000": -0.989814,
        "hgp_minus_vfe_level_z": 0.951947,
        "vev_5300_ret_z_10": -0.711273,
        "iv_resid_5300": -0.593143,
        "iv_level_mid": 0.430441,
        "vev_5100_ret_z_10": -0.363900,
        "iv_resid_5200": -0.303637,
        "iv_resid_5100": -0.278603,
        "hgp_ret_z_200": -0.188234,
        "vfe_ret_z_100": 0.122486,
        "vfe_ret_z_50": -0.116249,
    },
}


@dataclass(slots=True)
class RidgeDistilledSignalStrategy:
    """Ridge-derived middle-strike signal using only online rolling features."""

    entry_score: float = 1.20
    exit_score: float = 0.35
    max_abs_position: int = 15
    option_products: tuple[str, ...] = _RIDGE_PRODUCTS
    max_spread: float = 6.0
    max_step: int = 2
    name: str = "ridge-distilled"
    requires_smile: bool = True
    _current_day: int | None = field(default=None, init=False, repr=False)
    _underlying_history: deque[float] = field(
        default_factory=lambda: deque(maxlen=_RIDGE_HISTORY_LIMIT),
        init=False,
        repr=False,
    )
    _aux_history: deque[float] = field(
        default_factory=lambda: deque(maxlen=_RIDGE_HISTORY_LIMIT),
        init=False,
        repr=False,
    )
    _iv_level_history: deque[float] = field(
        default_factory=lambda: deque(maxlen=_RIDGE_HISTORY_LIMIT),
        init=False,
        repr=False,
    )
    _option_history: dict[str, deque[float]] = field(default_factory=dict, init=False, repr=False)
    _iv_resid_history: dict[str, deque[float]] = field(default_factory=dict, init=False, repr=False)
    _spread_history: dict[str, deque[float]] = field(default_factory=dict, init=False, repr=False)

    def target_positions(self, ctx: HistoricalOptionsContext) -> dict[str, int]:
        if ctx.chain.empty:
            return {}
        if self._current_day != ctx.day:
            self._reset_day(ctx.day)

        tick = ctx.chain.copy()
        underlying = _finite_or_none(tick["underlying_mid"].iloc[0])
        if underlying is None:
            return {}
        aux = _finite_or_none(tick["aux_mid"].iloc[0]) if "aux_mid" in tick.columns else None

        rows = {str(row.product): row for row in tick.itertuples(index=False)}
        self._underlying_history.append(underlying)
        if aux is not None:
            self._aux_history.append(aux)

        iv_values: list[float] = []
        for product, row in rows.items():
            mid = _finite_or_none(getattr(row, "mid", math.nan))
            if mid is not None:
                self._history(self._option_history, product).append(mid)
            spread = _finite_or_none(getattr(row, "spread", math.nan))
            if spread is not None:
                self._history(self._spread_history, product).append(spread)
            iv = _finite_or_none(getattr(row, "iv", math.nan))
            if iv is not None:
                iv_values.append(iv)
            smile_residual = _finite_or_none(getattr(row, "smile_residual", math.nan))
            if smile_residual is not None:
                self._history(self._iv_resid_history, product).append(smile_residual)
        if iv_values:
            self._iv_level_history.append(sum(iv_values) / len(iv_values))

        features = self._features()
        targets: dict[str, int] = {}
        for product in self.option_products:
            row = rows.get(product)
            if row is None:
                continue
            current = int(ctx.positions.get(product, 0))
            score = self._score(product, features)
            spread = float(getattr(row, "spread", math.inf))
            if abs(score) >= self.entry_score and spread <= self.max_spread:
                target = self._target_from_score(score)
            elif abs(score) <= self.exit_score:
                target = 0
            else:
                target = current
            targets[product] = self._limit_step(current, target)
        return targets

    def _reset_day(self, day: int) -> None:
        self._current_day = day
        self._underlying_history.clear()
        self._aux_history.clear()
        self._iv_level_history.clear()
        self._option_history.clear()
        self._iv_resid_history.clear()
        self._spread_history.clear()

    @staticmethod
    def _history(store: dict[str, deque[float]], product: str) -> deque[float]:
        if product not in store:
            store[product] = deque(maxlen=_RIDGE_HISTORY_LIMIT)
        return store[product]

    def _features(self) -> dict[str, float]:
        relative_level = _rolling_z(self._aux_history) - _rolling_z(
            self._underlying_history
        )
        features = {
            "hgp_minus_vfe_level_z": relative_level,
            "vfe_ret_z_10": _return_z(self._underlying_history, 10),
            "vfe_ret_z_50": _return_z(self._underlying_history, 50),
            "vfe_ret_z_100": _return_z(self._underlying_history, 100),
            "hgp_ret_z_200": _return_z(self._aux_history, 200),
            "iv_level_mid": _rolling_z(self._iv_level_history),
        }
        for product in _RIDGE_PRODUCTS:
            suffix = product.split("_")[1]
            features[f"vev_{suffix}_ret_z_10"] = _return_z(
                self._option_history.get(product, deque()),
                10,
            )
            features[f"iv_resid_{suffix}"] = _rolling_z(
                self._iv_resid_history.get(product, deque())
            )
            features[f"vev_{suffix}_spread"] = _rolling_z(
                self._spread_history.get(product, deque())
            )
        return features

    def _score(self, product: str, features: Mapping[str, float]) -> float:
        coefficients = _RIDGE_COEFFICIENTS.get(product, {})
        weighted = 0.0
        weight_sum = 0.0
        for feature, coefficient in coefficients.items():
            value = float(features.get(feature, 0.0))
            if not math.isfinite(value):
                continue
            weighted += coefficient * value
            weight_sum += abs(coefficient)
        if weight_sum <= 1e-12:
            return 0.0
        return max(-_RIDGE_SCORE_CLIP, min(_RIDGE_SCORE_CLIP, weighted / weight_sum))

    def _target_from_score(self, score: float) -> int:
        sign = 1 if score > 0 else -1
        strength = min(1.0, abs(score) / max(self.entry_score * 1.8, 1e-9))
        size = max(1, int(round(self.max_abs_position * strength)))
        return sign * size

    def _limit_step(self, current: int, target: int) -> int:
        if target > current:
            return min(target, current + self.max_step)
        if target < current:
            return max(target, current - self.max_step)
        return target


def _finite_or_none(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _rolling_z(values: deque[float]) -> float:
    if len(values) < 12:
        return 0.0
    series = list(values)
    mean = sum(series) / len(series)
    variance = sum((value - mean) * (value - mean) for value in series) / len(series)
    std = math.sqrt(variance)
    if std <= 1e-9:
        return 0.0
    z_score = (series[-1] - mean) / std
    return max(-_RIDGE_SCORE_CLIP, min(_RIDGE_SCORE_CLIP, z_score))


def _return_z(values: deque[float], horizon: int) -> float:
    if len(values) <= horizon + 3:
        return 0.0
    series = list(values)
    current_return = series[-1] - series[-1 - horizon]
    returns = [
        series[index] - series[index - horizon]
        for index in range(horizon, len(series))
    ]
    mean = sum(returns) / len(returns)
    variance = sum((value - mean) * (value - mean) for value in returns) / len(returns)
    std = math.sqrt(variance)
    if std <= 1e-9:
        return 0.0
    z_score = (current_return - mean) / std
    return max(-_RIDGE_SCORE_CLIP, min(_RIDGE_SCORE_CLIP, z_score))


@dataclass(slots=True)
class HistoricalOptionsBacktestResult:
    """Result tables and summary produced by the historical options harness."""

    summary: dict[str, object]
    equity_curve: pd.DataFrame
    trades: pd.DataFrame
    positions: pd.DataFrame
    chain: pd.DataFrame = field(repr=False)

    def write(self, output_dir: str | Path) -> Path:
        """Persist the backtest result as CSV/JSON artifacts."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.equity_curve.to_csv(out / "equity_curve.csv", index=False)
        self.trades.to_csv(out / "trades.csv", index=False)
        self.positions.to_csv(out / "positions.csv", index=False)
        (out / "summary.json").write_text(
            json.dumps(self.summary, indent=2, sort_keys=True) + "\n"
        )
        return out


def make_historical_options_strategy(
    name: str,
    *,
    entry_edge: float | None = None,
    exit_edge: float | None = None,
    max_position: int | None = None,
) -> HistoricalOptionsStrategy:
    """Factory for built-in historical options strategies."""
    normalized = name.lower().replace("_", "-")
    if normalized == "intrinsic-link":
        return IntrinsicLinkStrategy(
            entry_edge=5.0 if entry_edge is None else entry_edge,
            exit_edge=2.0 if exit_edge is None else exit_edge,
            max_abs_position=R3_OPTION_POSITION_LIMIT if max_position is None else max_position,
        )
    if normalized == "smile-residual":
        return SmileResidualStrategy(
            entry_edge=5.0 if entry_edge is None else entry_edge,
            exit_edge=1.0 if exit_edge is None else exit_edge,
            max_abs_position=25 if max_position is None else max_position,
        )
    if normalized == "ridge-distilled":
        return RidgeDistilledSignalStrategy(
            entry_score=1.20 if entry_edge is None else entry_edge,
            exit_score=0.35 if exit_edge is None else exit_edge,
            max_abs_position=15 if max_position is None else max_position,
        )
    raise ValueError(f"unknown historical options strategy: {name}")


def load_r3_historical_option_chain(
    data_dir: str | Path,
    *,
    days: tuple[int, ...] | None = None,
    underlying_product: str = R3_UNDERLYING_PRODUCT,
    aux_product: str = R3_AUX_PRODUCT,
    option_products: tuple[str, ...] = R3_OPTION_PRODUCTS,
    fit_smile: bool = False,
) -> pd.DataFrame:
    """Load Round 3 historical CSVs into a normalized option chain table."""
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Round 3 data directory not found: {root}")
    selected_days = days if days is not None else tuple(_available_days(root))
    if not selected_days:
        raise FileNotFoundError(f"No Round 3 price files found in {root}")

    raw_frames = [
        _raw_chain_for_day(
            root,
            day=day,
            underlying_product=underlying_product,
            aux_product=aux_product,
            option_products=option_products,
        )
        for day in selected_days
    ]
    raw = pd.concat([frame for frame in raw_frames if not frame.empty], ignore_index=True)
    if raw.empty:
        return pd.DataFrame()

    chain = _normalize_raw_chain(raw, fit_smile=fit_smile)
    chain["intrinsic"] = (chain["underlying_mid"] - chain["strike"]).clip(lower=0.0)
    chain["time_value"] = chain["mid"] - chain["intrinsic"]
    chain["parity_edge"] = chain["mid"] + chain["strike"] - chain["underlying_mid"]
    if fit_smile:
        chain, _fit_quality = fit_smiles(chain)
    return chain.sort_values(["day", "timestamp", "strike"]).reset_index(drop=True)


def run_historical_options_backtest(
    config: HistoricalOptionsBacktestConfig,
    strategy: HistoricalOptionsStrategy,
) -> HistoricalOptionsBacktestResult:
    """Run a target-position strategy against R3 historical option quotes."""
    fit_smile = config.fit_smile or bool(getattr(strategy, "requires_smile", False))
    effective_config = replace(config, fit_smile=fit_smile)
    chain = load_r3_historical_option_chain(
        effective_config.data_dir,
        days=effective_config.days,
        underlying_product=effective_config.underlying_product,
        aux_product=effective_config.aux_product,
        option_products=effective_config.option_products,
        fit_smile=fit_smile,
    )
    return backtest_option_chain(chain, config=effective_config, strategy=strategy)


def backtest_option_chain(
    chain: pd.DataFrame,
    *,
    config: HistoricalOptionsBacktestConfig,
    strategy: HistoricalOptionsStrategy,
) -> HistoricalOptionsBacktestResult:
    """Backtest a strategy against an already-normalized chain."""
    _validate_config(config)
    if chain.empty:
        return HistoricalOptionsBacktestResult(
            summary=_summary(
                config=config,
                strategy=strategy,
                chain_rows=0,
                day_pnl={},
                final_positions_by_day={},
                equity_curve=pd.DataFrame(),
                trades=pd.DataFrame(),
            ),
            equity_curve=_empty_equity_curve(),
            trades=_empty_trades(),
            positions=_empty_positions(),
            chain=chain,
        )

    positions: dict[str, int] = {}
    cash = 0.0
    prior_days_pnl = 0.0
    current_day: int | None = None
    last_tick: pd.DataFrame | None = None
    day_pnl: dict[int, float] = {}
    final_positions_by_day: dict[int, dict[str, int]] = {}

    equity_rows: list[dict[str, object]] = []
    trade_rows: list[dict[str, object]] = []
    position_rows: list[dict[str, object]] = []

    products = sorted(str(p) for p in chain["product"].dropna().unique())

    grouped = chain.sort_values(["day", "timestamp", "product"]).groupby(
        ["day", "timestamp"],
        sort=True,
    )
    for (day_raw, ts_raw), tick in grouped:
        day = int(day_raw)
        timestamp = int(ts_raw)
        if current_day is None:
            current_day = day
        elif config.reset_each_day and day != current_day:
            if last_tick is None:
                raise RuntimeError("internal error: missing previous tick at day boundary")
            final_pnl = _mark_to_market(cash, positions, last_tick)
            day_pnl[current_day] = final_pnl
            final_positions_by_day[current_day] = {
                product: qty for product, qty in positions.items() if qty
            }
            prior_days_pnl += final_pnl
            positions = {}
            cash = 0.0
            current_day = day

        last_tick = tick
        ctx = HistoricalOptionsContext(
            day=day,
            timestamp=timestamp,
            chain=tick,
            positions=positions,
            cash=cash,
        )
        targets = strategy.target_positions(ctx)
        cash = _apply_targets(
            tick,
            targets=targets,
            positions=positions,
            cash=cash,
            config=config,
            trades=trade_rows,
            day=day,
            timestamp=timestamp,
            strategy_name=strategy.name,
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
        for product in products:
            position_rows.append(
                {
                    "day": day,
                    "timestamp": timestamp,
                    "product": product,
                    "position": positions.get(product, 0),
                }
            )

    if current_day is not None:
        final_pnl = _mark_to_market(cash, positions, last_tick)
        day_pnl[current_day] = final_pnl
        final_positions_by_day[current_day] = {
            product: qty for product, qty in positions.items() if qty
        }

    equity_curve = pd.DataFrame(equity_rows)
    trades = pd.DataFrame(trade_rows, columns=_TRADES_COLUMNS)
    positions_df = pd.DataFrame(position_rows, columns=_POSITIONS_COLUMNS)
    summary = _summary(
        config=config,
        strategy=strategy,
        chain_rows=len(chain),
        day_pnl=day_pnl,
        final_positions_by_day=final_positions_by_day,
        equity_curve=equity_curve,
        trades=trades,
    )
    return HistoricalOptionsBacktestResult(
        summary=summary,
        equity_curve=equity_curve,
        trades=trades,
        positions=positions_df,
        chain=chain,
    )


def _available_days(root: Path) -> list[int]:
    days: list[int] = []
    pattern = re.compile(rf"prices_round_{R3_ROUND}_day_(-?\d+)\.csv$")
    for path in root.iterdir():
        match = pattern.match(path.name)
        if match is not None:
            days.append(int(match.group(1)))
    return sorted(days)


def _raw_chain_for_day(
    root: Path,
    *,
    day: int,
    underlying_product: str,
    aux_product: str,
    option_products: tuple[str, ...],
) -> pd.DataFrame:
    price_path = root / f"prices_round_{R3_ROUND}_day_{day}.csv"
    if not price_path.exists():
        raise FileNotFoundError(f"missing Round 3 prices file: {price_path}")

    prices = pd.read_csv(price_path, sep=";")
    quotes = _best_quotes_from_prices(prices)
    if quotes.empty:
        return pd.DataFrame()

    underlying = quotes[quotes["product"] == underlying_product][
        ["timestamp", "mid"]
    ].rename(columns={"mid": "underlying_mid"})
    aux = quotes[quotes["product"] == aux_product][["timestamp", "mid"]].rename(
        columns={"mid": "aux_mid"}
    )
    options = quotes[quotes["product"].isin(option_products)].copy()
    if options.empty or underlying.empty:
        return pd.DataFrame()

    options = options.merge(underlying, on="timestamp", how="inner")
    if not aux.empty:
        options = options.merge(aux, on="timestamp", how="left")
    else:
        options["aux_mid"] = math.nan
    trade_lookup = _trade_lookup(root, day)
    rows: list[dict[str, object]] = []
    tte = r3_tte_for_day(day)
    for row in options.itertuples(index=False):
        product = str(row.product)
        strike = _strike_from_product(product)
        if strike is None:
            continue
        trade = trade_lookup.get((int(row.timestamp), product), {})
        rows.append(
            {
                "day": int(day),
                "timestamp": int(row.timestamp),
                "product": product,
                "underlying_mid": float(row.underlying_mid),
                "aux_mid": _number_or_none(row.aux_mid),
                "strike": int(strike),
                "side": R3_OPTION_SIDE,
                "tte": float(tte),
                "bid": float(row.bid),
                "ask": float(row.ask),
                "depth_bid": int(row.depth_bid),
                "depth_ask": int(row.depth_ask),
                "last_trade_price": trade.get("last_trade_price"),
                "last_trade_qty": trade.get("last_trade_qty"),
                "last_trade_side": trade.get("last_trade_side"),
            }
        )
    return pd.DataFrame(rows)


def _normalize_raw_chain(raw: pd.DataFrame, *, fit_smile: bool) -> pd.DataFrame:
    if fit_smile:
        metadata = raw[["day", "product"]].copy()
        aux_mid = (
            raw["aux_mid"].astype(float).to_numpy()
            if "aux_mid" in raw.columns
            else [math.nan] * len(raw)
        )
        chain = normalize_chain(raw)
        chain.insert(0, "day", metadata["day"].astype(int).to_numpy())
        chain.insert(2, "product", metadata["product"].astype(str).to_numpy())
        chain.insert(3, "aux_mid", aux_mid)
        return chain

    chain = raw.copy()
    chain["side"] = chain["side"].astype(str).str.upper()
    chain["mid"] = (chain["bid"].astype(float) + chain["ask"].astype(float)) / 2.0
    chain["spread"] = chain["ask"].astype(float) - chain["bid"].astype(float)
    chain["moneyness"] = (
        (chain["strike"].astype(float) / chain["underlying_mid"].astype(float))
        .apply(math.log)
        / chain["tte"].astype(float).pow(0.5)
    )
    chain["iv"] = float("nan")
    chain["smile_residual"] = float("nan")
    chain["theo_residual"] = float("nan")
    chain["last_trade_price"] = chain["last_trade_price"].astype("Int64")
    chain["last_trade_qty"] = chain["last_trade_qty"].astype("Int64")
    return chain


def _best_quotes_from_prices(prices: pd.DataFrame) -> pd.DataFrame:
    levels = _available_depth_levels(prices.columns)
    rows: list[dict[str, object]] = []
    for row in prices.itertuples(index=False):
        row_data = row._asdict()
        bids: list[tuple[int, int]] = []
        asks: list[tuple[int, int]] = []
        for level in levels:
            bid_price = _number_or_none(row_data.get(f"bid_price_{level}"))
            bid_volume = _number_or_none(row_data.get(f"bid_volume_{level}"))
            ask_price = _number_or_none(row_data.get(f"ask_price_{level}"))
            ask_volume = _number_or_none(row_data.get(f"ask_volume_{level}"))
            if bid_price is not None and bid_volume is not None:
                bids.append((int(bid_price), abs(int(bid_volume))))
            if ask_price is not None and ask_volume is not None:
                asks.append((int(ask_price), abs(int(ask_volume))))
        if not bids or not asks:
            continue
        best_bid = max(price for price, _vol in bids)
        best_ask = min(price for price, _vol in asks)
        depth_bid = sum(vol for price, vol in bids if price == best_bid)
        depth_ask = sum(vol for price, vol in asks if price == best_ask)
        csv_mid = _number_or_none(row_data.get("mid_price"))
        mid = float(csv_mid) if csv_mid is not None else (best_bid + best_ask) / 2.0
        rows.append(
            {
                "timestamp": int(row_data["timestamp"]),
                "product": str(row_data["product"]),
                "bid": float(best_bid),
                "ask": float(best_ask),
                "mid": mid,
                "depth_bid": int(depth_bid),
                "depth_ask": int(depth_ask),
            }
        )
    return pd.DataFrame(rows)


def _available_depth_levels(columns: pd.Index | list[str]) -> list[int]:
    names = {str(col) for col in columns}
    levels: set[int] = set()
    for name in names:
        match = _PRICE_LEVEL_PATTERN.fullmatch(name)
        if match is None:
            continue
        side = match.group(1)
        level = int(match.group(2))
        if f"{side}_volume_{level}" in names:
            levels.add(level)
    return sorted(levels)


def _trade_lookup(root: Path, day: int) -> dict[tuple[int, str], dict[str, object]]:
    trade_path = root / f"trades_round_{R3_ROUND}_day_{day}.csv"
    if not trade_path.exists():
        return {}
    trades = pd.read_csv(trade_path, sep=";")
    required = {"timestamp", "symbol", "price", "quantity"}
    if trades.empty or not required <= set(trades.columns):
        return {}
    lookup: dict[tuple[int, str], dict[str, object]] = {}
    for row in trades.sort_values("timestamp").itertuples(index=False):
        row_data = row._asdict()
        buyer = "" if pd.isna(row_data.get("buyer")) else str(row_data.get("buyer", ""))
        seller = "" if pd.isna(row_data.get("seller")) else str(row_data.get("seller", ""))
        side = "buy" if buyer else "sell" if seller else None
        lookup[(int(row_data["timestamp"]), str(row_data["symbol"]))] = {
            "last_trade_price": int(float(row_data["price"])),
            "last_trade_qty": int(float(row_data["quantity"])),
            "last_trade_side": side,
        }
    return lookup


def _apply_targets(
    tick: pd.DataFrame,
    *,
    targets: dict[str, int],
    positions: dict[str, int],
    cash: float,
    config: HistoricalOptionsBacktestConfig,
    trades: list[dict[str, object]],
    day: int,
    timestamp: int,
    strategy_name: str,
) -> float:
    quote_by_product = {str(row.product): row for row in tick.itertuples(index=False)}
    for product, raw_target in sorted(targets.items()):
        quote = quote_by_product.get(product)
        if quote is None:
            continue
        current = int(positions.get(product, 0))
        limit = _position_limit(product, config)
        target = max(-limit, min(limit, int(raw_target)))
        delta = target - current
        if delta == 0:
            continue

        if delta > 0:
            available = int(getattr(quote, "depth_ask"))
            qty = min(delta, config.max_trade_size, limit - current)
            if config.enforce_top_of_book_depth:
                qty = min(qty, available)
            if qty <= 0:
                continue
            price = float(getattr(quote, "ask"))
            cash -= price * qty
            positions[product] = current + qty
            side = "BUY"
        else:
            available = int(getattr(quote, "depth_bid"))
            qty = min(-delta, config.max_trade_size, limit + current)
            if config.enforce_top_of_book_depth:
                qty = min(qty, available)
            if qty <= 0:
                continue
            price = float(getattr(quote, "bid"))
            cash += price * qty
            positions[product] = current - qty
            side = "SELL"

        trades.append(
            {
                "day": day,
                "timestamp": timestamp,
                "strategy": strategy_name,
                "product": product,
                "side": side,
                "price": price,
                "quantity": int(qty),
                "position_after": int(positions[product]),
                "mid": float(getattr(quote, "mid")),
                "parity_edge": float(getattr(quote, "parity_edge")),
            }
        )
        if positions.get(product) == 0:
            positions.pop(product, None)
    return cash


def _mark_to_market(
    cash: float,
    positions: Mapping[str, int],
    tick: pd.DataFrame,
) -> float:
    mid_by_product = {
        str(row.product): float(row.mid) for row in tick.itertuples(index=False)
    }
    mtm = 0.0
    for product, qty in positions.items():
        mid = mid_by_product.get(product)
        if mid is not None:
            mtm += qty * mid
    return cash + mtm


def _position_limit(product: str, config: HistoricalOptionsBacktestConfig) -> int:
    if product == config.underlying_product:
        return int(config.underlying_limit)
    max_option = config.max_position_per_option
    return int(config.option_limit if max_option is None else min(config.option_limit, max_option))


def _summary(
    *,
    config: HistoricalOptionsBacktestConfig,
    strategy: HistoricalOptionsStrategy,
    chain_rows: int,
    day_pnl: dict[int, float],
    final_positions_by_day: dict[int, dict[str, int]],
    equity_curve: pd.DataFrame,
    trades: pd.DataFrame,
) -> dict[str, object]:
    total_pnl = float(sum(day_pnl.values()))
    return {
        "strategy": strategy.name,
        "data_dir": str(config.data_dir),
        "days": [int(day) for day in sorted(day_pnl)],
        "chain_rows": int(chain_rows),
        "total_pnl": total_pnl,
        "day_pnl": {str(day): float(pnl) for day, pnl in sorted(day_pnl.items())},
        "num_trades": int(len(trades)),
        "trade_volume": int(trades["quantity"].sum()) if not trades.empty else 0,
        "max_drawdown": _max_drawdown(equity_curve),
        "final_positions_by_day": {
            str(day): positions for day, positions in sorted(final_positions_by_day.items())
        },
        "config": _json_safe_config(config),
    }


def _json_safe_config(config: HistoricalOptionsBacktestConfig) -> dict[str, object]:
    payload = asdict(config)
    payload["data_dir"] = str(payload["data_dir"])
    if payload["days"] is not None:
        payload["days"] = [int(day) for day in payload["days"]]
    return payload


def _max_drawdown(equity_curve: pd.DataFrame) -> float:
    if equity_curve.empty or "total_pnl" not in equity_curve:
        return 0.0
    peak = equity_curve["total_pnl"].cummax()
    drawdown = peak - equity_curve["total_pnl"]
    return float(drawdown.max()) if not drawdown.empty else 0.0


def _strike_from_product(product: str) -> int | None:
    match = re.search(r"(\d+)(?!.*\d)", product)
    return int(match.group(1)) if match else None


def _number_or_none(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, str) and value.strip() == "":
        return None
    return float(value)


def _validate_config(config: HistoricalOptionsBacktestConfig) -> None:
    if config.max_trade_size <= 0:
        raise ValueError("max_trade_size must be positive")
    if config.option_limit <= 0:
        raise ValueError("option_limit must be positive")
    if config.underlying_limit <= 0:
        raise ValueError("underlying_limit must be positive")
    if config.max_position_per_option is not None and config.max_position_per_option <= 0:
        raise ValueError("max_position_per_option must be positive when provided")


_EQUITY_COLUMNS = [
    "day",
    "timestamp",
    "cash",
    "day_pnl",
    "total_pnl",
    "gross_position",
    "net_position",
]
_TRADES_COLUMNS = [
    "day",
    "timestamp",
    "strategy",
    "product",
    "side",
    "price",
    "quantity",
    "position_after",
    "mid",
    "parity_edge",
]
_POSITIONS_COLUMNS = ["day", "timestamp", "product", "position"]


def _empty_equity_curve() -> pd.DataFrame:
    return pd.DataFrame(columns=_EQUITY_COLUMNS)


def _empty_trades() -> pd.DataFrame:
    return pd.DataFrame(columns=_TRADES_COLUMNS)


def _empty_positions() -> pd.DataFrame:
    return pd.DataFrame(columns=_POSITIONS_COLUMNS)
