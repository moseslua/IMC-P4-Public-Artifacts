"""Round 3 canonical data loaders."""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.analyzer.options_pricer import (
    bs_charm,
    bs_gamma,
    bs_theta,
    bs_vanna,
    bs_vega,
    implied_vol_result,
)
from src.analyzer.r3.schemas import (
    CREATED_BY_VERSION,
    R3_MARKET_TAPE_COLUMNS,
    R3_OPTION_CHAIN_COLUMNS,
    R3_TRADE_COLUMNS,
    option_side,
    product_family,
    reorder_columns,
    strike_bucket,
    strike_from_product,
)
from src.options.r3 import (
    R3_AUX_PRODUCT,
    R3_OPTION_PRODUCTS,
    R3_ROUND,
    R3_UNDERLYING_PRODUCT,
    r3_tte_for_day,
)

_PRICE_FILE_RE = re.compile(rf"prices_round_{R3_ROUND}_day_(-?\d+)\.csv$")
_TRADE_FILE_RE = re.compile(rf"trades_round_{R3_ROUND}_day_(-?\d+)\.csv$")
_LEVELS = (1, 2, 3)


def resolve_data_dir(data_dir: str | Path | None = None) -> Path:
    """Resolve the repo-local R3 data directory."""
    candidates = [Path(data_dir)] if data_dir is not None else [Path("ROUND_3"), Path("data/raw/round-3")]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"Round 3 data directory not found; checked: {candidates}")


def available_days(data_dir: str | Path | None = None, *, kind: str = "prices") -> tuple[int, ...]:
    """Return sorted Round 3 days with price or trade files."""
    root = resolve_data_dir(data_dir)
    pattern = _PRICE_FILE_RE if kind == "prices" else _TRADE_FILE_RE
    days: list[int] = []
    for path in root.iterdir():
        match = pattern.match(path.name)
        if match is not None:
            days.append(int(match.group(1)))
    return tuple(sorted(days))


def _read_price_files(data_dir: str | Path | None, days: tuple[int, ...] | None) -> pd.DataFrame:
    root = resolve_data_dir(data_dir)
    selected = days if days is not None else available_days(root, kind="prices")
    frames: list[pd.DataFrame] = []
    for day in selected:
        path = root / f"prices_round_{R3_ROUND}_day_{day}.csv"
        if not path.exists():
            raise FileNotFoundError(f"missing Round 3 prices file: {path}")
        frame = pd.read_csv(path, sep=";")
        frame["day"] = int(day)
        frame["source_file"] = str(path)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _read_trade_files(data_dir: str | Path | None, days: tuple[int, ...] | None) -> pd.DataFrame:
    root = resolve_data_dir(data_dir)
    selected = days if days is not None else available_days(root, kind="prices")
    frames: list[pd.DataFrame] = []
    for day in selected:
        path = root / f"trades_round_{R3_ROUND}_day_{day}.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path, sep=";")
        frame["day"] = int(day)
        frame["source_file"] = str(path)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _numeric(series: pd.Series | None) -> pd.Series:
    if series is None:
        return pd.Series(dtype="float64")
    return pd.to_numeric(series, errors="coerce")


def _wall_price(row: pd.Series, side: str, *, min_qty: int) -> float:
    candidates: list[tuple[float, float]] = []
    for level in _LEVELS:
        price = row.get(f"{side}_price_{level}")
        volume = row.get(f"{side}_volume_{level}")
        if pd.isna(price) or pd.isna(volume):
            continue
        qty = abs(float(volume))
        if qty >= min_qty:
            candidates.append((float(price), qty))
    if not candidates:
        return math.nan
    # Match src.core.fair_value.wall_mid semantics: highest-volume qualifying wall.
    return max(candidates, key=lambda item: (item[1], item[0] if side == "bid" else -item[0]))[0]


def load_market_tape(
    data_dir: str | Path | None = None,
    *,
    days: tuple[int, ...] | None = None,
    wall_min_qty: int = 10,
) -> pd.DataFrame:
    """Load all-product R3 price books into the canonical market tape."""
    raw = _read_price_files(data_dir, days)
    if raw.empty:
        return pd.DataFrame(columns=R3_MARKET_TAPE_COLUMNS)

    df = raw.copy()
    for level in _LEVELS:
        for side in ("bid", "ask"):
            for kind in ("price", "volume"):
                col = f"{side}_{kind}_{level}"
                if col not in df.columns:
                    df[col] = np.nan
                df[col] = pd.to_numeric(df[col], errors="coerce")

    df["product"] = df["product"].astype(str)
    df["product_family"] = df["product"].map(product_family)
    df["strike"] = df["product"].map(strike_from_product).astype("Float64")
    df["strike_bucket"] = df["strike"].map(lambda value: strike_bucket(None if pd.isna(value) else int(value)))
    df.loc[df["product_family"] != "vev", "strike_bucket"] = pd.NA
    df["side"] = df["product"].map(option_side)

    bid_prices = df[[f"bid_price_{level}" for level in _LEVELS]]
    ask_prices = df[[f"ask_price_{level}" for level in _LEVELS]]
    df["best_bid"] = pd.to_numeric(df.get("bid_price_1"), errors="coerce").fillna(bid_prices.max(axis=1))
    df["best_ask"] = pd.to_numeric(df.get("ask_price_1"), errors="coerce").fillna(ask_prices.min(axis=1))

    mid_raw = pd.to_numeric(df.get("mid_price"), errors="coerce")
    synth_mid = (df["best_bid"] + df["best_ask"]) / 2.0
    df["mid"] = mid_raw.where(mid_raw.notna() & (mid_raw != 0), synth_mid)
    df["spread"] = df["best_ask"] - df["best_bid"]
    df["depth_bid_l1"] = pd.to_numeric(df["bid_volume_1"], errors="coerce").fillna(0).abs().astype("int64")
    df["depth_ask_l1"] = pd.to_numeric(df["ask_volume_1"], errors="coerce").fillna(0).abs().astype("int64")
    bid_vols = [pd.to_numeric(df[f"bid_volume_{level}"], errors="coerce").fillna(0).abs() for level in _LEVELS]
    ask_vols = [pd.to_numeric(df[f"ask_volume_{level}"], errors="coerce").fillna(0).abs() for level in _LEVELS]
    df["depth_bid_total_l3"] = sum(bid_vols).astype("int64")
    df["depth_ask_total_l3"] = sum(ask_vols).astype("int64")

    df["wall_bid_raw"] = df.apply(_wall_price, side="bid", min_qty=wall_min_qty, axis=1)
    df["wall_ask_raw"] = df.apply(_wall_price, side="ask", min_qty=wall_min_qty, axis=1)
    df["wall_mid_raw"] = np.where(
        df["wall_bid_raw"].notna() & df["wall_ask_raw"].notna(),
        (df["wall_bid_raw"] + df["wall_ask_raw"]) / 2.0,
        np.nan,
    )
    df["wall_mid_available"] = df["wall_mid_raw"].notna()
    if "profit_and_loss" not in df.columns:
        df["profit_and_loss"] = np.nan
    df["profit_and_loss"] = pd.to_numeric(df["profit_and_loss"], errors="coerce")
    df["created_by_version"] = CREATED_BY_VERSION

    return reorder_columns(df, R3_MARKET_TAPE_COLUMNS).sort_values(
        ["day", "timestamp", "product"]
    ).reset_index(drop=True)


def load_trades(data_dir: str | Path | None = None, *, days: tuple[int, ...] | None = None) -> pd.DataFrame:
    """Load raw R3 trades into the canonical trade table."""
    raw = _read_trade_files(data_dir, days)
    if raw.empty:
        return pd.DataFrame(columns=R3_TRADE_COLUMNS)
    df = raw.copy()
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce").astype("int64")
    df["symbol"] = df["symbol"].astype(str)
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(0).astype("int64")
    df["buyer"] = df.get("buyer", "").fillna("").astype(str)
    df["seller"] = df.get("seller", "").fillna("").astype(str)
    df["aggressor_side"] = np.where(
        df["buyer"].ne(""),
        "buy",
        np.where(df["seller"].ne(""), "sell", "unknown"),
    )
    df["is_fresh"] = True
    df["sequence"] = df.groupby(["day", "timestamp", "symbol"]).cumcount().astype("int64")
    return reorder_columns(df, R3_TRADE_COLUMNS).sort_values(
        ["day", "timestamp", "symbol", "sequence"]
    ).reset_index(drop=True)


def load_option_chain_view(
    data_dir: str | Path | None = None,
    *,
    days: tuple[int, ...] | None = None,
    market_tape: pd.DataFrame | None = None,
    trades: pd.DataFrame | None = None,
    fit_smile: bool = True,
) -> pd.DataFrame:
    """Build the derived options-only chain view from the all-product tape."""
    tape = market_tape if market_tape is not None else load_market_tape(data_dir, days=days)
    if tape.empty:
        return pd.DataFrame(columns=R3_OPTION_CHAIN_COLUMNS)
    trade_df = trades if trades is not None else load_trades(data_dir, days=days)

    options = tape[tape["product"].isin(R3_OPTION_PRODUCTS)].copy()
    if options.empty:
        return pd.DataFrame(columns=R3_OPTION_CHAIN_COLUMNS)
    underlying = tape[tape["product"] == R3_UNDERLYING_PRODUCT][
        ["day", "timestamp", "mid"]
    ].rename(columns={"mid": "underlying_mid"})
    aux = tape[tape["product"] == R3_AUX_PRODUCT][["day", "timestamp", "mid"]].rename(
        columns={"mid": "aux_mid"}
    )
    options = options.merge(underlying, on=["day", "timestamp"], how="left")
    options = options.merge(aux, on=["day", "timestamp"], how="left")
    options["tte"] = options["day"].map(lambda d: r3_tte_for_day(int(d)))
    options["bid"] = options["best_bid"]
    options["ask"] = options["best_ask"]
    options["depth_bid"] = options["depth_bid_l1"]
    options["depth_ask"] = options["depth_ask_l1"]
    options["intrinsic"] = (options["underlying_mid"] - options["strike"].astype(float)).clip(lower=0.0)
    options["time_value"] = options["mid"] - options["intrinsic"]
    options["parity_edge"] = options["mid"] + options["strike"].astype(float) - options["underlying_mid"]
    options["moneyness"] = np.log(options["strike"].astype(float) / options["underlying_mid"]) / np.sqrt(
        options["tte"].clip(lower=1e-12)
    )

    trade_lookup: dict[tuple[int, int, str], pd.Series] = {}
    if trade_df is not None and not trade_df.empty:
        for row in trade_df.sort_values(["day", "timestamp", "symbol", "sequence"]).itertuples(index=False):
            trade_lookup[(int(row.day), int(row.timestamp), str(row.symbol))] = row

    ivs: list[float | None] = []
    statuses: list[str] = []
    iterations: list[int] = []
    low_vega: list[bool] = []
    boundary: list[bool] = []
    price_error: list[float | None] = []
    deltas: list[float] = []
    gammas: list[float] = []
    thetas: list[float] = []
    vegas: list[float] = []
    vannas: list[float] = []
    charms: list[float] = []
    last_prices: list[int | None] = []
    last_qtys: list[int | None] = []
    last_sides: list[str | None] = []

    for row in options.itertuples(index=False):
        S = float(row.underlying_mid) if pd.notna(row.underlying_mid) else math.nan
        K = float(row.strike)
        T = float(row.tte)
        price = float(row.mid)
        result = implied_vol_result(price, S=S, K=K, T=T)
        sigma = result.sigma
        ivs.append(sigma)
        statuses.append(result.status)
        iterations.append(result.iterations)
        low_vega.append(result.low_vega)
        boundary.append(result.boundary)
        price_error.append(result.price_error)
        if sigma is None or not math.isfinite(S):
            deltas.append(math.nan)
            gammas.append(math.nan)
            thetas.append(math.nan)
            vegas.append(math.nan)
            vannas.append(math.nan)
            charms.append(math.nan)
        else:
            from src.analyzer.options_pricer import bs_call

            _, delta = bs_call(S, K, T, sigma)
            deltas.append(delta)
            gammas.append(bs_gamma(S, K, T, sigma))
            thetas.append(bs_theta(S, K, T, sigma, side="C"))
            vegas.append(bs_vega(S, K, T, sigma))
            vannas.append(bs_vanna(S, K, T, sigma))
            charms.append(bs_charm(S, K, T, sigma, side="C"))
        trade = trade_lookup.get((int(row.day), int(row.timestamp), str(row.product)))
        last_prices.append(None if trade is None else int(float(trade.price)))
        last_qtys.append(None if trade is None else int(trade.quantity))
        last_sides.append(None if trade is None else str(trade.aggressor_side))

    options["iv"] = ivs
    options["iv_solver_status"] = statuses
    options["iv_iterations"] = iterations
    options["iv_low_vega"] = low_vega
    options["iv_boundary"] = boundary
    options["iv_price_error"] = price_error
    options["delta"] = deltas
    options["gamma"] = gammas
    options["theta"] = thetas
    options["vega"] = vegas
    options["vanna"] = vannas
    options["charm"] = charms
    options["last_trade_price"] = last_prices
    options["last_trade_qty"] = pd.Series(last_qtys, dtype="Int64")
    options["last_trade_side"] = last_sides
    options["smile_residual"] = np.nan
    options["fit_quality"] = np.nan

    if fit_smile:
        options = _add_smile_residuals(options)
    return reorder_columns(options, R3_OPTION_CHAIN_COLUMNS).sort_values(
        ["day", "timestamp", "strike"]
    ).reset_index(drop=True)


def _add_smile_residuals(chain: pd.DataFrame) -> pd.DataFrame:
    out = chain.copy()
    if "moneyness" not in out.columns:
        out["moneyness"] = np.log(out["strike"].astype(float) / out["underlying_mid"]) / np.sqrt(out["tte"].clip(lower=1e-12))
    residuals = pd.Series(np.nan, index=out.index, dtype="float64")
    fit_quality = pd.Series(np.nan, index=out.index, dtype="float64")
    for (_, _), grp in out.dropna(subset=["iv", "moneyness"]).groupby(["day", "timestamp"]):
        clean = grp[np.isfinite(grp["iv"]) & np.isfinite(grp["moneyness"])]
        if len(clean) < 3:
            continue
        coeffs = np.polyfit(clean["moneyness"], clean["iv"], 2)
        pred = np.polyval(coeffs, clean["moneyness"])
        ss_res = float(np.sum((clean["iv"] - pred) ** 2))
        ss_tot = float(np.sum((clean["iv"] - clean["iv"].mean()) ** 2))
        r2 = 1.0 if ss_tot < 1e-12 and ss_res < 1e-12 else 0.0 if ss_tot < 1e-12 else 1.0 - ss_res / ss_tot
        residuals.loc[clean.index] = clean["iv"] - pred
        fit_quality.loc[clean.index] = r2
    out["smile_residual"] = residuals
    out["fit_quality"] = fit_quality
    return out
