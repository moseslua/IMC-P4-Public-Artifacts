"""Leak-safe feature generation for Round 3 research tables."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.analyzer.r3.events import detect_tail_zero_flow_events
from src.analyzer.r3.loaders import load_market_tape, load_option_chain_view, load_trades
from src.analyzer.r3.schemas import R3_FEATURE_KEY_COLUMNS


def _rolling_z(series: pd.Series, window: int) -> pd.Series:
    mean = series.rolling(window, min_periods=max(3, window // 5)).mean()
    std = series.rolling(window, min_periods=max(3, window // 5)).std(ddof=0)
    return (series - mean) / std.replace(0, np.nan)


def _wma(series: pd.Series, window: int) -> pd.Series:
    weights = np.arange(1, window + 1, dtype=float)

    def calc(values: np.ndarray) -> float:
        if len(values) != window:
            return math.nan
        return float(np.dot(values, weights) / weights.sum())

    return series.rolling(window, min_periods=window).apply(calc, raw=True)


def _tsf(series: pd.Series, window: int) -> pd.Series:
    x = np.arange(window, dtype=float)

    def forecast(values: np.ndarray) -> float:
        if len(values) != window or not np.isfinite(values).all():
            return math.nan
        slope, intercept = np.polyfit(x, values, 1)
        return float(intercept + slope * window)

    return series.rolling(window, min_periods=window).apply(forecast, raw=True)


def _rolling_autocorr(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window, min_periods=max(5, window // 3)).corr(series.shift(1))


def _trade_volume_features(market_tape: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    base = market_tape[["day", "timestamp", "product", "mid"]].copy()
    if trades.empty:
        base["trade_volume"] = 0.0
        base["trade_vwap"] = np.nan
        return base[["day", "timestamp", "product", "trade_volume", "trade_vwap"]]
    agg = (
        trades.assign(notional=trades["price"] * trades["quantity"])
        .groupby(["day", "timestamp", "symbol"], as_index=False)
        .agg(trade_volume=("quantity", "sum"), trade_notional=("notional", "sum"))
        .rename(columns={"symbol": "product"})
    )
    joined = base.merge(agg, on=["day", "timestamp", "product"], how="left")
    joined["trade_volume"] = joined["trade_volume"].fillna(0.0)
    joined["trade_notional"] = joined["trade_notional"].fillna(0.0)
    joined = joined.sort_values(["day", "product", "timestamp"]).reset_index(drop=True)
    cum_qty = joined.groupby(["day", "product"])["trade_volume"].cumsum()
    cum_notional = joined.groupby(["day", "product"])["trade_notional"].cumsum()
    joined["trade_vwap"] = (cum_notional / cum_qty.replace(0, np.nan)).groupby(
        [joined["day"], joined["product"]]
    ).ffill()
    return joined[["day", "timestamp", "product", "trade_volume", "trade_vwap"]]


def _tail_zero_state_features(
    market_tape: pd.DataFrame,
    trades: pd.DataFrame,
    *,
    hot_ticks: int = 50,
    cooling_ticks: int = 100,
) -> pd.DataFrame:
    base = (
        market_tape[["day", "timestamp"]]
        .drop_duplicates()
        .sort_values(["day", "timestamp"])
        .reset_index(drop=True)
    )
    columns = [
        "day",
        "timestamp",
        "tail_zero_event",
        "tail_zero_event_strength",
        "tail_zero_last_strength",
        "tail_zero_linked_count",
        "tail_zero_last_linked_count",
        "tail_zero_tail_qty",
        "tail_zero_age_ticks",
        "tail_zero_hot",
        "tail_zero_cooling",
        "tail_zero_recent",
        "tail_zero_window",
    ]
    if base.empty:
        return pd.DataFrame(columns=columns)

    events = detect_tail_zero_flow_events(trades)
    if events.empty:
        base["tail_zero_event"] = False
        base["tail_zero_event_strength"] = 0.0
        base["tail_zero_last_strength"] = 0.0
        base["tail_zero_linked_count"] = 0
        base["tail_zero_last_linked_count"] = 0
        base["tail_zero_tail_qty"] = 0.0
        base["tail_zero_age_ticks"] = np.nan
        base["tail_zero_hot"] = False
        base["tail_zero_cooling"] = False
        base["tail_zero_recent"] = False
        base["tail_zero_window"] = "none"
        return base[columns]

    event_stats = events[
        [
            "day",
            "timestamp",
            "strength",
            "tail_zero_linked_count",
            "tail_zero_tail_qty",
        ]
    ].rename(
        columns={
            "strength": "tail_zero_event_strength",
            "tail_zero_linked_count": "tail_zero_linked_count",
            "tail_zero_tail_qty": "tail_zero_tail_qty",
        }
    )
    merged = base.merge(event_stats, on=["day", "timestamp"], how="left")
    merged["tail_zero_event"] = merged["tail_zero_event_strength"].notna()
    merged["tail_zero_event_strength"] = pd.to_numeric(
        merged["tail_zero_event_strength"], errors="coerce"
    ).fillna(0.0)
    merged["tail_zero_linked_count"] = pd.to_numeric(
        merged["tail_zero_linked_count"], errors="coerce"
    ).fillna(0).astype("int64")
    merged["tail_zero_tail_qty"] = pd.to_numeric(
        merged["tail_zero_tail_qty"], errors="coerce"
    ).fillna(0.0)

    state_frames: list[pd.DataFrame] = []
    for _, grp in merged.groupby("day", sort=False):
        g = grp.sort_values("timestamp").copy()
        ages: list[float] = []
        last_strengths: list[float] = []
        last_linked_counts: list[int] = []
        hot_values: list[bool] = []
        cooling_values: list[bool] = []
        recent_values: list[bool] = []
        windows: list[str] = []
        last_age: float | None = None
        last_strength = 0.0
        last_linked_count = 0
        for row in g.itertuples(index=False):
            if bool(row.tail_zero_event):
                last_age = 0.0
                last_strength = float(row.tail_zero_event_strength)
                last_linked_count = int(row.tail_zero_linked_count)
            elif last_age is not None:
                last_age += 1.0

            age = math.nan if last_age is None else last_age
            hot = bool(math.isfinite(age) and age <= hot_ticks)
            cooling = bool(math.isfinite(age) and hot_ticks < age <= cooling_ticks)
            recent = hot or cooling
            if not math.isfinite(age):
                window = "none"
            elif hot:
                window = "hot"
            elif cooling:
                window = "cooling"
            else:
                window = "expired"
            ages.append(age)
            last_strengths.append(last_strength if recent else 0.0)
            last_linked_counts.append(last_linked_count if recent else 0)
            hot_values.append(hot)
            cooling_values.append(cooling)
            recent_values.append(recent)
            windows.append(window)
        g["tail_zero_age_ticks"] = ages
        g["tail_zero_last_strength"] = last_strengths
        g["tail_zero_last_linked_count"] = last_linked_counts
        g["tail_zero_hot"] = hot_values
        g["tail_zero_cooling"] = cooling_values
        g["tail_zero_recent"] = recent_values
        g["tail_zero_window"] = windows
        state_frames.append(g)
    return pd.concat(state_frames, ignore_index=True)[columns]


def _add_cross_product_lag_features(features: pd.DataFrame) -> pd.DataFrame:
    """Attach explicit trailing cross-product lag features to every row."""
    if features.empty:
        return features
    keys = ["day", "timestamp"]
    pivot_mid = features.pivot_table(index=keys, columns="product", values="mid", aggfunc="last").sort_index()
    pivot_ret = (
        features.pivot_table(index=keys, columns="product", values="return_1", aggfunc="last")
        .sort_index()
        .reindex(pivot_mid.index)
    )
    cross = pivot_mid.reset_index()
    for product, prefix in (
        ("VELVETFRUIT_EXTRACT", "ve"),
        ("HYDROGEL_PACK", "hydrogel"),
        ("VEV_5000", "vev_5000"),
        ("VEV_5100", "vev_5100"),
        ("VEV_5200", "vev_5200"),
        ("VEV_5300", "vev_5300"),
    ):
        if product not in pivot_mid.columns:
            continue
        cross[f"cross_{prefix}_mid"] = pivot_mid[product].to_numpy()
        for lag in (1, 5, 10):
            cross[f"cross_{prefix}_return_1_lag{lag}"] = (
                pivot_ret[product].groupby(level=0).shift(lag).to_numpy()
            )
    out = features.merge(cross, on=keys, how="left")
    if "cross_ve_mid" in out.columns:
        out["distance_from_ve_mid"] = pd.to_numeric(out["mid"], errors="coerce") - pd.to_numeric(
            out["cross_ve_mid"], errors="coerce"
        )
    if "cross_hydrogel_mid" in out.columns:
        out["distance_from_hydrogel_mid"] = pd.to_numeric(out["mid"], errors="coerce") - pd.to_numeric(
            out["cross_hydrogel_mid"], errors="coerce"
        )
    return out


def build_book_features(
    market_tape: pd.DataFrame,
    *,
    trades: pd.DataFrame | None = None,
    option_chain: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build trailing-only features keyed by day/timestamp/product."""
    if market_tape.empty:
        return pd.DataFrame(columns=R3_FEATURE_KEY_COLUMNS)
    df = market_tape.sort_values(["day", "product", "timestamp"]).reset_index(drop=True).copy()
    trade_df = trades if trades is not None else pd.DataFrame()
    vol_features = _trade_volume_features(df, trade_df)
    df = df.merge(vol_features, on=["day", "timestamp", "product"], how="left")
    tail_zero_features = _tail_zero_state_features(df, trade_df)
    df = df.merge(tail_zero_features, on=["day", "timestamp"], how="left")

    feature_frames: list[pd.DataFrame] = []
    for (_, _), grp in df.groupby(["day", "product"], sort=False):
        g = grp.sort_values("timestamp").copy()
        mid = pd.to_numeric(g["mid"], errors="coerce")
        spread = pd.to_numeric(g["spread"], errors="coerce")
        ret1 = mid.diff()
        g["return_1"] = ret1
        for horizon in (2, 5, 10, 20, 50, 100):
            g[f"return_{horizon}"] = mid.diff(horizon)
        g["spread_z_50"] = _rolling_z(spread, 50)
        depth_bid = pd.to_numeric(g["depth_bid_total_l3"], errors="coerce").fillna(0)
        depth_ask = pd.to_numeric(g["depth_ask_total_l3"], errors="coerce").fillna(0)
        g["order_book_imbalance"] = (depth_bid - depth_ask) / (depth_bid + depth_ask).replace(0, np.nan)
        g["depth_imbalance_l1"] = (
            pd.to_numeric(g["depth_bid_l1"], errors="coerce").fillna(0)
            - pd.to_numeric(g["depth_ask_l1"], errors="coerce").fillna(0)
        ) / (
            pd.to_numeric(g["depth_bid_l1"], errors="coerce").fillna(0)
            + pd.to_numeric(g["depth_ask_l1"], errors="coerce").fillna(0)
        ).replace(0, np.nan)
        g["wall_mid_ffill"] = pd.to_numeric(g["wall_mid_raw"], errors="coerce").ffill()
        valid_wall = pd.to_numeric(g["wall_mid_raw"], errors="coerce").notna()
        ages: list[int | None] = []
        age: int | None = None
        for valid in valid_wall:
            age = 0 if valid else None if age is None else age + 1
            ages.append(age)
        g["wall_mid_age_ticks"] = pd.Series(ages, index=g.index, dtype="float64")
        g["wall_mid_is_carried"] = g["wall_mid_age_ticks"].fillna(0.0).gt(0)
        g["distance_from_wall_mid"] = mid - g["wall_mid_ffill"]

        g["ema5"] = mid.ewm(span=5, adjust=False, min_periods=1).mean()
        g["ema10"] = mid.ewm(span=10, adjust=False, min_periods=1).mean()
        g["ema30"] = mid.ewm(span=30, adjust=False, min_periods=1).mean()
        g["ma10"] = mid.rolling(10, min_periods=3).mean()
        g["ma30"] = mid.rolling(30, min_periods=5).mean()
        g["wma10"] = _wma(mid, 10)
        ema10 = g["ema10"]
        ema_ema10 = ema10.ewm(span=10, adjust=False, min_periods=1).mean()
        g["dema10"] = 2 * ema10 - ema_ema10
        ema_ema_ema10 = ema_ema10.ewm(span=10, adjust=False, min_periods=1).mean()
        g["tema10"] = 3 * ema10 - 3 * ema_ema10 + ema_ema_ema10
        g["dma5_30"] = g["ma10"] - g["ma30"]
        g["tma10"] = mid.rolling(5, min_periods=3).mean().rolling(5, min_periods=3).mean()
        g["tsf10"] = _tsf(mid, 10)
        g["rolling_vol_30"] = ret1.rolling(30, min_periods=5).std(ddof=0)
        book_high = g[[f"ask_price_{level}" for level in (1, 2, 3) if f"ask_price_{level}" in g]].max(axis=1)
        book_low = g[[f"bid_price_{level}" for level in (1, 2, 3) if f"bid_price_{level}" in g]].min(axis=1)
        g["bar_range"] = book_high - book_low
        g["atr_30"] = g["bar_range"].rolling(30, min_periods=5).mean()
        g["volume_z_50"] = _rolling_z(g["trade_volume"], 50)
        g["distance_from_vwap"] = mid - g["trade_vwap"]
        g["distance_from_rolling_mean_30"] = mid - g["ma30"]
        g["ma_slope_10"] = g["ma10"].diff()
        g["ma_spread_10_30"] = g["ma10"] - g["ma30"]
        g["rolling_return_autocorr_50"] = _rolling_autocorr(ret1, 50)
        g["time_bucket"] = (g["timestamp"] // 10_000).astype("int64")
        g["session_flag"] = "single_session"
        g["overnight_gap"] = np.nan
        feature_frames.append(g)

    features = _add_cross_product_lag_features(pd.concat(feature_frames, ignore_index=True))
    if option_chain is not None and not option_chain.empty:
        opt_cols = [
            "day",
            "timestamp",
            "product",
            "moneyness",
            "intrinsic",
            "time_value",
            "parity_edge",
            "iv",
            "iv_solver_status",
            "iv_low_vega",
            "iv_boundary",
            "delta",
            "gamma",
            "theta",
            "vega",
            "vanna",
            "charm",
            "smile_residual",
            "fit_quality",
        ]
        features = features.merge(
            option_chain[[col for col in opt_cols if col in option_chain.columns]],
            on=["day", "timestamp", "product"],
            how="left",
        )
    return features.sort_values(["day", "timestamp", "product"]).reset_index(drop=True)


def build_features_from_round3(data_dir: str | None = None, *, days: tuple[int, ...] | None = None) -> pd.DataFrame:
    """Load R3 data and build the feature table in one call."""
    tape = load_market_tape(data_dir, days=days)
    trades = load_trades(data_dir, days=days)
    chain = load_option_chain_view(data_dir, days=days, market_tape=tape, trades=trades)
    return build_book_features(tape, trades=trades, option_chain=chain)
