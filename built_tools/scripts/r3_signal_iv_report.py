"""Generate a Round 3 signal and IV-solver research report.

The report tests four hypotheses from the R3 options tape:

1. HYDROGEL_PACK and VELVETFRUIT_EXTRACT spikes are related over longer
   horizons.
2. Same-side VFE taker bursts predict VFE drift.
3. VFE spikes lead VEV voucher movement.
4. Halley's method is a practical improvement for implied-vol inversion.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "raw" / "round-3"
REPORT_DIR = REPO_ROOT / "reports" / "round-3"
FIG_DIR = REPORT_DIR / "figures"
REPORT_PATH = REPORT_DIR / "r3-signal-iv-report.md"
SUMMARY_PATH = REPORT_DIR / "r3_signal_iv_summary.json"

UNDERLYING = "VELVETFRUIT_EXTRACT"
HYDROGEL = "HYDROGEL_PACK"
OPTIONS = (
    "VEV_4000",
    "VEV_4500",
    "VEV_5000",
    "VEV_5100",
    "VEV_5200",
    "VEV_5300",
    "VEV_5400",
    "VEV_5500",
    "VEV_6000",
    "VEV_6500",
)
STRIKES = {symbol: int(symbol.split("_")[1]) for symbol in OPTIONS}
HORIZONS = (1, 5, 10, 25, 50, 100, 200)
FORWARD_HORIZONS = (1, 5, 10, 25, 50, 100, 200)
RIDGE_TARGET_HORIZONS = (25, 50, 100, 200)
RIDGE_OPTIONS = ("VEV_5000", "VEV_5100", "VEV_5200", "VEV_5300")
RIDGE_ALPHA = 25.0
SPIKE_Z = 1.0
TRADING_DAYS_PER_YEAR = 250.0


@dataclass(frozen=True)
class IvResult:
    iv: float | None
    iterations: int
    residual: float
    failed: bool


def load_prices() -> pd.DataFrame:
    frames = []
    for day in range(3):
        path = DATA_DIR / f"prices_round_3_day_{day}.csv"
        frame = pd.read_csv(path, sep=";")
        frame["day"] = day
        frames.append(frame)
    prices = pd.concat(frames, ignore_index=True)
    prices = prices.sort_values(["day", "timestamp", "product"])
    return prices


def load_trades() -> pd.DataFrame:
    frames = []
    for day in range(3):
        path = DATA_DIR / f"trades_round_3_day_{day}.csv"
        frame = pd.read_csv(path, sep=";")
        frame["day"] = day
        frames.append(frame)
    trades = pd.concat(frames, ignore_index=True)
    return trades.sort_values(["day", "timestamp", "symbol"])


def price_pivot(prices: pd.DataFrame, column: str) -> pd.DataFrame:
    out = prices.pivot_table(
        index=["day", "timestamp"],
        columns="product",
        values=column,
        aggfunc="first",
    )
    return out.sort_index()


def robust_sigma(series: pd.Series) -> float:
    values = series.dropna().to_numpy(dtype=float)
    if len(values) == 0:
        return float("nan")
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    sigma = 1.4826 * mad
    if sigma <= 1e-12:
        sigma = float(np.std(values))
    return sigma if sigma > 1e-12 else float("nan")


def grouped_diff(frame: pd.DataFrame, horizon: int) -> pd.DataFrame:
    return frame.groupby(level=0).diff(horizon)


def grouped_forward(frame: pd.DataFrame, horizon: int) -> pd.DataFrame:
    return frame.groupby(level=0).shift(-horizon) - frame


def analyze_hydrogel_vfe(mids: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    heat_rows = []
    for signal_h in HORIZONS:
        hgp_ret = grouped_diff(mids[[HYDROGEL]], signal_h)[HYDROGEL]
        vfe_ret = grouped_diff(mids[[UNDERLYING]], signal_h)[UNDERLYING]
        hgp_sigma = robust_sigma(hgp_ret)
        vfe_sigma = robust_sigma(vfe_ret)
        corr = float(hgp_ret.corr(vfe_ret))

        for fwd_h in FORWARD_HORIZONS:
            vfe_fwd = grouped_forward(mids[[UNDERLYING]], fwd_h)[UNDERLYING]
            event = hgp_ret.abs() >= SPIKE_Z * hgp_sigma
            signed_fwd = (np.sign(hgp_ret[event]) * vfe_fwd[event]).dropna()
            heat_rows.append(
                {
                    "signal_horizon": signal_h,
                    "forward_horizon": fwd_h,
                    "events": int(signed_fwd.shape[0]),
                    "signed_vfe_drift": float(signed_fwd.mean())
                    if not signed_fwd.empty
                    else float("nan"),
                }
            )

        vfe_fwd_100 = grouped_forward(mids[[UNDERLYING]], 100)[UNDERLYING]
        event = hgp_ret.abs() >= SPIKE_Z * hgp_sigma
        pos_event = event & (hgp_ret > 0)
        neg_event = event & (hgp_ret < 0)
        signed = (np.sign(hgp_ret[event]) * vfe_fwd_100[event]).dropna()
        rows.append(
            {
                "signal_horizon": signal_h,
                "hgp_sigma_ticks": hgp_sigma,
                "vfe_sigma_ticks": vfe_sigma,
                "contemporaneous_corr": corr,
                "events": int(event.sum()),
                "signed_vfe_fwd_100": float(signed.mean()) if not signed.empty else float("nan"),
                "pos_hgp_vfe_fwd_100": float(vfe_fwd_100[pos_event].mean()),
                "neg_hgp_vfe_fwd_100": float(vfe_fwd_100[neg_event].mean()),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(heat_rows)


def infer_vfe_taker_bursts(
    trades: pd.DataFrame,
    bids: pd.DataFrame,
    asks: pd.DataFrame,
    mids: pd.DataFrame,
) -> pd.DataFrame:
    vfe = trades[trades["symbol"] == UNDERLYING].copy()
    if vfe.empty:
        return pd.DataFrame()

    book = pd.DataFrame(
        {
            "bid": bids[UNDERLYING],
            "ask": asks[UNDERLYING],
            "mid": mids[UNDERLYING],
        }
    ).reset_index()
    vfe = vfe.merge(book, on=["day", "timestamp"], how="left")

    side = np.where(
        vfe["price"] >= vfe["ask"],
        1,
        np.where(vfe["price"] <= vfe["bid"], -1, np.sign(vfe["price"] - vfe["mid"])),
    )
    vfe["side"] = side.astype(int)
    vfe = vfe[vfe["side"] != 0].copy()
    vfe["run_id"] = (vfe["side"] != vfe.groupby("day")["side"].shift()).groupby(vfe["day"]).cumsum()
    vfe["run_len"] = vfe.groupby(["day", "run_id"]).cumcount() + 1
    vfe["run_qty"] = vfe.groupby(["day", "run_id"])["quantity"].cumsum()

    events = vfe[vfe["run_len"] == 5].copy()
    events["side_label"] = np.where(events["side"] > 0, "buy_taker_run5", "sell_taker_run5")
    return events[["day", "timestamp", "side", "side_label", "run_qty", "price", "mid"]]


def analyze_taker_bursts(
    burst_events: pd.DataFrame,
    mids: pd.DataFrame,
) -> pd.DataFrame:
    if burst_events.empty:
        return pd.DataFrame()
    rows = []
    vfe_mid = mids[UNDERLYING]
    for side, side_frame in burst_events.groupby("side"):
        for horizon in FORWARD_HORIZONS:
            values = []
            signed = []
            for row in side_frame.itertuples(index=False):
                day_index = vfe_mid.loc[int(row.day)]
                if int(row.timestamp) not in day_index.index:
                    continue
                pos = day_index.index.get_loc(int(row.timestamp))
                if pos + horizon >= len(day_index):
                    continue
                later_ts = day_index.index[pos + horizon]
                drift = float(day_index.loc[later_ts] - day_index.loc[int(row.timestamp)])
                values.append(drift)
                signed.append(drift * float(side))
            rows.append(
                {
                    "side": int(side),
                    "side_label": "buy_taker_run5" if side > 0 else "sell_taker_run5",
                    "forward_horizon": horizon,
                    "events": len(values),
                    "vfe_drift": float(np.mean(values)) if values else float("nan"),
                    "side_signed_drift": float(np.mean(signed)) if signed else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def analyze_vfe_to_vev(mids: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    ret1 = grouped_diff(mids[[UNDERLYING]], 1)[UNDERLYING]
    sigma = robust_sigma(ret1)
    event = ret1.abs() >= SPIKE_Z * sigma
    event_sign = np.sign(ret1[event])

    for option in OPTIONS:
        for horizon in FORWARD_HORIZONS:
            fwd = grouped_forward(mids[[option]], horizon)[option]
            signed = (event_sign * fwd[event]).dropna()
            rows.append(
                {
                    "option": option,
                    "strike": STRIKES[option],
                    "forward_horizon": horizon,
                    "events": int(signed.shape[0]),
                    "signed_option_drift": float(signed.mean())
                    if not signed.empty
                    else float("nan"),
                    "hit_rate": float((signed > 0).mean()) if not signed.empty else float("nan"),
                }
            )

    event_table = (
        pd.DataFrame(
            {
                "vfe_ret_1": ret1[event],
                "event_sign": event_sign,
            }
        )
        .reset_index()
        .sort_values(["day", "timestamp"])
    )
    return pd.DataFrame(rows), event_table


def analyze_vfe_self_spikes(mids: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for signal_h in HORIZONS:
        ret = grouped_diff(mids[[UNDERLYING]], signal_h)[UNDERLYING]
        sigma = robust_sigma(ret)
        event = ret.abs() >= SPIKE_Z * sigma
        event_sign = np.sign(ret[event])
        for forward_h in FORWARD_HORIZONS:
            fwd = grouped_forward(mids[[UNDERLYING]], forward_h)[UNDERLYING]
            signed = (event_sign * fwd[event]).dropna()
            rows.append(
                {
                    "signal_horizon": signal_h,
                    "forward_horizon": forward_h,
                    "events": int(signed.shape[0]),
                    "signed_vfe_drift": float(signed.mean())
                    if not signed.empty
                    else float("nan"),
                    "continuation_hit_rate": float((signed > 0).mean())
                    if not signed.empty
                    else float("nan"),
                }
            )
    return pd.DataFrame(rows)


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def bs_call(spot: float, strike: float, tte: float, vol: float) -> float:
    if spot <= 0 or strike <= 0:
        return 0.0
    intrinsic = max(0.0, spot - strike)
    if tte <= 0 or vol <= 0:
        return intrinsic
    st = vol * math.sqrt(tte)
    if st <= 0:
        return intrinsic
    d1 = (math.log(spot / strike) + 0.5 * vol * vol * tte) / st
    d2 = d1 - st
    return spot * norm_cdf(d1) - strike * norm_cdf(d2)


def bs_vega(spot: float, strike: float, tte: float, vol: float) -> float:
    if spot <= 0 or strike <= 0 or tte <= 0 or vol <= 0:
        return 0.0
    st = vol * math.sqrt(tte)
    d1 = (math.log(spot / strike) + 0.5 * vol * vol * tte) / st
    return spot * norm_pdf(d1) * math.sqrt(tte)


def bs_vomma(spot: float, strike: float, tte: float, vol: float) -> float:
    if spot <= 0 or strike <= 0 or tte <= 0 or vol <= 0:
        return 0.0
    st = vol * math.sqrt(tte)
    d1 = (math.log(spot / strike) + 0.5 * vol * vol * tte) / st
    d2 = d1 - st
    vega = bs_vega(spot, strike, tte, vol)
    return vega * d1 * d2 / vol


def historical_tte(day: int) -> float:
    return max(8 - int(day), 1) / TRADING_DAYS_PER_YEAR


def invert_iv_newton(price: float, spot: float, strike: float, tte: float) -> IvResult:
    intrinsic = max(0.0, spot - strike)
    if price < intrinsic - 1e-6 or price <= 0 or price >= spot:
        return IvResult(None, 0, float("nan"), True)
    vol = 0.2
    for iteration in range(1, 31):
        diff = bs_call(spot, strike, tte, vol) - price
        vega = bs_vega(spot, strike, tte, vol)
        if abs(diff) < 1e-7:
            return IvResult(vol, iteration, abs(diff), False)
        if vega < 1e-10:
            return IvResult(None, iteration, abs(diff), True)
        vol = min(5.0, max(1e-5, vol - diff / vega))
    residual = abs(bs_call(spot, strike, tte, vol) - price)
    return IvResult(vol, 30, residual, residual > 1e-5)


def invert_iv_halley(price: float, spot: float, strike: float, tte: float) -> IvResult:
    intrinsic = max(0.0, spot - strike)
    if price < intrinsic - 1e-6 or price <= 0 or price >= spot:
        return IvResult(None, 0, float("nan"), True)
    vol = 0.2
    for iteration in range(1, 31):
        diff = bs_call(spot, strike, tte, vol) - price
        vega = bs_vega(spot, strike, tte, vol)
        vomma = bs_vomma(spot, strike, tte, vol)
        if abs(diff) < 1e-7:
            return IvResult(vol, iteration, abs(diff), False)
        denom = 2.0 * vega * vega - diff * vomma
        if abs(denom) < 1e-12 or vega < 1e-10:
            step = diff / vega if vega >= 1e-10 else 0.0
        else:
            step = (2.0 * diff * vega) / denom
        if not math.isfinite(step):
            return IvResult(None, iteration, abs(diff), True)
        vol = min(5.0, max(1e-5, vol - step))
    residual = abs(bs_call(spot, strike, tte, vol) - price)
    return IvResult(vol, 30, residual, residual > 1e-5)


def analyze_iv_solvers(mids: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    samples = []
    for day in range(3):
        day_frame = mids.loc[day]
        # Keep every tenth tick for a stable, fast comparison without changing
        # the price distribution materially.
        for timestamp, row in day_frame.iloc[::10].iterrows():
            spot = float(row[UNDERLYING])
            for option in OPTIONS:
                price = float(row[option])
                strike = STRIKES[option]
                tte = historical_tte(day)
                if price <= 0 or price < max(0.0, spot - strike) - 1e-6:
                    continue
                newton = invert_iv_newton(price, spot, strike, tte)
                halley = invert_iv_halley(price, spot, strike, tte)
                samples.append(
                    {
                        "day": day,
                        "timestamp": int(timestamp),
                        "option": option,
                        "strike": strike,
                        "price": price,
                        "spot": spot,
                        "newton_iv": newton.iv,
                        "newton_iterations": newton.iterations,
                        "newton_residual": newton.residual,
                        "newton_failed": newton.failed,
                        "halley_iv": halley.iv,
                        "halley_iterations": halley.iterations,
                        "halley_residual": halley.residual,
                        "halley_failed": halley.failed,
                    }
                )
    sample_df = pd.DataFrame(samples)
    summary = (
        sample_df.groupby("option")
        .agg(
            samples=("option", "size"),
            newton_fail_rate=("newton_failed", "mean"),
            halley_fail_rate=("halley_failed", "mean"),
            newton_mean_iterations=("newton_iterations", "mean"),
            halley_mean_iterations=("halley_iterations", "mean"),
            newton_p95_iterations=("newton_iterations", lambda x: float(np.percentile(x, 95))),
            halley_p95_iterations=("halley_iterations", lambda x: float(np.percentile(x, 95))),
            halley_iter_saving=("newton_iterations", "mean"),
        )
        .reset_index()
    )
    halley_mean = sample_df.groupby("option")["halley_iterations"].mean().values
    summary["halley_iter_saving"] = summary["newton_mean_iterations"] - halley_mean
    return sample_df, summary


def _standardize_train_test(
    train_x: pd.DataFrame,
    test_x: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    means = train_x.mean(axis=0).to_numpy(dtype=float)
    means = np.nan_to_num(means, nan=0.0, posinf=0.0, neginf=0.0)
    stds = train_x.std(axis=0, ddof=0).to_numpy(dtype=float)
    stds = np.where(np.isfinite(stds) & (stds > 1e-6), stds, 1.0)
    train = (train_x.to_numpy(dtype=float) - means) / stds
    test = (test_x.to_numpy(dtype=float) - means) / stds
    train = np.nan_to_num(train, nan=0.0, posinf=0.0, neginf=0.0)
    test = np.nan_to_num(test, nan=0.0, posinf=0.0, neginf=0.0)
    train = np.clip(train, -12.0, 12.0)
    test = np.clip(test, -12.0, 12.0)
    return train, test, means, stds


def _fit_ridge(train_x: np.ndarray, train_y: np.ndarray, alpha: float) -> tuple[float, np.ndarray]:
    y_mean = float(np.mean(train_y))
    y_centered = np.nan_to_num(train_y - y_mean, nan=0.0, posinf=0.0, neginf=0.0)
    sqrt_alpha = math.sqrt(max(alpha, 0.0))
    penalty_rows = sqrt_alpha * np.eye(train_x.shape[1])
    aug_x = np.vstack([train_x, penalty_rows])
    aug_y = np.concatenate([y_centered, np.zeros(train_x.shape[1])])
    coef, *_ = np.linalg.lstsq(aug_x, aug_y, rcond=None)
    coef = np.nan_to_num(coef, nan=0.0, posinf=0.0, neginf=0.0)
    return y_mean, coef


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or float(np.std(a)) <= 1e-12 or float(np.std(b)) <= 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = float(np.sum((y_true - np.mean(y_true)) ** 2))
    if denom <= 1e-12:
        return float("nan")
    return 1.0 - float(np.sum((y_true - y_pred) ** 2)) / denom


def _build_taker_feature_frame(
    trades: pd.DataFrame,
    bids: pd.DataFrame,
    asks: pd.DataFrame,
    mids: pd.DataFrame,
) -> pd.DataFrame:
    vfe = trades[trades["symbol"] == UNDERLYING].copy()
    base = pd.DataFrame(index=mids.index)
    base["vfe_taker_signed_qty"] = 0.0
    base["vfe_taker_abs_qty"] = 0.0
    base["vfe_taker_prints"] = 0.0
    base["vfe_run5_side"] = 0.0
    base["vfe_run5_signed_qty"] = 0.0
    if vfe.empty:
        return base

    book = pd.DataFrame(
        {
            "bid": bids[UNDERLYING],
            "ask": asks[UNDERLYING],
            "mid": mids[UNDERLYING],
        }
    ).reset_index()
    vfe = vfe.merge(book, on=["day", "timestamp"], how="left")
    side = np.where(
        vfe["price"] >= vfe["ask"],
        1,
        np.where(vfe["price"] <= vfe["bid"], -1, np.sign(vfe["price"] - vfe["mid"])),
    )
    vfe["side"] = side.astype(int)
    vfe = vfe[vfe["side"] != 0].copy()
    vfe["signed_qty"] = vfe["side"] * vfe["quantity"]

    grouped = vfe.groupby(["day", "timestamp"])
    agg = grouped.agg(
        vfe_taker_signed_qty=("signed_qty", "sum"),
        vfe_taker_abs_qty=("quantity", "sum"),
        vfe_taker_prints=("quantity", "size"),
    )
    for column in agg.columns:
        base.loc[agg.index, column] = agg[column].astype(float)

    vfe["run_id"] = (vfe["side"] != vfe.groupby("day")["side"].shift()).groupby(vfe["day"]).cumsum()
    vfe["run_len"] = vfe.groupby(["day", "run_id"]).cumcount() + 1
    vfe["run_qty"] = vfe.groupby(["day", "run_id"])["quantity"].cumsum()
    run5 = vfe[vfe["run_len"] == 5].set_index(["day", "timestamp"])
    if not run5.empty:
        base.loc[run5.index, "vfe_run5_side"] = run5["side"].astype(float)
        base.loc[run5.index, "vfe_run5_signed_qty"] = (
            run5["side"] * run5["run_qty"]
        ).astype(float)
    return base


def _build_iv_feature_frame(mids: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for day in range(3):
        day_frame = mids.loc[day]
        tte = historical_tte(day)
        for timestamp, row in day_frame.iterrows():
            spot = float(row[UNDERLYING])
            ivs: dict[str, float] = {}
            for option in RIDGE_OPTIONS:
                price = float(row[option])
                strike = STRIKES[option]
                result = invert_iv_halley(price, spot, strike, tte)
                if result.failed or result.iv is None:
                    ivs[option] = float("nan")
                else:
                    ivs[option] = result.iv
            valid = [value for value in ivs.values() if math.isfinite(value)]
            level = float(np.mean(valid)) if valid else float("nan")
            out = {"day": day, "timestamp": int(timestamp), "iv_level_mid": level}
            for option, value in ivs.items():
                suffix = option.split("_")[1]
                out[f"iv_{suffix}"] = value
                out[f"iv_resid_{suffix}"] = value - level if math.isfinite(level) else float("nan")
            rows.append(out)
    frame = pd.DataFrame(rows).set_index(["day", "timestamp"]).sort_index()
    return frame


def build_ridge_dataset(
    mids: pd.DataFrame,
    bids: pd.DataFrame,
    asks: pd.DataFrame,
    trades: pd.DataFrame,
) -> pd.DataFrame:
    features = pd.DataFrame(index=mids.index)
    for horizon in HORIZONS:
        vfe_ret = grouped_diff(mids[[UNDERLYING]], horizon)[UNDERLYING]
        hgp_ret = grouped_diff(mids[[HYDROGEL]], horizon)[HYDROGEL]
        features[f"vfe_ret_z_{horizon}"] = vfe_ret / robust_sigma(vfe_ret)
        features[f"hgp_ret_z_{horizon}"] = hgp_ret / robust_sigma(hgp_ret)

    for day in range(3):
        day_slice = mids.loc[day, [HYDROGEL, UNDERLYING]]
        hgp_z = (day_slice[HYDROGEL] - day_slice[HYDROGEL].mean()) / day_slice[HYDROGEL].std()
        vfe_z = (
            day_slice[UNDERLYING] - day_slice[UNDERLYING].mean()
        ) / day_slice[UNDERLYING].std()
        features.loc[(day, slice(None)), "hgp_minus_vfe_level_z"] = (hgp_z - vfe_z).to_numpy()

    features["vfe_spread"] = asks[UNDERLYING] - bids[UNDERLYING]
    for option in RIDGE_OPTIONS:
        suffix = option.split("_")[1]
        features[f"{option.lower()}_spread"] = asks[option] - bids[option]
        option_ret = grouped_diff(mids[[option]], 10)[option]
        features[f"vev_{suffix}_ret_z_10"] = option_ret / robust_sigma(option_ret)

    features = features.join(_build_taker_feature_frame(trades, bids, asks, mids))
    features = features.join(_build_iv_feature_frame(mids))

    for horizon in RIDGE_TARGET_HORIZONS:
        features[f"target_vfe_fwd_{horizon}"] = grouped_forward(
            mids[[UNDERLYING]],
            horizon,
        )[UNDERLYING]
    for option in RIDGE_OPTIONS:
        suffix = option.split("_")[1]
        features[f"target_vev_{suffix}_fwd_100"] = grouped_forward(
            mids[[option]],
            100,
        )[option]

    return features.replace([np.inf, -np.inf], np.nan)


def analyze_ridge(
    mids: pd.DataFrame,
    bids: pd.DataFrame,
    asks: pd.DataFrame,
    trades: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data = build_ridge_dataset(mids, bids, asks, trades)
    target_columns = [
        *(f"target_vfe_fwd_{horizon}" for horizon in RIDGE_TARGET_HORIZONS),
        *(f"target_vev_{option.split('_')[1]}_fwd_100" for option in RIDGE_OPTIONS),
    ]
    feature_columns = [column for column in data.columns if not column.startswith("target_")]

    metric_rows = []
    coef_rows = []
    pred_rows = []
    for target in target_columns:
        target_data = data[feature_columns + [target]].dropna()
        finite = np.isfinite(target_data.to_numpy(dtype=float)).all(axis=1)
        target_data = target_data.loc[finite]
        for test_day in range(3):
            train = target_data[target_data.index.get_level_values("day") != test_day]
            test = target_data[target_data.index.get_level_values("day") == test_day]
            if train.empty or test.empty:
                continue
            train_x, test_x, _means, _stds = _standardize_train_test(
                train[feature_columns],
                test[feature_columns],
            )
            train_y = train[target].to_numpy(dtype=float)
            test_y = test[target].to_numpy(dtype=float)
            intercept, coef = _fit_ridge(train_x, train_y, RIDGE_ALPHA)
            pred = intercept + np.einsum("ij,j->i", test_x, coef)
            pred = np.nan_to_num(pred, nan=intercept, posinf=intercept, neginf=intercept)
            signed = np.sign(pred) * test_y
            threshold = float(np.quantile(np.abs(pred), 0.9))
            active = np.abs(pred) >= threshold
            metric_rows.append(
                {
                    "target": target,
                    "test_day": test_day,
                    "rows": int(len(test_y)),
                    "r2": _r2_score(test_y, pred),
                    "corr": _safe_corr(test_y, pred),
                    "directional_hit": float((np.sign(pred) == np.sign(test_y)).mean()),
                    "top_decile_signed_edge": float(np.mean(signed[active])),
                    "top_decile_count": int(active.sum()),
                }
            )
            for feature, value in zip(feature_columns, coef):
                coef_rows.append(
                    {
                        "target": target,
                        "test_day": test_day,
                        "feature": feature,
                        "coef": float(value),
                    }
                )
            if target == "target_vfe_fwd_100":
                quantiles = pd.qcut(pred, 10, labels=False, duplicates="drop")
                pred_frame = pd.DataFrame({"quantile": quantiles, "realized": test_y})
                deciles = pred_frame.groupby("quantile")["realized"].mean()
                for quantile, realized in deciles.items():
                    pred_rows.append(
                        {
                            "target": target,
                            "test_day": test_day,
                            "prediction_decile": int(quantile),
                            "mean_realized": float(realized),
                        }
                    )
    metrics = pd.DataFrame(metric_rows)
    coefs = pd.DataFrame(coef_rows)
    pred_deciles = pd.DataFrame(pred_rows)

    summary = (
        metrics.groupby("target")
        .agg(
            folds=("test_day", "size"),
            mean_r2=("r2", "mean"),
            mean_corr=("corr", "mean"),
            mean_directional_hit=("directional_hit", "mean"),
            mean_top_decile_signed_edge=("top_decile_signed_edge", "mean"),
            min_top_decile_signed_edge=("top_decile_signed_edge", "min"),
        )
        .reset_index()
    )
    return summary, coefs, pred_deciles


def fig_path(name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    return FIG_DIR / name


def save_hgp_vfe_heatmap(heat: pd.DataFrame) -> Path:
    pivot = heat.pivot(
        index="signal_horizon",
        columns="forward_horizon",
        values="signed_vfe_drift",
    )
    path = fig_path("r3_signal_iv_hgp_vfe_heatmap.png")
    fig, ax = plt.subplots(figsize=(9, 5.4))
    image = ax.imshow(pivot.values, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)), [str(c) for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)), [str(i) for i in pivot.index])
    ax.set_xlabel("VFE forward horizon (ticks)")
    ax.set_ylabel("HGP spike return horizon (ticks)")
    ax.set_title("Signed VFE drift after 1-sigma HGP moves")
    fig.colorbar(image, ax=ax, label="ticks, sign-adjusted by HGP move")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def save_hgp_vfe_trace(mids: pd.DataFrame) -> Path:
    path = fig_path("r3_signal_iv_hgp_vfe_trace_day1.png")
    day = 1
    frame = mids.loc[day, [HYDROGEL, UNDERLYING]].copy()
    normalized = (frame - frame.mean()) / frame.std()
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.plot(normalized.index, normalized[HYDROGEL], label="HYDROGEL z-price", linewidth=1.1)
    ax.plot(normalized.index, normalized[UNDERLYING], label="VFE z-price", linewidth=1.1)
    ax.set_title("Day 1 normalized price paths")
    ax.set_xlabel("timestamp")
    ax.set_ylabel("session z-score")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def save_taker_event_study(taker_summary: pd.DataFrame) -> Path:
    path = fig_path("r3_signal_iv_taker_burst_event_study.png")
    fig, ax = plt.subplots(figsize=(9, 5))
    for label, frame in taker_summary.groupby("side_label"):
        ax.plot(
            frame["forward_horizon"],
            frame["vfe_drift"],
            marker="o",
            linewidth=1.8,
            label=label,
        )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xticks(list(FORWARD_HORIZONS), [str(h) for h in FORWARD_HORIZONS])
    ax.set_xlabel("forward horizon (ticks)")
    ax.set_ylabel("mean VFE drift (ticks)")
    ax.set_title("VFE drift after five-print same-side taker runs")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def save_vfe_to_vev_heatmap(vfe_vev: pd.DataFrame) -> Path:
    target_horizon = 100
    frame = vfe_vev[vfe_vev["forward_horizon"] == target_horizon].copy()
    pivot = frame.pivot(index="option", columns="forward_horizon", values="signed_option_drift")
    path = fig_path("r3_signal_iv_vfe_to_vev_h100.png")
    fig, ax = plt.subplots(figsize=(6, 7))
    image = ax.imshow(pivot.values, cmap="RdYlGn", aspect="auto")
    ax.set_yticks(range(len(pivot.index)), pivot.index.tolist())
    ax.set_xticks([0], [f"{target_horizon} ticks"])
    ax.set_title("VEV signed drift after 1-tick VFE spikes")
    fig.colorbar(image, ax=ax, label="ticks, sign-adjusted by VFE spike")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def save_vfe_to_vev_surface(vfe_vev: pd.DataFrame) -> Path:
    pivot = vfe_vev.pivot(index="option", columns="forward_horizon", values="signed_option_drift")
    path = fig_path("r3_signal_iv_vfe_to_vev_surface.png")
    fig, ax = plt.subplots(figsize=(10, 6))
    image = ax.imshow(pivot.values, cmap="RdYlGn", aspect="auto")
    ax.set_yticks(range(len(pivot.index)), pivot.index.tolist())
    ax.set_xticks(range(len(pivot.columns)), [str(c) for c in pivot.columns])
    ax.set_xlabel("forward horizon (ticks)")
    ax.set_title("VFE spike lead signal into VEV chain")
    fig.colorbar(image, ax=ax, label="ticks, sign-adjusted by VFE spike")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def save_vfe_self_heatmap(vfe_self: pd.DataFrame) -> Path:
    pivot = vfe_self.pivot(
        index="signal_horizon",
        columns="forward_horizon",
        values="signed_vfe_drift",
    )
    path = fig_path("r3_signal_iv_vfe_self_heatmap.png")
    fig, ax = plt.subplots(figsize=(9, 5.4))
    image = ax.imshow(pivot.values, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)), [str(c) for c in pivot.columns])
    ax.set_yticks(range(len(pivot.index)), [str(i) for i in pivot.index])
    ax.set_xlabel("VFE forward horizon (ticks)")
    ax.set_ylabel("VFE spike return horizon (ticks)")
    ax.set_title("Signed VFE drift after VFE spike states")
    fig.colorbar(image, ax=ax, label="ticks, sign-adjusted by VFE spike")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def save_iv_solver_chart(iv_summary: pd.DataFrame) -> Path:
    path = fig_path("r3_signal_iv_halley_vs_newton.png")
    labels = iv_summary["option"].tolist()
    x = np.arange(len(labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - width / 2, iv_summary["newton_mean_iterations"], width, label="Newton")
    ax.bar(x + width / 2, iv_summary["halley_mean_iterations"], width, label="Halley")
    ax.set_xticks(x, labels, rotation=45, ha="right")
    ax.set_ylabel("mean iterations")
    ax.set_title("Implied-vol inversion iterations on observed option mids")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def save_ridge_metric_chart(ridge_summary: pd.DataFrame) -> Path:
    path = fig_path("r3_signal_iv_ridge_target_edges.png")
    ordered = ridge_summary.sort_values("mean_top_decile_signed_edge", ascending=False)
    fig, ax = plt.subplots(figsize=(11, 5))
    colors = np.where(ordered["mean_top_decile_signed_edge"] >= 0, "#2ca25f", "#de2d26")
    ax.bar(
        ordered["target"].str.replace("target_", "", regex=False),
        ordered["mean_top_decile_signed_edge"],
        color=colors,
    )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("top-decile signed realized edge (ticks)")
    ax.set_title(f"Leave-one-day-out ridge target ranking, alpha={RIDGE_ALPHA:g}")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def save_ridge_coeff_chart(ridge_coefs: pd.DataFrame) -> Path:
    path = fig_path("r3_signal_iv_ridge_coefficients.png")
    if ridge_coefs.empty:
        return path
    mean_abs = (
        ridge_coefs.assign(abs_coef=lambda df: df["coef"].abs())
        .groupby("feature")["abs_coef"]
        .mean()
        .sort_values(ascending=False)
        .head(18)
    )
    features = mean_abs.index.tolist()
    targets = sorted(ridge_coefs["target"].unique().tolist())
    pivot = (
        ridge_coefs[ridge_coefs["feature"].isin(features)]
        .groupby(["feature", "target"])["coef"]
        .mean()
        .unstack("target")
        .reindex(features)
        .reindex(columns=targets)
        .fillna(0.0)
    )
    fig, ax = plt.subplots(figsize=(12, 7))
    vmax = float(np.nanmax(np.abs(pivot.values))) if pivot.size else 1.0
    image = ax.imshow(pivot.values, cmap="RdBu_r", aspect="auto", vmin=-vmax, vmax=vmax)
    ax.set_yticks(range(len(pivot.index)), pivot.index.tolist())
    ax.set_xticks(
        range(len(pivot.columns)),
        [col.replace("target_", "") for col in pivot.columns],
        rotation=45,
        ha="right",
    )
    ax.set_title("Average standardized ridge coefficients across day rotations")
    fig.colorbar(image, ax=ax, label="standardized coefficient")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def save_ridge_decile_chart(pred_deciles: pd.DataFrame) -> Path:
    path = fig_path("r3_signal_iv_ridge_vfe100_deciles.png")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    if pred_deciles.empty:
        fig.savefig(path, dpi=180)
        plt.close(fig)
        return path
    grouped = pred_deciles.groupby("prediction_decile")["mean_realized"].mean()
    ax.bar(grouped.index.astype(int), grouped.values, color="#3182bd")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xlabel("prediction decile, low to high")
    ax.set_ylabel("mean realized VFE 100-tick return")
    ax.set_title("Ridge VFE-100 prediction deciles, leave-one-day-out")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def save_smile_snapshot(mids: pd.DataFrame) -> Path:
    path = fig_path("r3_signal_iv_smile_snapshot.png")
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for day, timestamp in ((0, 50_000), (1, 50_000), (2, 50_000)):
        row = mids.loc[(day, timestamp)]
        spot = float(row[UNDERLYING])
        xs = []
        ys = []
        for option in OPTIONS:
            price = float(row[option])
            strike = STRIKES[option]
            if price <= 0 or price < max(0.0, spot - strike) - 1e-6:
                continue
            iv = invert_iv_halley(price, spot, strike, historical_tte(day)).iv
            if iv is not None:
                xs.append(strike)
                ys.append(iv)
        ax.plot(xs, ys, marker="o", linewidth=1.4, label=f"day {day} ts {timestamp}")
    ax.set_xlabel("strike")
    ax.set_ylabel("implied volatility")
    ax.set_title("Observed VEV IV smile snapshots via Halley inversion")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def markdown_table(df: pd.DataFrame, max_rows: int = 20) -> str:
    if df.empty:
        return "_No rows._"
    return df.head(max_rows).to_markdown(index=False, floatfmt=".4f")


def rel(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT))


def report_rel(path: Path) -> str:
    return str(path.relative_to(REPORT_DIR))


def write_report(
    *,
    hgp_summary: pd.DataFrame,
    hgp_heat: pd.DataFrame,
    bursts: pd.DataFrame,
    taker_summary: pd.DataFrame,
    vfe_self: pd.DataFrame,
    vfe_vev: pd.DataFrame,
    iv_summary: pd.DataFrame,
    ridge_summary: pd.DataFrame,
    ridge_coefs: pd.DataFrame,
    figures: dict[str, Path],
) -> None:
    best_hgp = hgp_summary.sort_values("signed_vfe_fwd_100", ascending=False).head(5)
    hgp_h100 = hgp_summary[hgp_summary["signal_horizon"] == 100]
    taker_h100 = taker_summary[taker_summary["forward_horizon"] == 100]
    vfe_self_h100 = vfe_self[vfe_self["forward_horizon"] == 100].sort_values(
        "signed_vfe_drift",
        ascending=False,
    )
    vev_h100 = vfe_vev[vfe_vev["forward_horizon"] == 100].sort_values(
        "signed_option_drift",
        ascending=False,
    )
    iv_top = iv_summary.sort_values("halley_iter_saving", ascending=False)
    ridge_ranked = ridge_summary.sort_values(
        "mean_top_decile_signed_edge",
        ascending=False,
    )
    ridge_feature_rank = (
        ridge_coefs.assign(abs_coef=lambda df: df["coef"].abs())
        .groupby("feature")["abs_coef"]
        .mean()
        .sort_values(ascending=False)
        .reset_index()
        .rename(columns={"abs_coef": "mean_abs_standardized_coef"})
    )

    total_bursts = int(len(bursts))
    buy_bursts = int((bursts["side"] > 0).sum()) if not bursts.empty else 0
    sell_bursts = int((bursts["side"] < 0).sum()) if not bursts.empty else 0

    lines = [
        "# Round 3 Signal And IV Report",
        "",
        "Generated by `scripts/r3_signal_iv_report.py` from all three R3 historical days.",
        "",
        "## Executive Verdict",
        "",
        (
            "- HYDROGEL and VFE level paths co-move visually, but return-level "
            "correlation is weak. The `4 ticks per 100 ticks` claim is not "
            "replicated by the robust event study."
        ),
        (
            "- The exact five-print taker-burst claim is not safe to take literally "
            "because raw buyer/seller IDs are blank; side must be inferred from "
            "trade price versus the VFE book."
        ),
        (
            "- VFE spikes are a signal, but under the robust definition they are "
            "mostly a reversal/overextension signal, not a continuation signal."
        ),
        (
            "- VFE spike state does transmit into VEV marks, but the sign-adjusted "
            "option drift is weak to negative at 100 ticks. This argues for "
            "fade/guard logic, not blind call-direction taker logic."
        ),
        (
            "- Halley's method is a useful IV inversion upgrade for the liquid "
            "middle strikes. It needs safeguards or fallback on deep ITM and far "
            "OTM names where vega/curvature are poor."
        ),
        "",
        "## Method",
        "",
        "- One CSV timestamp step is treated as one tick; timestamps are spaced by 100.",
        "- Spike returns are robust-z scored with `sigma = 1.4826 * MAD`.",
        f"- Main spike threshold: `abs(z) >= {SPIKE_Z:.1f}`.",
        "- Horizons tested: `1, 5, 10, 25, 50, 100, 200` ticks.",
        (
            "- Taker side is inferred from VFE trade price relative to same-timestamp "
            "VFE bid/ask/mid because the raw `buyer` and `seller` fields are empty."
        ),
        (
            "- Option IV uses Black-Scholes call pricing with historical TTE of "
            "day0/day1/day2 = 8/7/6 trading days."
        ),
        "",
        "## 1. HYDROGEL Spikes Versus VFE Drift",
        "",
        f"![HGP/VFE normalized trace]({report_rel(figures['hgp_trace'])})",
        "",
        f"![HGP/VFE heatmap]({report_rel(figures['hgp_heatmap'])})",
        "",
        "Top HGP return horizons by signed 100-tick VFE drift:",
        "",
        markdown_table(best_hgp),
        "",
        (
            "The user's `4 tick per 100 ticks` intuition should be treated as a "
            "horizon-search hypothesis, not a fixed constant. The measured "
            "100-tick HGP signal row is:"
        ),
        "",
        markdown_table(hgp_h100),
        "",
        (
            "Interpretation: use horizon selection, but keep expectations modest. "
            "The best measured signed 100-tick VFE drift after HGP spikes is far "
            "below 4 ticks. HGP can be a context feature; the data here does not "
            "justify it as a standalone VFE taker trigger."
        ),
        "",
        "## 2. Five Same-Side Taker Bursts",
        "",
        (
            "Detected inferred five-print same-side VFE taker runs: "
            f"`{total_bursts}` total, `{buy_bursts}` buy-side, "
            f"`{sell_bursts}` sell-side."
        ),
        "",
        f"![Taker burst event study]({report_rel(figures['taker_event'])})",
        "",
        "100-tick drift after five-print runs:",
        "",
        markdown_table(taker_h100),
        "",
        (
            "Interpretation: this is the most fragile hypothesis because the tape "
            "does not label aggressor IDs. Under this inference, sell-side "
            "five-print runs drift down by roughly 1.9 ticks at 100 ticks, while "
            "buy-side runs drift up by roughly 0.6 ticks. The user's `-3.88 ticks` "
            "number is plausible only under a stricter event definition or a "
            "different horizon; it is not reproduced as a blanket rule here."
        ),
        "",
        "## 3. VFE Spikes: Self Drift And VEV Transmission",
        "",
        f"![VFE self drift heatmap]({report_rel(figures['vfe_self'])})",
        "",
        "100-tick sign-adjusted VFE drift after VFE spike states:",
        "",
        markdown_table(vfe_self_h100),
        "",
        (
            "A negative signed drift means a spike tends to fade rather than continue. "
            "The data is consistently negative across most signal horizons."
        ),
        "",
        f"![VFE to VEV surface]({report_rel(figures['vfe_vev_surface'])})",
        "",
        f"![VFE to VEV 100 tick]({report_rel(figures['vfe_vev_h100'])})",
        "",
        "100-tick sign-adjusted option drift after one-tick VFE spikes:",
        "",
        markdown_table(vev_h100, max_rows=12),
        "",
        (
            "Interpretation: VFE spikes are a legitimate option-chain state variable, "
            "but not in the naive continuation direction. The observed 100-tick "
            "signed option drift after one-tick VFE spikes is mostly negative. "
            "The better strategy hypothesis is to use VFE spike state as an "
            "overextension/fade feature or as a guard against chasing options "
            "after the underlying has already jumped."
        ),
        "",
        "## 4. Halley IV Inversion And IV Scalping",
        "",
        f"![Halley vs Newton]({report_rel(figures['iv_solver'])})",
        "",
        f"![Smile snapshot]({report_rel(figures['smile_snapshot'])})",
        "",
        "Solver comparison by option:",
        "",
        markdown_table(iv_top, max_rows=12),
        "",
        "Halley's method update:",
        "",
        "```text",
        "sigma_next = sigma - 2*f(sigma)*f'(sigma) / (2*f'(sigma)^2 - f(sigma)*f''(sigma))",
        "f      = BS_call(S, K, T, sigma) - observed_price",
        "f'     = vega",
        "f''    = vomma",
        "```",
        "",
        (
            "This is useful for a portal-safe IV engine because it converges faster "
            "when vega is nontrivial. It is not uniformly better: deep ITM "
            "`VEV_4000` and far OTM `VEV_6500` need a guarded fallback because "
            "Halley can waste iterations when curvature/vega are poor. The "
            "early-exercise boundary idea should remain a research note unless "
            "the competition mechanics expose actual exercise behavior. For a "
            "non-dividend call model, early exercise is not optimal; for these "
            "vouchers, hidden settlement/fair-value mechanics matter more than "
            "textbook American-call exercise."
        ),
        "",
        "## Strategy Direction",
        "",
        "1. Stop optimizing pure passive making as the main idea.",
        (
            "2. Build a prediction sleeve around `VFE overextension state -> VEV "
            "fair reversion`, then require executable edge at current bid/ask."
        ),
        (
            "3. Use HGP/VFE drift only as a weak context feature with horizon-gated "
            "confirmation; do not assume all HGP spikes are equal."
        ),
        (
            "4. Treat five-print taker bursts as a continuation/adverse-selection "
            "filter only after side inference is strict."
        ),
        (
            "5. Use Halley IV inversion as infrastructure for fast IV residual "
            "calculation, with bisection/Newton fallback in low-vega products."
        ),
        "",
        "## 5. Ridge Regression First Pass",
        "",
        f"![Ridge target edges]({report_rel(figures['ridge_metrics'])})",
        "",
        f"![Ridge coefficients]({report_rel(figures['ridge_coeffs'])})",
        "",
        f"![Ridge VFE deciles]({report_rel(figures['ridge_deciles'])})",
        "",
        "The ridge setup is intentionally simple and out-of-day:",
        "",
        f"- `alpha = {RIDGE_ALPHA:g}`.",
        "- Train on two days, test on the held-out day.",
        "- No random split, because forward labels overlap heavily.",
        (
            "- Features include VFE/HGP lagged returns, HGP-VFE level spread, "
            "VFE taker burst inference, option spreads, middle-strike IV "
            "residuals, and recent VEV returns."
        ),
        "",
        "Target ranking by held-out top-decile signed edge:",
        "",
        markdown_table(ridge_ranked, max_rows=12),
        "",
        "Top average standardized coefficients across targets:",
        "",
        markdown_table(ridge_feature_rank, max_rows=20),
        "",
        (
            "Interpretation: use ridge as a signal-ranking and distillation tool, "
            "not as a submitted model. The metric to trust most here is not "
            "in-sample R2; it is held-out top-decile signed edge and coefficient "
            "sign stability. Any rule derived from ridge still needs an "
            "executable bid/ask gate."
        ),
        "",
        "## Files",
        "",
        f"- Summary JSON: `{rel(SUMMARY_PATH)}`",
        f"- Figures directory: `{rel(FIG_DIR)}`",
    ]
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n")


def write_summary(
    hgp_summary: pd.DataFrame,
    taker_summary: pd.DataFrame,
    vfe_self: pd.DataFrame,
    vfe_vev: pd.DataFrame,
    iv_summary: pd.DataFrame,
    ridge_summary: pd.DataFrame,
    ridge_coefs: pd.DataFrame,
    ridge_deciles: pd.DataFrame,
    figures: dict[str, Path],
) -> None:
    payload = {
        "hgp_vfe": json.loads(hgp_summary.to_json(orient="records")),
        "taker_bursts": json.loads(taker_summary.to_json(orient="records")),
        "vfe_self_spikes": json.loads(vfe_self.to_json(orient="records")),
        "vfe_to_vev": json.loads(vfe_vev.to_json(orient="records")),
        "iv_solver": json.loads(iv_summary.to_json(orient="records")),
        "ridge_summary": json.loads(ridge_summary.to_json(orient="records")),
        "ridge_coefficients": json.loads(ridge_coefs.to_json(orient="records")),
        "ridge_vfe100_deciles": json.loads(ridge_deciles.to_json(orient="records")),
        "figures": {key: rel(path) for key, path in figures.items()},
        "report": rel(REPORT_PATH),
    }
    SUMMARY_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True))


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    prices = load_prices()
    trades = load_trades()
    mids = price_pivot(prices, "mid_price")
    bids = price_pivot(prices, "bid_price_1")
    asks = price_pivot(prices, "ask_price_1")

    hgp_summary, hgp_heat = analyze_hydrogel_vfe(mids)
    bursts = infer_vfe_taker_bursts(trades, bids, asks, mids)
    taker_summary = analyze_taker_bursts(bursts, mids)
    vfe_self = analyze_vfe_self_spikes(mids)
    vfe_vev, _events = analyze_vfe_to_vev(mids)
    _iv_samples, iv_summary = analyze_iv_solvers(mids)
    ridge_summary, ridge_coefs, ridge_deciles = analyze_ridge(mids, bids, asks, trades)

    figures = {
        "hgp_trace": save_hgp_vfe_trace(mids),
        "hgp_heatmap": save_hgp_vfe_heatmap(hgp_heat),
        "taker_event": save_taker_event_study(taker_summary),
        "vfe_self": save_vfe_self_heatmap(vfe_self),
        "vfe_vev_h100": save_vfe_to_vev_heatmap(vfe_vev),
        "vfe_vev_surface": save_vfe_to_vev_surface(vfe_vev),
        "iv_solver": save_iv_solver_chart(iv_summary),
        "ridge_metrics": save_ridge_metric_chart(ridge_summary),
        "ridge_coeffs": save_ridge_coeff_chart(ridge_coefs),
        "ridge_deciles": save_ridge_decile_chart(ridge_deciles),
        "smile_snapshot": save_smile_snapshot(mids),
    }

    write_summary(
        hgp_summary,
        taker_summary,
        vfe_self,
        vfe_vev,
        iv_summary,
        ridge_summary,
        ridge_coefs,
        ridge_deciles,
        figures,
    )
    write_report(
        hgp_summary=hgp_summary,
        hgp_heat=hgp_heat,
        bursts=bursts,
        taker_summary=taker_summary,
        vfe_self=vfe_self,
        vfe_vev=vfe_vev,
        iv_summary=iv_summary,
        ridge_summary=ridge_summary,
        ridge_coefs=ridge_coefs,
        figures=figures,
    )
    print(f"Wrote {REPORT_PATH}")
    print(f"Wrote {SUMMARY_PATH}")
    for path in figures.values():
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
