"""Offline Mark 67 prediction utilities for Round 4 research.

This module deliberately stays out of the strategy layer.  It builds
leakage-controlled labels for predicting future Mark 67 VELVET buys from
observable order-book state, plus a DeepLOB-like PyTorch model factory that is
only imported when the optional torch stack is installed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

UNDERLYING = "VELVETFRUIT_EXTRACT"
MARK67 = "Mark 67"

DEFAULT_DERIVED_DIR = (
    Path(__file__).resolve().parents[2] / "backtests" / "derived" / "r4-research"
)

# Keep the default feature width at 40 so the DeepLOB horizontal convolution
# pattern maps cleanly from the reference architecture.  These are current-book
# and historical price/order-book features only; no future labels, same-tick
# trade aggregates, or same-tick Mark flow.
DEFAULT_LOB_FEATURES: tuple[str, ...] = (
    "bid_price_1",
    "bid_volume_1",
    "ask_price_1",
    "ask_volume_1",
    "bid_price_2",
    "bid_volume_2",
    "ask_price_2",
    "ask_volume_2",
    "bid_price_3",
    "bid_volume_3",
    "ask_price_3",
    "ask_volume_3",
    "mid_price",
    "best_bid",
    "best_ask",
    "spread",
    "spread_pct",
    "bid_depth_1",
    "ask_depth_1",
    "bid_depth_3",
    "ask_depth_3",
    "depth_total",
    "depth_imbalance_1",
    "depth_imbalance_3",
    "microprice",
    "microprice_gap",
    "weighted_mid",
    "weighted_mid_gap",
    "book_slope_bid",
    "book_slope_ask",
    "queue_pressure",
    "price_change",
    "price_velocity",
    "price_acceleration",
    "return_1",
    "return_2",
    "return_5",
    "return_10",
    "obi_1",
    "obi_3",
)

CONTEXT_FEATURES: tuple[str, ...] = (
    "distance_to_day_open",
    "distance_to_session_high",
    "distance_to_session_low",
    "distance_to_day_vwap",
    "rolling_mean_gap",
    "rolling_median_gap",
    "zscore_price",
    "zscore_return",
    "zscore_from_mean",
    "zscore_from_vwap",
    "bollinger_position",
    "rolling_percentile_rank_100",
    "short_term_reversal",
    "return_autocorrelation_100",
    "negative_autocorrelation_score",
    "realized_vol_5",
    "realized_vol_10",
    "realized_vol_20",
    "realized_vol_50",
    "realized_vol_100",
    "ewma_vol",
    "volatility_zscore",
    "volatility_percentile",
    "volatility_breakout",
    "volatility_compression",
    "volatility_expansion",
    "spread_zscore",
    "spread_percentile",
    "spread_change",
    "spread_velocity",
    "spread_mean_reversion",
    "liquidity_pressure",
    "liquidity_vacuum_score",
    "obi_change",
    "obi_velocity",
    "obi_acceleration",
    "obi_zscore",
    "obi_percentile",
    "microprice_zscore",
    "microprice_return",
    "microprice_lead",
    "microprice_slope",
    "microprice_vs_weighted_mid",
    "microprice_divergence",
    "microprice_direction_flag",
)

COUNTERPARTY_FEATURES: tuple[str, ...] = (
    "mark49_or_22_velvet_maker_sell_hit",
    "mark22_otm_vev_sell_taker_pressure_100",
    "mark01_otm_vev_maker_buy_inventory",
    "role_adjusted_counterparty_markout",
)

OTM_VEV_PRODUCTS: frozenset[str] = frozenset(
    {"VEV_5300", "VEV_5400", "VEV_5500", "VEV_6000", "VEV_6500"}
)

LEAKY_PREFIXES = ("future_", "mark_")
LEAKY_EXACT = {
    "profit_and_loss",
    "trade_count",
    "trade_quantity",
    "trade_notional",
    "trade_signed_quantity",
    "avg_trade_size",
    "max_trade_size",
    "trade_price_vs_mid",
    "trade_at_bid_count",
    "trade_at_ask_count",
    "trade_through_bid_count",
    "trade_through_ask_count",
    "large_trade_count",
    "trade_through_count",
}


@dataclass(frozen=True)
class WindowedDataset:
    """DeepLOB-style window tensor plus row metadata."""

    x: np.ndarray
    y: np.ndarray
    day: np.ndarray
    timestamp: np.ndarray
    feature_columns: tuple[str, ...]
    label_column: str
    lookback: int
    horizon: int

    def metadata(self) -> dict[str, object]:
        return {
            "rows": int(self.y.shape[0]),
            "positives": int(self.y.sum()),
            "base_rate": float(self.y.mean()) if self.y.size else 0.0,
            "shape": list(self.x.shape),
            "feature_columns": list(self.feature_columns),
            "label_column": self.label_column,
            "lookback": int(self.lookback),
            "horizon": int(self.horizon),
            "days": sorted(int(day) for day in np.unique(self.day)),
        }


@dataclass(frozen=True)
class BinaryMetrics:
    """Small metric bundle that avoids a hard sklearn dependency."""

    test_day: int
    positives: int
    negatives: int
    base_rate: float
    roc_auc: float
    average_precision: float
    precision_at_k: float
    k: int

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def load_research_tables(
    derived_dir: str | Path = DEFAULT_DERIVED_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the R4 feature panel and enriched trade tape."""

    root = Path(derived_dir)
    feature_path = root / "r4_feature_panel.csv.gz"
    trades_path = root / "r4_enriched_trades.csv.gz"
    if not feature_path.exists():
        raise FileNotFoundError(f"missing feature panel: {feature_path}")
    if not trades_path.exists():
        raise FileNotFoundError(f"missing enriched trades: {trades_path}")
    return (
        pd.read_csv(feature_path, compression="gzip"),
        pd.read_csv(trades_path, compression="gzip"),
    )


def select_feature_columns(
    frame: pd.DataFrame,
    *,
    include_context: bool = False,
    include_counterparty: bool = False,
) -> tuple[str, ...]:
    """Return non-leaky input columns available in ``frame``.

    The default list intentionally has 40 columns to mirror the FI-2010 DeepLOB
    input width.  Optional context adds slower state variables but still rejects
    future labels and same-tick trade/Mark-flow columns.
    """

    requested = list(DEFAULT_LOB_FEATURES)
    if include_context:
        requested.extend(CONTEXT_FEATURES)
    if include_counterparty:
        requested.extend(COUNTERPARTY_FEATURES)
    columns = tuple(column for column in requested if column in frame.columns)
    leaky = [column for column in columns if is_leaky_feature(column)]
    if leaky:
        joined = ", ".join(leaky)
        raise ValueError(f"feature selection contains leaky columns: {joined}")
    return columns


def is_leaky_feature(column: str) -> bool:
    """Return True for columns that should not be inputs for pre-print prediction."""

    return column in LEAKY_EXACT or column.startswith(LEAKY_PREFIXES)


def build_mark67_frame(
    feature_panel: pd.DataFrame,
    trades: pd.DataFrame,
    *,
    product: str = UNDERLYING,
    mark: str = MARK67,
    horizon: int = 10,
) -> pd.DataFrame:
    """Attach strict-future Mark 67 labels to a single-product feature frame.

    ``mark67_buy_next_<horizon>`` is 1 only when a Mark 67 buy occurs after the
    current row and within the next ``horizon`` product rows of the same day.
    The current row's trade tape is never part of the label.
    """

    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    required = {"day", "timestamp", "product"}
    missing = required - set(feature_panel.columns)
    if missing:
        raise ValueError(f"feature panel missing required columns: {sorted(missing)}")

    frame = (
        feature_panel[feature_panel["product"].eq(product)]
        .copy()
        .sort_values(["day", "timestamp"])
        .reset_index(drop=True)
    )
    if frame.empty:
        raise ValueError(f"no rows found for product {product!r}")

    trade_required = {"day", "timestamp", "symbol", "buyer", "quantity"}
    trade_missing = trade_required - set(trades.columns)
    if trade_missing:
        raise ValueError(f"trades missing required columns: {sorted(trade_missing)}")

    events = trades[
        trades["symbol"].eq(product) & trades["buyer"].eq(mark)
    ][["day", "timestamp", "quantity"]].copy()
    if events.empty:
        grouped = pd.DataFrame(columns=["day", "timestamp", "mark67_buy_count", "mark67_buy_qty"])
    else:
        grouped = (
            events.groupby(["day", "timestamp"], as_index=False)
            .agg(mark67_buy_count=("quantity", "size"), mark67_buy_qty=("quantity", "sum"))
        )
    frame = frame.merge(grouped, on=["day", "timestamp"], how="left")
    frame["mark67_buy_count"] = frame["mark67_buy_count"].fillna(0).astype("int64")
    frame["mark67_buy_qty"] = frame["mark67_buy_qty"].fillna(0).astype("int64")
    frame["mark67_buy_now"] = frame["mark67_buy_count"].gt(0).astype("int8")
    counterparty_features = build_role_adjusted_counterparty_features(
        frame[["day", "timestamp"]],
        trades,
    )
    frame = frame.merge(counterparty_features, on=["day", "timestamp"], how="left")
    for column in COUNTERPARTY_FEATURES:
        frame[column] = frame[column].fillna(0.0)

    label_column = f"mark67_buy_next_{horizon}"
    labels = []
    for _, group in frame.groupby("day", sort=False):
        current = group["mark67_buy_now"].to_numpy(dtype=np.int8)
        future = np.zeros(current.shape[0], dtype=np.int8)
        for offset in range(1, horizon + 1):
            shifted = np.concatenate(
                [current[offset:], np.zeros(offset, dtype=np.int8)]
            )
            future = np.maximum(future, shifted)
        labels.append(pd.Series(future, index=group.index))
    frame[label_column] = pd.concat(labels).sort_index().astype("int8")
    return frame


def build_role_adjusted_counterparty_features(
    frame_index: pd.DataFrame,
    trades: pd.DataFrame,
) -> pd.DataFrame:
    """Build causal role-adjusted Mark-flow features aligned to VELVET rows."""

    base = frame_index[["day", "timestamp"]].drop_duplicates().copy()
    for column in (
        "mark49_or_22_velvet_maker_sell_qty",
        "mark22_otm_vev_sell_taker_qty",
        "mark01_otm_vev_maker_buy_qty",
    ):
        base[column] = 0.0
    required = {"day", "timestamp", "symbol", "buyer", "seller", "quantity"}
    if trades.empty or not required.issubset(trades.columns):
        return _finalize_counterparty_features(base)

    work = trades.copy()
    qty = pd.to_numeric(work["quantity"], errors="coerce").abs().fillna(0.0)
    symbol = work["symbol"].astype(str)

    if {"maker_mark", "maker_side", "taker_mark", "taker_side"}.issubset(work.columns):
        maker_mark = work["maker_mark"].astype(str)
        maker_side = work["maker_side"].astype(str)
        taker_mark = work["taker_mark"].astype(str)
        taker_side = work["taker_side"].astype(str)
        velvet_maker_sell = (
            symbol.eq(UNDERLYING)
            & maker_mark.isin(["Mark 49", "Mark 22"])
            & maker_side.eq("sell")
        )
        mark22_taker_sell = (
            symbol.isin(OTM_VEV_PRODUCTS) & taker_mark.eq("Mark 22") & taker_side.eq("sell")
        )
        mark01_maker_buy = (
            symbol.isin(OTM_VEV_PRODUCTS) & maker_mark.eq("Mark 01") & maker_side.eq("buy")
        )
    else:
        buyer = work["buyer"].astype(str)
        seller = work["seller"].astype(str)
        velvet_maker_sell = symbol.eq(UNDERLYING) & seller.isin(["Mark 49", "Mark 22"])
        mark22_taker_sell = symbol.isin(OTM_VEV_PRODUCTS) & seller.eq("Mark 22")
        mark01_maker_buy = (
            symbol.isin(OTM_VEV_PRODUCTS) & buyer.eq("Mark 01") & seller.eq("Mark 22")
        )

    work["mark49_or_22_velvet_maker_sell_qty"] = np.where(
        velvet_maker_sell,
        qty,
        0.0,
    )
    work["mark22_otm_vev_sell_taker_qty"] = np.where(mark22_taker_sell, qty, 0.0)
    work["mark01_otm_vev_maker_buy_qty"] = np.where(mark01_maker_buy, qty, 0.0)
    grouped = (
        work.groupby(["day", "timestamp"], as_index=False)[
            [
                "mark49_or_22_velvet_maker_sell_qty",
                "mark22_otm_vev_sell_taker_qty",
                "mark01_otm_vev_maker_buy_qty",
            ]
        ]
        .sum()
    )
    base = base.drop(
        columns=[
            "mark49_or_22_velvet_maker_sell_qty",
            "mark22_otm_vev_sell_taker_qty",
            "mark01_otm_vev_maker_buy_qty",
        ]
    ).merge(grouped, on=["day", "timestamp"], how="left")
    return _finalize_counterparty_features(base)


def _finalize_counterparty_features(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.sort_values(["day", "timestamp"]).copy()
    raw_columns = [
        "mark49_or_22_velvet_maker_sell_qty",
        "mark22_otm_vev_sell_taker_qty",
        "mark01_otm_vev_maker_buy_qty",
    ]
    out[raw_columns] = out[raw_columns].fillna(0.0)
    out["mark49_or_22_velvet_maker_sell_hit"] = out[
        "mark49_or_22_velvet_maker_sell_qty"
    ].gt(0.0).astype("float64")
    for raw_column in raw_columns:
        rolling_column = f"{raw_column}_100"
        out[rolling_column] = out.groupby("day", sort=False)[raw_column].transform(
            lambda values: values.rolling(100, min_periods=1).sum()
        )
    out["mark22_otm_vev_sell_taker_pressure_100"] = out[
        "mark22_otm_vev_sell_taker_qty_100"
    ]
    out["mark01_otm_vev_maker_buy_inventory"] = out[
        "mark01_otm_vev_maker_buy_qty_100"
    ]
    out["role_adjusted_counterparty_markout"] = (
        out["mark49_or_22_velvet_maker_sell_qty_100"]
        - out["mark22_otm_vev_sell_taker_pressure_100"]
        + 0.5 * out["mark01_otm_vev_maker_buy_inventory"]
    )
    return out[["day", "timestamp", *COUNTERPARTY_FEATURES]]


def build_windowed_dataset(
    frame: pd.DataFrame,
    *,
    feature_columns: Iterable[str],
    label_column: str,
    lookback: int = 100,
    horizon: int = 10,
) -> WindowedDataset:
    """Create a DeepLOB-style tensor ``[sample, lookback, feature]``."""

    if lookback < 1:
        raise ValueError("lookback must be >= 1")
    feature_columns = tuple(feature_columns)
    if not feature_columns:
        raise ValueError("at least one feature column is required")
    missing = [column for column in (*feature_columns, label_column) if column not in frame.columns]
    if missing:
        raise ValueError(f"frame missing required columns: {missing}")

    x_parts: list[np.ndarray] = []
    y_parts: list[np.ndarray] = []
    day_parts: list[np.ndarray] = []
    ts_parts: list[np.ndarray] = []

    for day, group in frame.sort_values(["day", "timestamp"]).groupby("day", sort=False):
        values = (
            group.loc[:, feature_columns]
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0.0)
            .to_numpy(dtype=np.float32)
        )
        labels = group[label_column].to_numpy(dtype=np.int64)
        timestamps = group["timestamp"].to_numpy(dtype=np.int64)
        if values.shape[0] < lookback:
            continue
        for end in range(lookback - 1, values.shape[0]):
            start = end - lookback + 1
            x_parts.append(values[start : end + 1])
            y_parts.append(np.array(labels[end], dtype=np.int64))
            day_parts.append(np.array(day, dtype=np.int64))
            ts_parts.append(np.array(timestamps[end], dtype=np.int64))

    if not x_parts:
        empty_x = np.empty((0, lookback, len(feature_columns)), dtype=np.float32)
        empty_i = np.empty((0,), dtype=np.int64)
        return WindowedDataset(
            x=empty_x,
            y=empty_i,
            day=empty_i,
            timestamp=empty_i,
            feature_columns=feature_columns,
            label_column=label_column,
            lookback=lookback,
            horizon=horizon,
        )

    return WindowedDataset(
        x=np.stack(x_parts).astype(np.float32, copy=False),
        y=np.stack(y_parts).astype(np.int64, copy=False),
        day=np.stack(day_parts).astype(np.int64, copy=False),
        timestamp=np.stack(ts_parts).astype(np.int64, copy=False),
        feature_columns=feature_columns,
        label_column=label_column,
        lookback=lookback,
        horizon=horizon,
    )


def normalize_train_test(
    x_train: np.ndarray,
    x_test: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Z-normalize by train-fold statistics over sample/time axes."""

    mean = x_train.mean(axis=(0, 1), keepdims=True)
    std = x_train.std(axis=(0, 1), keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return (
        ((x_train - mean) / std).astype(np.float32),
        ((x_test - mean) / std).astype(np.float32),
        mean.reshape(-1).astype(np.float32),
        std.reshape(-1).astype(np.float32),
    )


def day_walk_forward_metrics(
    y_true_by_day: dict[int, np.ndarray],
    scores_by_day: dict[int, np.ndarray],
) -> pd.DataFrame:
    """Build a metric table for externally produced per-day predictions."""

    rows = []
    for day in sorted(y_true_by_day):
        rows.append(binary_metrics(y_true_by_day[day], scores_by_day[day], test_day=day).to_dict())
    return pd.DataFrame(rows)


def binary_metrics(y_true: np.ndarray, scores: np.ndarray, *, test_day: int) -> BinaryMetrics:
    """Compute ROC-AUC, average precision, and precision at event-count K."""

    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=float)
    if y.shape != s.shape:
        raise ValueError("y_true and scores must have the same shape")
    positives = int(y.sum())
    negatives = int(y.shape[0] - positives)
    k = positives
    return BinaryMetrics(
        test_day=int(test_day),
        positives=positives,
        negatives=negatives,
        base_rate=float(y.mean()) if y.size else 0.0,
        roc_auc=roc_auc(y, s),
        average_precision=average_precision(y, s),
        precision_at_k=precision_at_k(y, s, k=k),
        k=k,
    )


def roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=float)
    positives = int(y.sum())
    negatives = int(y.shape[0] - positives)
    if positives == 0 or negatives == 0:
        return float("nan")
    ranks = pd.Series(s).rank(method="average").to_numpy(dtype=float)
    rank_sum_pos = float(ranks[y == 1].sum())
    return (rank_sum_pos - positives * (positives + 1) / 2.0) / (positives * negatives)


def average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=float)
    positives = int(y.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-s)
    sorted_y = y[order]
    hit_count = np.cumsum(sorted_y)
    ranks = np.arange(1, sorted_y.shape[0] + 1, dtype=float)
    precision = hit_count / ranks
    return float(precision[sorted_y == 1].sum() / positives)


def precision_at_k(y_true: np.ndarray, scores: np.ndarray, *, k: int) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=float)
    if k <= 0 or y.size == 0:
        return float("nan")
    k = min(k, y.shape[0])
    order = np.argsort(-s)
    return float(y[order[:k]].mean())


def make_deeplob_like_model(feature_count: int, output_classes: int = 2):
    """Return a DeepLOB-like PyTorch module.

    Torch is intentionally imported lazily because it is not a project
    dependency.  Install torch in a research environment before using this
    factory.
    """

    if feature_count < 4:
        raise ValueError("DeepLOB-like model requires at least 4 features")

    import torch  # type: ignore[import-not-found]
    import torch.nn as nn  # type: ignore[import-not-found]

    width_after_conv1 = (feature_count - 2) // 2 + 1
    width_after_conv2 = (width_after_conv1 - 2) // 2 + 1
    if width_after_conv2 < 1:
        raise ValueError(
            f"feature_count={feature_count} is too small after horizontal convolutions"
        )

    class DeepLOBLike(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1 = nn.Sequential(
                nn.Conv2d(1, 32, kernel_size=(1, 2), stride=(1, 2)),
                nn.LeakyReLU(negative_slope=0.01),
                nn.BatchNorm2d(32),
                nn.Conv2d(32, 32, kernel_size=(4, 1)),
                nn.LeakyReLU(negative_slope=0.01),
                nn.BatchNorm2d(32),
                nn.Conv2d(32, 32, kernel_size=(4, 1)),
                nn.LeakyReLU(negative_slope=0.01),
                nn.BatchNorm2d(32),
            )
            self.conv2 = nn.Sequential(
                nn.Conv2d(32, 32, kernel_size=(1, 2), stride=(1, 2)),
                nn.Tanh(),
                nn.BatchNorm2d(32),
                nn.Conv2d(32, 32, kernel_size=(4, 1)),
                nn.Tanh(),
                nn.BatchNorm2d(32),
                nn.Conv2d(32, 32, kernel_size=(4, 1)),
                nn.Tanh(),
                nn.BatchNorm2d(32),
            )
            self.conv3 = nn.Sequential(
                nn.Conv2d(32, 32, kernel_size=(1, width_after_conv2)),
                nn.LeakyReLU(negative_slope=0.01),
                nn.BatchNorm2d(32),
                nn.Conv2d(32, 32, kernel_size=(4, 1)),
                nn.LeakyReLU(negative_slope=0.01),
                nn.BatchNorm2d(32),
                nn.Conv2d(32, 32, kernel_size=(4, 1)),
                nn.LeakyReLU(negative_slope=0.01),
                nn.BatchNorm2d(32),
            )
            self.inp1 = nn.Sequential(
                nn.Conv2d(32, 64, kernel_size=(1, 1)),
                nn.LeakyReLU(negative_slope=0.01),
                nn.BatchNorm2d(64),
                nn.Conv2d(64, 64, kernel_size=(3, 1), padding=(1, 0)),
                nn.LeakyReLU(negative_slope=0.01),
                nn.BatchNorm2d(64),
            )
            self.inp2 = nn.Sequential(
                nn.Conv2d(32, 64, kernel_size=(1, 1)),
                nn.LeakyReLU(negative_slope=0.01),
                nn.BatchNorm2d(64),
                nn.Conv2d(64, 64, kernel_size=(5, 1), padding=(2, 0)),
                nn.LeakyReLU(negative_slope=0.01),
                nn.BatchNorm2d(64),
            )
            self.inp3 = nn.Sequential(
                nn.MaxPool2d((3, 1), stride=(1, 1), padding=(1, 0)),
                nn.Conv2d(32, 64, kernel_size=(1, 1)),
                nn.LeakyReLU(negative_slope=0.01),
                nn.BatchNorm2d(64),
            )
            self.lstm = nn.LSTM(input_size=192, hidden_size=64, num_layers=1, batch_first=True)
            self.fc = nn.Linear(64, output_classes)

        def forward(self, x):  # type: ignore[no-untyped-def]
            if x.ndim != 4:
                raise ValueError("expected x with shape [batch, channel, time, feature]")
            x = self.conv1(x)
            x = self.conv2(x)
            x = self.conv3(x)
            x = torch.cat((self.inp1(x), self.inp2(x), self.inp3(x)), dim=1)
            x = x.permute(0, 2, 1, 3).contiguous()
            x = x.reshape(x.shape[0], x.shape[1], x.shape[2] * x.shape[3])
            x, _ = self.lstm(x)
            return self.fc(x[:, -1, :])

    return DeepLOBLike()
