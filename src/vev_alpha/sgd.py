"""SGD weight tuning for the VEV signal stack."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.vev_alpha.config import VevAlphaConfig

SIGNAL_COLUMNS: dict[str, str] = {
    "trend": "mid_trend_z",
    "butterfly": "butterfly_alpha",
    "migration": "migration_z",
    "probability": "prob_curvature_z",
    "spot_spread": "spot_spread_lead_signal",
}


@dataclass(frozen=True, slots=True)
class SgdWeightTuningConfig:
    """Parameters for online elastic-net SGD."""

    horizon: int = 20
    epochs: int = 8
    learning_rate: float = 0.025
    l1: float = 0.0005
    l2: float = 0.005
    clip_gradient: float = 5.0
    max_abs_weight: float = 10.0
    min_train_rows: int = 200
    random_seed: int = 17
    signal_columns: dict[str, str] | None = None


@dataclass(frozen=True, slots=True)
class SgdFoldResult:
    """One walk-forward fold diagnostic."""

    train_days: tuple[int, ...]
    test_days: tuple[int, ...]
    train_rows: int
    test_rows: int
    train_mse: float
    test_mse: float


@dataclass(frozen=True, slots=True)
class SgdWeightTuningResult:
    """Learned signal-stack weights and diagnostics."""

    weights: dict[str, float]
    intercept: float
    feature_mean: dict[str, float]
    feature_std: dict[str, float]
    target_mean: float
    target_std: float
    train_rows: int
    folds: list[SgdFoldResult]
    config: SgdWeightTuningConfig

    def to_json_dict(self) -> dict[str, object]:
        return {
            "weights": self.weights,
            "intercept": self.intercept,
            "feature_mean": self.feature_mean,
            "feature_std": self.feature_std,
            "target_mean": self.target_mean,
            "target_std": self.target_std,
            "train_rows": self.train_rows,
            "folds": [asdict(fold) for fold in self.folds],
            "config": asdict(self.config),
        }

    def write(self, output_dir: str | Path) -> Path:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        path = out / "sgd_weights.json"
        path.write_text(json.dumps(self.to_json_dict(), indent=2, sort_keys=True) + "\n")
        return path


def build_sgd_training_frame(
    features: pd.DataFrame,
    *,
    config: SgdWeightTuningConfig | None = None,
) -> pd.DataFrame:
    """Build leak-safe training rows for signal-weight learning."""
    cfg = config or SgdWeightTuningConfig()
    signal_columns = cfg.signal_columns or SIGNAL_COLUMNS
    missing = [col for col in signal_columns.values() if col not in features.columns]
    if missing:
        raise ValueError(f"missing SGD signal columns: {missing}")
    if "mid_factor" not in features.columns:
        raise ValueError("missing required target column: mid_factor")

    rows = features[["day", "timestamp", "mid_factor", *signal_columns.values()]].copy()
    rows["core_quality_pass"] = features.get("core_quality_pass", True)
    rows["segment_break"] = features.get("segment_break", False)
    rows = rows.sort_values(["day", "timestamp"]).reset_index(drop=True)
    target_parts: list[pd.Series] = []
    for _day, group in rows.groupby("day", sort=False):
        target = group["mid_factor"].shift(-cfg.horizon) - group["mid_factor"]
        target_parts.append(target)
    rows["future_mid_factor_return"] = pd.concat(target_parts).sort_index()
    rename = {column: name for name, column in signal_columns.items()}
    rows = rows.rename(columns=rename)
    keep_cols = ["day", "timestamp", *signal_columns.keys(), "future_mid_factor_return"]
    rows = rows[rows["core_quality_pass"].astype(bool) & ~rows["segment_break"].astype(bool)]
    rows = rows.replace([np.inf, -np.inf], np.nan)
    return rows[keep_cols].dropna().reset_index(drop=True)


def tune_signal_weights_sgd(
    features: pd.DataFrame,
    *,
    config: SgdWeightTuningConfig | None = None,
) -> SgdWeightTuningResult:
    """Fit regularized signal weights with walk-forward SGD."""
    cfg = config or SgdWeightTuningConfig()
    frame = build_sgd_training_frame(features, config=cfg)
    signal_names = tuple((cfg.signal_columns or SIGNAL_COLUMNS).keys())
    if frame.shape[0] < max(5, cfg.min_train_rows):
        raise ValueError(f"not enough SGD training rows: {frame.shape[0]}")

    folds = _walk_forward_folds(frame, min_train_rows=cfg.min_train_rows)
    fold_results: list[SgdFoldResult] = []
    for train_idx, test_idx in folds:
        train = frame.iloc[train_idx]
        test = frame.iloc[test_idx]
        model = _fit_sgd_frame(train, signal_names, cfg)
        fold_results.append(
            SgdFoldResult(
                train_days=tuple(int(day) for day in sorted(train["day"].unique())),
                test_days=tuple(int(day) for day in sorted(test["day"].unique())),
                train_rows=int(len(train)),
                test_rows=int(len(test)),
                train_mse=_mse(train, model, signal_names),
                test_mse=_mse(test, model, signal_names),
            )
        )

    final_model = _fit_sgd_frame(frame, signal_names, cfg)
    weights = _rescale_weights(final_model, signal_names)
    return SgdWeightTuningResult(
        weights=weights,
        intercept=float(final_model["intercept_raw"]),
        feature_mean={
            name: float(final_model["feature_mean"][idx])
            for idx, name in enumerate(signal_names)
        },
        feature_std={
            name: float(final_model["feature_std"][idx])
            for idx, name in enumerate(signal_names)
        },
        target_mean=float(final_model["target_mean"]),
        target_std=float(final_model["target_std"]),
        train_rows=int(len(frame)),
        folds=fold_results,
        config=cfg,
    )


def apply_sgd_weights(
    base_config: VevAlphaConfig,
    result: SgdWeightTuningResult,
    *,
    normalize_abs_sum: bool = True,
) -> VevAlphaConfig:
    """Return a config whose signal weights come from SGD."""
    from dataclasses import replace

    weights = dict(result.weights)
    if normalize_abs_sum:
        total = sum(abs(value) for value in weights.values())
        if total > 1e-12:
            weights = {key: value / total for key, value in weights.items()}
    return replace(base_config, signal_weights=weights)


def _fit_sgd_frame(
    frame: pd.DataFrame,
    signal_names: tuple[str, ...],
    cfg: SgdWeightTuningConfig,
) -> dict[str, object]:
    x_raw = frame[list(signal_names)].astype(float).to_numpy()
    y_raw = frame["future_mid_factor_return"].astype(float).to_numpy()
    x_mean = x_raw.mean(axis=0)
    x_std = x_raw.std(axis=0)
    x_std = np.where(x_std > 1e-12, x_std, 1.0)
    y_mean = float(y_raw.mean())
    y_std = float(y_raw.std())
    if y_std <= 1e-12:
        y_std = 1.0
    x = (x_raw - x_mean) / x_std
    y = (y_raw - y_mean) / y_std
    weights = np.zeros(x.shape[1], dtype=float)
    bias = 0.0
    rng = np.random.default_rng(cfg.random_seed)
    for epoch in range(cfg.epochs):
        order = rng.permutation(x.shape[0])
        lr = cfg.learning_rate / math.sqrt(epoch + 1.0)
        for row_idx in order:
            prediction = float(bias + x[row_idx] @ weights)
            error = prediction - float(y[row_idx])
            if not math.isfinite(error):
                weights = np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)
                bias = 0.0
                continue
            error = max(-cfg.clip_gradient, min(cfg.clip_gradient, error))
            grad_w = error * x[row_idx] + cfg.l2 * weights + cfg.l1 * np.sign(weights)
            grad_b = error
            grad_norm = float(np.linalg.norm(grad_w))
            if grad_norm > cfg.clip_gradient > 0:
                grad_w = grad_w * (cfg.clip_gradient / grad_norm)
            weights -= lr * grad_w
            bias -= lr * grad_b
            weights = np.clip(
                np.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0),
                -cfg.max_abs_weight,
                cfg.max_abs_weight,
            )
            bias = max(-cfg.max_abs_weight, min(cfg.max_abs_weight, bias))
    intercept_raw = y_mean + y_std * (bias - np.sum(weights * x_mean / x_std))
    return {
        "weights_scaled": weights,
        "bias_scaled": bias,
        "feature_mean": x_mean,
        "feature_std": x_std,
        "target_mean": y_mean,
        "target_std": y_std,
        "intercept_raw": intercept_raw,
    }


def _rescale_weights(model: dict[str, object], signal_names: tuple[str, ...]) -> dict[str, float]:
    weights_scaled = np.asarray(model["weights_scaled"], dtype=float)
    x_std = np.asarray(model["feature_std"], dtype=float)
    y_std = float(model["target_std"])
    raw_weights = y_std * weights_scaled / x_std
    return {name: float(weight) for name, weight in zip(signal_names, raw_weights)}


def _predict(
    frame: pd.DataFrame,
    model: dict[str, object],
    signal_names: tuple[str, ...],
) -> np.ndarray:
    x = frame[list(signal_names)].astype(float).to_numpy()
    x_mean = np.asarray(model["feature_mean"], dtype=float)
    x_std = np.asarray(model["feature_std"], dtype=float)
    x_std = np.where(np.isfinite(x_std) & (x_std > 1e-12), x_std, 1.0)
    weights = np.clip(
        np.nan_to_num(np.asarray(model["weights_scaled"], dtype=float), nan=0.0),
        -10.0,
        10.0,
    )
    bias = float(np.nan_to_num(float(model["bias_scaled"]), nan=0.0))
    y_mean = float(model["target_mean"])
    y_std = float(model["target_std"])
    if not math.isfinite(y_mean):
        y_mean = 0.0
    if not math.isfinite(y_std) or y_std <= 1e-12:
        y_std = 1.0
    x_scaled = np.clip(np.nan_to_num((x - x_mean) / x_std, nan=0.0), -20.0, 20.0)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        linear = bias + x_scaled @ weights
    linear = np.nan_to_num(linear, nan=0.0, posinf=0.0, neginf=0.0)
    return y_mean + y_std * linear


def _mse(frame: pd.DataFrame, model: dict[str, object], signal_names: tuple[str, ...]) -> float:
    if frame.empty:
        return float("nan")
    prediction = _predict(frame, model, signal_names)
    y = frame["future_mid_factor_return"].astype(float).to_numpy()
    return float(np.mean((prediction - y) ** 2))


def _walk_forward_folds(
    frame: pd.DataFrame,
    *,
    min_train_rows: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    days = [int(day) for day in sorted(frame["day"].unique())]
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    if len(days) >= 2:
        for idx in range(1, len(days)):
            train_days = set(days[:idx])
            test_days = {days[idx]}
            train_idx = frame.index[frame["day"].isin(train_days)].to_numpy()
            test_idx = frame.index[frame["day"].isin(test_days)].to_numpy()
            if train_idx.size >= min_train_rows and test_idx.size:
                folds.append((train_idx, test_idx))
    if folds:
        return folds

    cutoff = int(len(frame) * 0.65)
    if cutoff < min_train_rows or cutoff >= len(frame):
        cutoff = max(1, min(len(frame) - 1, min_train_rows))
    return [(np.arange(0, cutoff), np.arange(cutoff, len(frame)))]
