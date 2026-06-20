#!/usr/bin/env python3
"""Train or export an offline DeepLOB-style Mark 67 predictor.

The target is strict-future Mark 67 VELVET buy arrival.  This script is
research-only: it does not emit a Prosperity strategy and it does not add a
runtime dependency to submitted code.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.analyzer.r4_mark67_deeplob import (  # noqa: E402
    DEFAULT_DERIVED_DIR,
    MARK67,
    UNDERLYING,
    WindowedDataset,
    binary_metrics,
    build_mark67_frame,
    build_windowed_dataset,
    load_research_tables,
    make_deeplob_like_model,
    normalize_train_test,
    select_feature_columns,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--derived-dir", default=str(DEFAULT_DERIVED_DIR))
    parser.add_argument(
        "--out-dir",
        default=str(DEFAULT_DERIVED_DIR / "mark67-deeplob"),
        help="Directory for metrics, metadata, and optional NPZ artifacts.",
    )
    parser.add_argument("--product", default=UNDERLYING)
    parser.add_argument("--mark", default=MARK67)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--lookback", type=int, default=100)
    parser.add_argument(
        "--model",
        choices=("baseline", "dataset", "deeplob"),
        default="baseline",
        help=(
            "baseline uses a leakage-safe sklearn current-row classifier; "
            "dataset writes DeepLOB windows; deeplob trains the optional torch model"
        ),
    )
    parser.add_argument(
        "--include-context",
        action="store_true",
        help="Append slower non-leaky context features beyond the default 40-column LOB set.",
    )
    parser.add_argument(
        "--include-counterparty",
        action="store_true",
        help="Append role-adjusted counterparty flow features.",
    )
    parser.add_argument(
        "--flatten-window",
        action="store_true",
        help=(
            "For baseline only, train on flattened lookback windows instead of "
            "current-row features."
        ),
    )
    parser.add_argument(
        "--write-npz",
        action="store_true",
        help="Persist the DeepLOB window tensor.",
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "mps"),
        default="auto",
        help="Torch device for --model deeplob.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-train-samples",
        type=int,
        default=0,
        help="Optional cap per train fold for fast smoke runs; 0 means no cap.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    feature_panel, trades = load_research_tables(args.derived_dir)
    frame = build_mark67_frame(
        feature_panel,
        trades,
        product=args.product,
        mark=args.mark,
        horizon=args.horizon,
    )
    feature_columns = select_feature_columns(
        frame,
        include_context=args.include_context,
        include_counterparty=args.include_counterparty,
    )
    label_column = f"mark67_buy_next_{args.horizon}"

    metadata = {
        "product": args.product,
        "mark": args.mark,
        "horizon": args.horizon,
        "lookback": args.lookback,
        "model": args.model,
        "include_context": bool(args.include_context),
        "include_counterparty": bool(args.include_counterparty),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "max_train_samples": int(args.max_train_samples),
        "device": args.device,
        "seed": int(args.seed),
        "feature_count": len(feature_columns),
        "feature_columns": list(feature_columns),
        "frame_rows": int(frame.shape[0]),
        "mark67_current_events": int(frame["mark67_buy_now"].sum()),
        "label_positives": int(frame[label_column].sum()),
        "label_base_rate": float(frame[label_column].mean()),
    }
    run_stem = f"mark67_h{args.horizon}_{args.model}"
    if args.model != "baseline" or args.flatten_window:
        run_stem = f"mark67_h{args.horizon}_lookback{args.lookback}_{args.model}"
    metadata_path = out_dir / f"{run_stem}_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")

    if args.model == "baseline" and not args.flatten_window:
        metrics = run_current_row_baseline(frame, feature_columns, label_column)
        metrics_path = out_dir / f"mark67_h{args.horizon}_current_row_baseline.csv"
        metrics.to_csv(metrics_path, index=False)
        print(metrics.to_string(index=False))
        print(f"wrote {metrics_path}")
        print(f"wrote {metadata_path}")
        return 0

    dataset = build_windowed_dataset(
        frame,
        feature_columns=feature_columns,
        label_column=label_column,
        lookback=args.lookback,
        horizon=args.horizon,
    )
    dataset_metadata = dataset.metadata()
    dataset_metadata_path = out_dir / f"mark67_h{args.horizon}_lookback{args.lookback}_dataset.json"
    dataset_metadata_path.write_text(json.dumps(dataset_metadata, indent=2, sort_keys=True) + "\n")

    if args.write_npz or args.model == "dataset":
        npz_path = out_dir / f"mark67_h{args.horizon}_lookback{args.lookback}.npz"
        np.savez_compressed(
            npz_path,
            x=dataset.x,
            y=dataset.y,
            day=dataset.day,
            timestamp=dataset.timestamp,
            feature_columns=np.array(dataset.feature_columns),
            label_column=np.array([dataset.label_column]),
        )
        print(f"wrote {npz_path}")

    if args.model == "dataset":
        print(json.dumps(dataset_metadata, indent=2, sort_keys=True))
        print(f"wrote {dataset_metadata_path}")
        print(f"wrote {metadata_path}")
        return 0

    if args.model == "baseline":
        metrics = run_window_baseline(dataset, max_train_samples=args.max_train_samples)
        metrics_path = (
            out_dir / f"mark67_h{args.horizon}_lookback{args.lookback}_window_baseline.csv"
        )
        metrics.to_csv(metrics_path, index=False)
        print(metrics.to_string(index=False))
        print(f"wrote {metrics_path}")
        print(f"wrote {dataset_metadata_path}")
        print(f"wrote {metadata_path}")
        return 0

    metrics = run_torch_deeplob(
        dataset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        max_train_samples=args.max_train_samples,
        device_name=args.device,
        seed=args.seed,
    )
    metrics_path = out_dir / f"mark67_h{args.horizon}_lookback{args.lookback}_deeplob.csv"
    metrics.to_csv(metrics_path, index=False)
    print(metrics.to_string(index=False))
    print(f"wrote {metrics_path}")
    print(f"wrote {dataset_metadata_path}")
    print(f"wrote {metadata_path}")
    return 0


def run_current_row_baseline(
    frame: pd.DataFrame,
    feature_columns: tuple[str, ...],
    label_column: str,
) -> pd.DataFrame:
    """Fast day-walk-forward baseline on current-row non-leaky features."""

    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
    except ImportError as exc:  # pragma: no cover - depends on local env
        raise SystemExit("scikit-learn is needed for --model baseline") from exc

    rows = []
    for test_day in sorted(frame["day"].unique()):
        train = frame[frame["day"].ne(test_day)]
        test = frame[frame["day"].eq(test_day)]
        if train[label_column].nunique() < 2 or test[label_column].nunique() < 2:
            continue
        x_train = _clean_frame(train, feature_columns)
        x_test = _clean_frame(test, feature_columns)
        model = HistGradientBoostingClassifier(
            max_iter=80,
            learning_rate=0.06,
            max_leaf_nodes=15,
            l2_regularization=0.1,
            random_state=42,
        )
        model.fit(x_train, train[label_column].to_numpy(dtype=np.int64))
        scores = model.predict_proba(x_test)[:, 1]
        rows.append(
            binary_metrics(
                test[label_column].to_numpy(dtype=np.int64),
                scores,
                test_day=int(test_day),
            ).to_dict()
        )
    return pd.DataFrame(rows)


def run_window_baseline(dataset: WindowedDataset, *, max_train_samples: int = 0) -> pd.DataFrame:
    """Day-walk-forward sklearn baseline on flattened windows."""

    try:
        from sklearn.ensemble import HistGradientBoostingClassifier
    except ImportError as exc:  # pragma: no cover - depends on local env
        raise SystemExit("scikit-learn is needed for --model baseline") from exc

    rows = []
    for test_day in sorted(np.unique(dataset.day)):
        train_mask = dataset.day != test_day
        test_mask = dataset.day == test_day
        y_train = dataset.y[train_mask]
        y_test = dataset.y[test_mask]
        if np.unique(y_train).shape[0] < 2 or np.unique(y_test).shape[0] < 2:
            continue
        x_train, x_test, _, _ = normalize_train_test(dataset.x[train_mask], dataset.x[test_mask])
        x_train = x_train.reshape(x_train.shape[0], -1)
        x_test = x_test.reshape(x_test.shape[0], -1)
        if max_train_samples and x_train.shape[0] > max_train_samples:
            rng = np.random.default_rng(42)
            keep = rng.choice(x_train.shape[0], size=max_train_samples, replace=False)
            x_train = x_train[keep]
            y_train = y_train[keep]
        model = HistGradientBoostingClassifier(
            max_iter=80,
            learning_rate=0.06,
            max_leaf_nodes=15,
            l2_regularization=0.1,
            random_state=42,
        )
        model.fit(x_train, y_train)
        scores = model.predict_proba(x_test)[:, 1]
        rows.append(binary_metrics(y_test, scores, test_day=int(test_day)).to_dict())
    return pd.DataFrame(rows)


def run_torch_deeplob(
    dataset: WindowedDataset,
    *,
    epochs: int,
    batch_size: int,
    max_train_samples: int = 0,
    device_name: str = "auto",
    seed: int = 42,
) -> pd.DataFrame:
    """Train the optional DeepLOB-like torch model in leave-one-day-out folds."""

    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError as exc:  # pragma: no cover - torch is optional
        raise SystemExit(
            "PyTorch is not installed. Use --model dataset or install torch in a "
            "research environment to run --model deeplob."
        ) from exc

    rows = []
    device = _resolve_torch_device(torch, device_name)
    torch.manual_seed(seed)
    np.random.seed(seed)
    print(f"torch_device={device}", flush=True)
    for test_day in sorted(np.unique(dataset.day)):
        train_mask = dataset.day != test_day
        test_mask = dataset.day == test_day
        y_train = dataset.y[train_mask]
        y_test = dataset.y[test_mask]
        if np.unique(y_train).shape[0] < 2 or np.unique(y_test).shape[0] < 2:
            continue
        x_train, x_test, _, _ = normalize_train_test(dataset.x[train_mask], dataset.x[test_mask])
        if max_train_samples and x_train.shape[0] > max_train_samples:
            rng = np.random.default_rng(seed)
            keep = rng.choice(x_train.shape[0], size=max_train_samples, replace=False)
            x_train = x_train[keep]
            y_train = y_train[keep]
        print(
            f"fold day={int(test_day)} train={x_train.shape[0]} "
            f"test={x_test.shape[0]} positives={int(y_test.sum())}",
            flush=True,
        )

        model = make_deeplob_like_model(dataset.x.shape[2], output_classes=2).to(device)
        pos = max(1, int(y_train.sum()))
        neg = max(1, int(y_train.shape[0] - y_train.sum()))
        weights = torch.tensor([1.0, neg / pos], dtype=torch.float32, device=device)
        criterion = nn.CrossEntropyLoss(weight=weights)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

        train_ds = TensorDataset(
            torch.tensor(x_train[:, None, :, :], dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.long),
        )
        loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        model.train()
        for _ in range(max(1, epochs)):
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(batch_x), batch_y)
                loss.backward()
                optimizer.step()
            print(
                f"  epoch={_ + 1}/{max(1, epochs)} loss={loss.detach().item():.6f}",
                flush=True,
            )

        model.eval()
        with torch.no_grad():
            logits = model(torch.tensor(x_test[:, None, :, :], dtype=torch.float32, device=device))
            scores = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        rows.append(binary_metrics(y_test, scores, test_day=int(test_day)).to_dict())
    return pd.DataFrame(rows)


def _resolve_torch_device(torch_module, device_name: str):  # type: ignore[no-untyped-def]
    if device_name == "auto":
        if torch_module.cuda.is_available():
            return torch_module.device("cuda")
        if (
            hasattr(torch_module.backends, "mps")
            and torch_module.backends.mps.is_available()
        ):
            return torch_module.device("mps")
        return torch_module.device("cpu")
    if device_name == "cuda" and not torch_module.cuda.is_available():
        raise SystemExit("requested --device cuda, but CUDA is unavailable")
    if device_name == "mps" and not (
        hasattr(torch_module.backends, "mps") and torch_module.backends.mps.is_available()
    ):
        raise SystemExit("requested --device mps, but MPS is unavailable")
    return torch_module.device(device_name)


def _clean_frame(frame: pd.DataFrame, feature_columns: tuple[str, ...]) -> np.ndarray:
    return (
        frame.loc[:, feature_columns]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .to_numpy(dtype=np.float32)
    )


if __name__ == "__main__":
    sys.exit(main())
