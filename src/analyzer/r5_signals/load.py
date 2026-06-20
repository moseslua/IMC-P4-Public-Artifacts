"""R5 data ingestion & feature engineering.

Loads semicolon-delimited CSVs from ROUND_5/, concatenates across days,
computes basic features (log returns, spreads, volume imbalance), and
persists as parquet for downstream modules.

All functions are pure: read paths in, write parquet out.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .families import PRODUCT_TO_FAMILY, FAMILIES

# ── Paths ───────────────────────────────────────────────────────────────────

ROUND5_DIR = Path("ROUND_5")
OUTPUT_DIR = Path("data/r5_processed")

PRICE_COLS = [
    "day", "timestamp", "product",
    "bid_price_1", "bid_volume_1",
    "bid_price_2", "bid_volume_2",
    "bid_price_3", "bid_volume_3",
    "ask_price_1", "ask_volume_1",
    "ask_price_2", "ask_volume_2",
    "ask_price_3", "ask_volume_3",
    "mid_price", "profit_and_loss",
]

TRADE_COLS = [
    "timestamp", "buyer", "seller", "symbol", "currency", "price", "quantity",
]


# ── Loading ─────────────────────────────────────────────────────────────────

def load_prices(
    days: tuple[int, ...] = (2, 3, 4),
    round_dir: Path = ROUND5_DIR,
) -> pd.DataFrame:
    """Load and concatenate price CSVs across days.

    Returns DataFrame with all PRICE_COLS plus 'family' column.
    """
    frames = []
    for day in days:
        path = round_dir / f"prices_round_5_day_{day}.csv"
        df = pd.read_csv(path, sep=";")
        df["family"] = df["product"].map(PRODUCT_TO_FAMILY)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    # Fill NaN book levels with 0 (missing bid/ask levels)
    for col in out.columns:
        if "price" in col or "volume" in col:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def load_trades(
    days: tuple[int, ...] = (2, 3, 4),
    round_dir: Path = ROUND5_DIR,
) -> pd.DataFrame:
    """Load and concatenate trade CSVs across days.

    Returns DataFrame with all TRADE_COLS plus 'day' column (inferred from
    filename since trade CSVs don't include day).
    """
    frames = []
    for day in days:
        path = round_dir / f"trades_round_5_day_{day}.csv"
        df = pd.read_csv(path, sep=";")
        df["day"] = day
        df["family"] = df["symbol"].map(PRODUCT_TO_FAMILY)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


# ── Pivot to wide format ────────────────────────────────────────────────────

def pivot_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Pivot long-format prices to wide: rows=(day,timestamp), cols=product mid_price.

    Also attaches bid/ask best prices and volumes.
    """
    idx = ["day", "timestamp"]
    # Mid-price pivot
    mid = prices.pivot_table(index=idx, columns="product", values="mid_price")
    mid.columns = [f"{c}_mid" for c in mid.columns]

    # Best bid/ask
    bb = prices.pivot_table(index=idx, columns="product", values="bid_price_1")
    bb.columns = [f"{c}_bb" for c in bb.columns]
    ba = prices.pivot_table(index=idx, columns="product", values="ask_price_1")
    ba.columns = [f"{c}_ba" for c in ba.columns]
    bv = prices.pivot_table(index=idx, columns="product", values="bid_volume_1")
    bv.columns = [f"{c}_bv" for c in bv.columns]
    av = prices.pivot_table(index=idx, columns="product", values="ask_volume_1")
    av.columns = [f"{c}_av" for c in av.columns]

    wide = pd.concat([mid, bb, ba, bv, av], axis=1).sort_index()
    return wide


# ── Feature engineering ────────────────────────────────────────────────────

def compute_log_returns(wide: pd.DataFrame) -> pd.DataFrame:
    """Compute log returns for all mid-price columns.

    Returns a DataFrame with '_logret' suffix columns.
    """
    mid_cols = [c for c in wide.columns if c.endswith("_mid")]
    ret = pd.DataFrame(index=wide.index)
    for col in mid_cols:
        prices = wide[col].replace(0, np.nan)
        ret[col.replace("_mid", "_logret")] = np.log(prices).diff()
    return ret


def compute_spreads(wide: pd.DataFrame) -> pd.DataFrame:
    """Compute bid-ask spread for all products.

    Returns DataFrame with '_spread' suffix columns.
    """
    products = sorted(set(
        c.replace("_bb", "").replace("_ba", "")
        for c in wide.columns if c.endswith("_bb") or c.endswith("_ba")
    ))
    spreads = pd.DataFrame(index=wide.index)
    for prod in products:
        bb_col = f"{prod}_bb"
        ba_col = f"{prod}_ba"
        if bb_col in wide.columns and ba_col in wide.columns:
            spreads[f"{prod}_spread"] = wide[ba_col] - wide[bb_col]
    return spreads


def compute_volume_imbalance(wide: pd.DataFrame) -> pd.DataFrame:
    """Compute volume imbalance = (bid_vol - ask_vol) / (bid_vol + ask_vol).

    Returns DataFrame with '_vimb' suffix columns.
    """
    products = sorted(set(
        c.replace("_bv", "").replace("_av", "")
        for c in wide.columns if c.endswith("_bv") or c.endswith("_av")
    ))
    vimb = pd.DataFrame(index=wide.index)
    for prod in products:
        bv_col = f"{prod}_bv"
        av_col = f"{prod}_av"
        if bv_col in wide.columns and av_col in wide.columns:
            total = wide[bv_col] + wide[av_col]
            vimb[f"{prod}_vimb"] = np.where(
                total > 0,
                (wide[bv_col] - wide[av_col]) / total,
                0.0,
            )
    return vimb


def compute_family_returns(
    wide: pd.DataFrame,
    log_returns: pd.DataFrame,
) -> pd.DataFrame:
    """Compute equal-weighted family return for each family.

    Returns DataFrame with '{FAMILY}_famret' columns.
    """
    fam_rets = pd.DataFrame(index=log_returns.index)
    for fam_name, fam in FAMILIES.items():
        cols = [f"{p}_logret" for p in fam.products]
        existing = [c for c in cols if c in log_returns.columns]
        if existing:
            fam_rets[f"{fam_name}_famret"] = log_returns[existing].mean(axis=1)
    return fam_rets


# ── Save / load parquet ────────────────────────────────────────────────────

def save_processed(
    wide: pd.DataFrame,
    log_returns: pd.DataFrame,
    spreads: pd.DataFrame,
    volume_imbalance: pd.DataFrame,
    family_returns: pd.DataFrame,
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, Path]:
    """Persist all processed DataFrames to parquet.

    Returns dict mapping artifact name → file path.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, df in [
        ("prices", wide),
        ("log_returns", log_returns),
        ("spreads", spreads),
        ("volume_imbalance", volume_imbalance),
        ("family_returns", family_returns),
    ]:
        p = output_dir / f"{name}.parquet"
        df.to_parquet(p, engine="pyarrow")
        paths[name] = p
    return paths


def load_processed(output_dir: Path = OUTPUT_DIR) -> dict[str, pd.DataFrame]:
    """Load previously saved parquet artifacts."""
    artifacts = {}
    for name in ("prices", "log_returns", "spreads", "volume_imbalance", "family_returns"):
        p = output_dir / f"{name}.parquet"
        if p.exists():
            artifacts[name] = pd.read_parquet(p)
    return artifacts


# ── Full pipeline ──────────────────────────────────────────────────────────

def run_pipeline(
    days: tuple[int, ...] = (2, 3, 4),
    round_dir: Path = ROUND5_DIR,
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, Path]:
    """Run the full ingestion → feature engineering → save pipeline.

    Returns dict of artifact name → parquet path.
    """
    prices = load_prices(days, round_dir)
    wide = pivot_prices(prices)
    log_returns = compute_log_returns(wide)
    spreads = compute_spreads(wide)
    vimb = compute_volume_imbalance(wide)
    fam_rets = compute_family_returns(wide, log_returns)

    return save_processed(wide, log_returns, spreads, vimb, fam_rets, output_dir)
