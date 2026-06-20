"""Dynamics detectors: quiet-to-jump and reversal-signature."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.analyzer.events.common import emit_frame
from src.analyzer.events.direction import infer_trade_direction, mid_at_trade
from src.analyzer.events.registry import register
from src.analyzer.events.types import DayFrame


QUIET_M_DEFAULT = 20
QUIET_K_DEFAULT = 2.0
REVERSAL_W_TICKS_DEFAULT = 50
REVERSAL_K_SIGMA_DEFAULT = 2.0
REVERSAL_SIGMA_WINDOW = 500


@register("quiet_to_jump")
def detect_quiet_to_jump(
    day: DayFrame,
    quiet_len: int = QUIET_M_DEFAULT,
    jump_k: float = QUIET_K_DEFAULT,
) -> pd.DataFrame:
    b = day.book_df.sort_values("timestamp").reset_index(drop=True)
    if len(b) < quiet_len + 1:
        return emit_frame([], day)

    d_mid = b["mid"].diff()
    is_quiet = (d_mid == 0).fillna(False)
    # Count of consecutive preceding quiet rows: rolling sum of the last
    # quiet_len shifted-by-1 values.
    shifted = is_quiet.shift(1).fillna(False).astype("int8")
    rolling_quiet = shifted.rolling(window=quiet_len, min_periods=quiet_len).sum()

    jump_mask = (rolling_quiet == quiet_len) & (d_mid.abs() >= jump_k)

    rows: list[dict] = []
    for i in np.where(jump_mask.fillna(False).to_numpy())[0]:
        jump = float(d_mid.iloc[i])
        rows.append(
            {
                "timestamp": int(b.loc[i, "timestamp"]),
                "detector": "quiet_to_jump",
                "direction": 1 if jump > 0 else -1,
                "price": float(b.loc[i, "mid"]),
                "mid": float(b.loc[i, "mid"]),
                "meta_json": json.dumps(
                    {"jump_size": jump, "quiet_len": int(quiet_len)}
                ),
            }
        )
    return emit_frame(rows, day)


@register("reversal_signature")
def detect_reversal_signature(
    day: DayFrame,
    w_ticks: int = REVERSAL_W_TICKS_DEFAULT,
    k_sigma: float = REVERSAL_K_SIGMA_DEFAULT,
    sigma_window: int = REVERSAL_SIGMA_WINDOW,
) -> pd.DataFrame:
    """A directional trade at t followed within W ticks by mid moving ≥ kσ
    against the trade direction. The event's timestamp is the original trade;
    direction is the trade's direction (i.e. the direction that was FADED)."""
    if day.trades_df is None or day.trades_df.empty:
        return emit_frame([], day)
    b = day.book_df.sort_values("timestamp").reset_index(drop=True)
    if len(b) < sigma_window + 1:
        return emit_frame([], day)

    ts_arr = b["timestamp"].to_numpy()
    mid_arr = b["mid"].to_numpy()
    # Trailing Δmid sigma, recomputed per tick.
    d_mid = b["mid"].diff()
    sigma = d_mid.rolling(window=sigma_window, min_periods=sigma_window // 2).std(ddof=0).to_numpy()

    tr = day.trades_df.sort_values("timestamp").reset_index(drop=True)
    dirs = infer_trade_direction(tr, day.book_df)
    mids_at_tr = mid_at_trade(tr, day.book_df)

    rows: list[dict] = []
    for i, row in tr.iterrows():
        trade_dir = int(dirs.iloc[i])
        if trade_dir == 0:
            continue
        t = int(row["timestamp"])
        idx_now = np.searchsorted(ts_arr, t, side="right") - 1
        if idx_now < 0:
            continue
        sig_now = sigma[idx_now]
        if not np.isfinite(sig_now) or sig_now <= 0:
            continue
        mid_now = mid_arr[idx_now]
        if not np.isfinite(mid_now):
            continue
        # Scan the next W ticks of book rows for a fade >= k*sigma against the trade dir.
        j_end = min(len(b), idx_now + 1 + w_ticks)
        fade_found = False
        fade_idx = -1
        fade_mag = 0.0
        for j in range(idx_now + 1, j_end):
            mj = mid_arr[j]
            if not np.isfinite(mj):
                continue
            delta = mj - mid_now
            # Fade magnitude is the move OPPOSITE to the trade direction.
            opp = -trade_dir * delta
            if opp >= k_sigma * sig_now:
                fade_found = True
                fade_idx = j
                fade_mag = float(opp)
                break
        if not fade_found:
            continue
        rows.append(
            {
                "timestamp": t,
                "detector": "reversal_signature",
                "direction": trade_dir,
                "price": float(row["price"]),
                "mid": float(mids_at_tr.iloc[i]),
                "meta_json": json.dumps(
                    {
                        "fade_tick": int(ts_arr[fade_idx]),
                        "fade_magnitude": fade_mag,
                        "k_sigma": float(k_sigma),
                        "qty": int(row["quantity"]),
                    }
                ),
            }
        )
    return emit_frame(rows, day)
