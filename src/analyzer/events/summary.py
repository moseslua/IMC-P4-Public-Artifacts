"""Per-class effect-size summary computed from annotated events."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.analyzer.events.schema import HORIZONS


def per_class(events_df: pd.DataFrame, horizons: tuple[int, ...] = HORIZONS) -> pd.DataFrame:
    """Return one row per detector class with n, means, effects, hit-rate.

    Effect under a baseline: ``(mean(edge) - mean(base)) / sd(base)``.
    Hit rate at h=100: ``P(edge_100 > 0)``.
    """
    if events_df.empty:
        cols = ["detector", "n_total"]
        for h in horizons:
            cols.extend(
                [
                    f"n_{h}",
                    f"mean_edge_{h}",
                    f"mean_rand_{h}",
                    f"mean_local_{h}",
                    f"eff_rand_{h}",
                    f"eff_local_{h}",
                ]
            )
        cols.append("hit_rate_100")
        return pd.DataFrame(columns=cols)

    rows: list[dict] = []
    for det, g in events_df.groupby("detector", observed=True):
        row: dict = {"detector": str(det), "n_total": len(g)}
        for h in horizons:
            edge = g[f"edge_{h}"].dropna()
            rand = g[f"base_rand_{h}"].dropna()
            rand_std_series = g[f"base_rand_std_{h}"].dropna() if f"base_rand_std_{h}" in g.columns else pd.Series(dtype="float64")
            local = g[f"base_local_{h}"].dropna()
            row[f"n_{h}"] = int(edge.size)
            row[f"mean_edge_{h}"] = float(edge.mean()) if edge.size else np.nan
            row[f"mean_rand_{h}"] = float(rand.mean()) if rand.size else np.nan
            row[f"mean_local_{h}"] = float(local.mean()) if local.size else np.nan
            # eff_rand uses the population-distribution std carried on each
            # event row (same value per (direction, horizon) within the day).
            rand_scale = float(rand_std_series.iloc[0]) if not rand_std_series.empty else 0.0
            if edge.size and rand.size and rand_scale > 0:
                row[f"eff_rand_{h}"] = (float(edge.mean()) - float(rand.mean())) / rand_scale
            else:
                row[f"eff_rand_{h}"] = np.nan
            # eff_local uses the cross-event std of the local baseline, since
            # base_local varies per event.
            if local.size >= 2 and local.std(ddof=0) > 0:
                row[f"eff_local_{h}"] = (
                    (float(edge.mean()) - float(local.mean())) / float(local.std(ddof=0))
                )
            else:
                row[f"eff_local_{h}"] = np.nan
        # Hit-rate at h=100 — sign-consistency of forward edge.
        edge_100 = g["edge_100"].dropna()
        row["hit_rate_100"] = float((edge_100 > 0).mean()) if edge_100.size else np.nan
        rows.append(row)
    return pd.DataFrame(rows)
