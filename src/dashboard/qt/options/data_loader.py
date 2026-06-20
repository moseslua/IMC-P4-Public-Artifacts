"""Lazy loader for options replay data."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pandas as pd


class OptionsDataLoader:
    """Loads options chain snapshots and derived feeds on demand.

    Parameters
    ----------
    chain_df:
        Must contain at least ``timestamp`` and ``strike`` columns.
        Expected additional columns: ``bid``, ``ask``, ``mid``, ``iv``,
        ``smile_residual``, ``underlying_mid``.
    greeks_df:
        Optional greeks DataFrame with ``timestamp``, ``strike``,
        ``delta``, ``gamma``, ``theta``, ``vega``.
    opportunities_df, regime_df, alerts_df, positions_df, pnl_attribution_df,
    arb_violations_df:
        Optional precomputed artifacts from the options analytics pipeline.
        When omitted, panels compute lightweight derived views lazily from the
        chain/greeks data where possible.
    """

    def __init__(
        self,
        chain_df: pd.DataFrame,
        greeks_df: pd.DataFrame | None = None,
        opportunities_df: pd.DataFrame | None = None,
        regime_df: pd.DataFrame | None = None,
        alerts_df: pd.DataFrame | None = None,
        positions_df: pd.DataFrame | None = None,
        pnl_attribution_df: pd.DataFrame | None = None,
        arb_violations_df: pd.DataFrame | None = None,
        fit_quality_df: pd.DataFrame | None = None,
        option_fills_df: pd.DataFrame | None = None,
    ) -> None:
        if chain_df.empty or "timestamp" not in chain_df.columns:
            raise ValueError("chain_df must be non-empty and contain 'timestamp' column")
        self.chain_df = _with_common_aliases(chain_df.copy())
        self.greeks_df = greeks_df.copy() if greeks_df is not None else None
        self.opportunities_df = (
            opportunities_df.copy() if opportunities_df is not None else None
        )
        self.regime_df = regime_df.copy() if regime_df is not None else None
        self.alerts_df = alerts_df.copy() if alerts_df is not None else None
        self.positions_df = (
            positions_df.copy()
            if positions_df is not None
            else _positions_from_greeks(self.greeks_df)
        )
        self.pnl_attribution_df = (
            pnl_attribution_df.copy() if pnl_attribution_df is not None else None
        )
        self.arb_violations_df = (
            arb_violations_df.copy() if arb_violations_df is not None else None
        )
        self.fit_quality_df = (
            fit_quality_df.copy() if fit_quality_df is not None else None
        )
        self.option_fills_df = (
            option_fills_df.copy() if option_fills_df is not None else None
        )
        self.timestamps = sorted(chain_df["timestamp"].unique().tolist())
        self._computed_opportunities: pd.DataFrame | None = None
        self._computed_alerts: pd.DataFrame | None = None
        self._computed_violations: pd.DataFrame | None = None
        self._computed_pnl: pd.DataFrame | None = None

    @classmethod
    def from_run_dir(cls, run_dir: str | Path) -> "OptionsDataLoader":
        """Create a loader from the parquet artifacts named in ``options-todolist.md``."""
        root = Path(run_dir)
        chain = _read_required(root / "options_snapshot.parquet")
        return cls(
            chain,
            greeks_df=_read_optional(root / "portfolio_greeks.parquet"),
            opportunities_df=_read_optional(root / "opportunity_feed.parquet"),
            regime_df=_read_optional(root / "regime_state.parquet"),
            alerts_df=_read_optional(root / "unusual_activity.parquet"),
            positions_df=_read_optional(root / "positions.parquet"),
            pnl_attribution_df=_read_optional(root / "pnl_attribution.parquet"),
            arb_violations_df=_read_optional(root / "arb_violations.parquet"),
            fit_quality_df=_read_optional(root / "smile_fit_quality.parquet"),
            option_fills_df=_read_optional(root / "option_fills.parquet"),
        )

    def snapshot_at(self, timestamp: int) -> pd.DataFrame:
        """Return chain rows for one timestamp."""
        return self.chain_df[self.chain_df["timestamp"] == timestamp].copy()

    def greeks_at(self, timestamp: int) -> pd.DataFrame | None:
        """Return greeks rows for one timestamp, or ``None`` if unavailable."""
        if self.greeks_df is None:
            return None
        return self.greeks_df[self.greeks_df["timestamp"] == timestamp].copy()

    def positions_at(self, timestamp: int) -> pd.DataFrame | None:
        """Return position rows for one timestamp, or ``None`` if unavailable."""
        if self.positions_df is None:
            return None
        return self.positions_df[self.positions_df["timestamp"] == timestamp].copy()

    def opportunities_at(self, timestamp: int) -> pd.DataFrame:
        """Return opportunity-feed rows for one timestamp."""
        feed = self.opportunities()
        if feed.empty or "timestamp" not in feed.columns:
            return feed.copy()
        return feed[feed["timestamp"] == timestamp].copy()

    def opportunities(self) -> pd.DataFrame:
        """Return the full opportunity feed."""
        return self._opportunities().copy()

    def alerts_at(self, timestamp: int) -> pd.DataFrame:
        """Return unusual-activity rows for one timestamp."""
        alerts = self.alerts()
        if alerts.empty or "timestamp" not in alerts.columns:
            return alerts.copy()
        return alerts[alerts["timestamp"] == timestamp].copy()

    def alerts(self) -> pd.DataFrame:
        """Return the full unusual-activity feed."""
        return self._alerts().copy()

    def violations_at(self, timestamp: int) -> pd.DataFrame:
        """Return no-arbitrage violation rows for one timestamp."""
        violations = self.violations()
        if violations.empty or "timestamp" not in violations.columns:
            return violations.copy()
        return violations[violations["timestamp"] == timestamp].copy()

    def violations(self) -> pd.DataFrame:
        """Return all no-arbitrage violation rows."""
        return self._violations().copy()

    def regime_at(self, timestamp: int) -> dict | None:
        """Return regime-state row as a dict, if available."""
        if self.regime_df is None or self.regime_df.empty:
            return None
        rows = self.regime_df[self.regime_df["timestamp"] == timestamp]
        if rows.empty:
            return None
        return rows.iloc[0].to_dict()

    def pnl_attribution(self) -> pd.DataFrame:
        """Return P&L attribution, computing it when enough inputs exist."""
        if self.pnl_attribution_df is not None:
            return self.pnl_attribution_df.copy()
        if self._computed_pnl is None:
            self._computed_pnl = self._compute_pnl_attribution()
        return self._computed_pnl.copy()

    def underlying_price_at(self, timestamp: int) -> float | None:
        """Return the underlying price for *timestamp* if available."""
        snap = self.snapshot_at(timestamp)
        if snap.empty or "underlying_mid" not in snap.columns:
            return None
        return float(snap["underlying_mid"].iloc[0])

    def fit_quality_at(self, timestamp: int) -> dict | None:
        """Return smile-fit quality for one timestamp, if the artifact exists."""
        if self.fit_quality_df is None or self.fit_quality_df.empty:
            return None
        if "timestamp" not in self.fit_quality_df.columns:
            return None
        rows = self.fit_quality_df[self.fit_quality_df["timestamp"] == timestamp]
        if rows.empty:
            return None
        return rows.iloc[0].to_dict()

    def fills_at(self, timestamp: int) -> pd.DataFrame:
        """Return option fills for one timestamp."""
        if self.option_fills_df is None or self.option_fills_df.empty:
            return pd.DataFrame()
        if "timestamp" not in self.option_fills_df.columns:
            return pd.DataFrame()
        return self.option_fills_df[
            self.option_fills_df["timestamp"] == timestamp
        ].copy()

    def snapshot_summary(self, timestamp: int) -> dict[str, object]:
        """Return a compact market/risk summary for the selected timestamp."""
        snap = self.snapshot_at(timestamp)
        greeks = self.greeks_at(timestamp)
        fills = self.fills_at(timestamp)
        fit = self.fit_quality_at(timestamp) or {}
        underlying = self.underlying_price_at(timestamp)

        summary: dict[str, object] = {
            "timestamp": int(timestamp),
            "rows": int(len(snap)),
            "underlying": underlying,
            "regime": self.regime_at(timestamp) or {},
            "alert_count": int(len(self.alerts_at(timestamp))),
            "arb_count": int(len(self.violations_at(timestamp))),
            "fill_count": int(len(fills)),
            "fill_qty": _numeric_sum(fills, "size"),
        }

        if not snap.empty:
            if "strike" in snap.columns:
                summary["strike_count"] = int(snap["strike"].nunique())
            if "iv" in snap.columns:
                finite_iv = snap["iv"].dropna()
                summary["iv_points"] = int(finite_iv.size)
                summary["median_iv"] = _numeric_median(finite_iv)
            if "spread" in snap.columns:
                summary["avg_spread"] = _numeric_mean(snap["spread"])
                summary["max_spread"] = _numeric_max(snap["spread"])
                if underlying not in (None, 0):
                    summary["avg_spread_bps"] = (
                        float(summary["avg_spread"]) / float(underlying) * 10_000.0
                    )
            if {"depth_bid", "depth_ask"} <= set(snap.columns):
                depth = snap["depth_bid"].fillna(0) + snap["depth_ask"].fillna(0)
                summary["total_depth"] = float(depth.sum())
                summary["median_depth"] = _numeric_median(depth)
                if len(depth) > 0 and "strike" in snap.columns:
                    min_idx = depth.idxmin()
                    summary["thin_strike"] = int(snap.loc[min_idx, "strike"])

            atm_row = _nearest_row_with_value(snap, underlying, "iv")
            if atm_row is not None:
                summary["atm_strike"] = int(atm_row.get("strike"))
                summary["atm_iv"] = _safe_float(atm_row.get("iv"))
                summary["atm_mid"] = _safe_float(atm_row.get("mid"))
                summary["atm_spread"] = _safe_float(atm_row.get("spread"))

            if "smile_residual" in snap.columns:
                residual = snap["smile_residual"].dropna()
                summary["max_abs_residual"] = _numeric_abs_max(residual)

        for key in ("r2", "rmse", "max_residual", "n_points"):
            if key in fit:
                summary[f"fit_{key}"] = _safe_float(fit[key])

        if greeks is not None and not greeks.empty:
            for greek in ("delta", "gamma", "theta", "vega"):
                summary[f"net_{greek}"] = _numeric_sum(greeks, greek)
            if "position" in greeks.columns:
                summary["gross_position"] = float(greeks["position"].abs().sum())
                summary["net_position"] = _numeric_sum(greeks, "position")

        return summary

    def session_summary(self) -> dict[str, object]:
        """Return run-level options diagnostics for overview panels."""
        chain = self.chain_df
        summary: dict[str, object] = {
            "ticks": int(len(self.timestamps)),
            "chain_rows": int(len(chain)),
            "opportunities": int(len(self.opportunities())),
            "alerts": int(len(self.alerts())),
            "arb_violations": int(len(self.violations())),
        }
        if "strike" in chain.columns:
            summary["strikes"] = int(chain["strike"].nunique())
        if "underlying_mid" in chain.columns:
            summary["underlying_min"] = _numeric_min(chain["underlying_mid"])
            summary["underlying_max"] = _numeric_max(chain["underlying_mid"])
            summary["underlying_last"] = _safe_float(chain["underlying_mid"].iloc[-1])
        if "spread" in chain.columns:
            summary["median_spread"] = _numeric_median(chain["spread"])
            summary["max_spread"] = _numeric_max(chain["spread"])
        if {"depth_bid", "depth_ask"} <= set(chain.columns):
            depth = chain["depth_bid"].fillna(0) + chain["depth_ask"].fillna(0)
            summary["median_depth"] = _numeric_median(depth)
            summary["total_displayed_depth"] = float(depth.sum())
        if "iv" in chain.columns:
            summary["iv_coverage"] = float(chain["iv"].notna().mean())
            summary["median_iv"] = _numeric_median(chain["iv"].dropna())
        if self.fit_quality_df is not None and not self.fit_quality_df.empty:
            fit = self.fit_quality_df
            summary["median_fit_r2"] = _numeric_median(fit["r2"]) if "r2" in fit else None
            summary["median_fit_rmse"] = (
                _numeric_median(fit["rmse"]) if "rmse" in fit else None
            )
            summary["worst_fit_r2"] = _numeric_min(fit["r2"]) if "r2" in fit else None
        if self.option_fills_df is not None and not self.option_fills_df.empty:
            summary["option_fills"] = int(len(self.option_fills_df))
            summary["filled_qty"] = _numeric_sum(self.option_fills_df, "size")
        else:
            summary["option_fills"] = 0
            summary["filled_qty"] = 0.0
        return summary

    def _opportunities(self) -> pd.DataFrame:
        if self.opportunities_df is not None:
            return self.opportunities_df
        if self._computed_opportunities is None:
            from src.options.opportunities import rank_opportunities

            self._computed_opportunities = rank_opportunities(
                self.chain_df,
                self.positions_df,
            )
        return self._computed_opportunities

    def _alerts(self) -> pd.DataFrame:
        if self.alerts_df is not None:
            return self.alerts_df
        if self._computed_alerts is None:
            from src.options.detectors import detect_all

            alerts = detect_all(self.chain_df)
            self._computed_alerts = pd.DataFrame(
                [asdict(alert) for alert in alerts],
                columns=[
                    "timestamp",
                    "alert_type",
                    "severity",
                    "strikes",
                    "sides",
                    "description",
                    "metrics",
                    "related_opportunities",
                ],
            )
        return self._computed_alerts

    def _violations(self) -> pd.DataFrame:
        if self.arb_violations_df is not None:
            return self.arb_violations_df
        if self._computed_violations is None:
            required = {"timestamp", "underlying_mid", "strike", "side", "mid"}
            if required <= set(self.chain_df.columns):
                from src.options.arb_scanner import scan_arbitrage

                violations = scan_arbitrage(self.chain_df)
                self._computed_violations = pd.DataFrame(
                    [asdict(violation) for violation in violations],
                    columns=[
                        "timestamp",
                        "violation_type",
                        "strikes",
                        "sides",
                        "description",
                        "metrics",
                    ],
                )
            else:
                self._computed_violations = pd.DataFrame(
                    columns=[
                        "timestamp",
                        "violation_type",
                        "strikes",
                        "sides",
                        "description",
                        "metrics",
                    ]
                )
        return self._computed_violations

    def _compute_pnl_attribution(self) -> pd.DataFrame:
        if self.positions_df is None or self.greeks_df is None:
            return pd.DataFrame()
        required_chain = {"timestamp", "strike", "side", "underlying_mid", "mid", "iv"}
        required_pos = {"timestamp", "strike", "side", "position"}
        required_greeks = {"timestamp", "strike", "side", "delta", "gamma", "theta", "vega"}
        if not required_chain <= set(self.chain_df.columns):
            return pd.DataFrame()
        if not required_pos <= set(self.positions_df.columns):
            return pd.DataFrame()
        if not required_greeks <= set(self.greeks_df.columns):
            return pd.DataFrame()

        from src.options.pnl_attribution import attribute_pnl

        return attribute_pnl(self.chain_df, self.positions_df, self.greeks_df)


def _read_required(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"required options artifact missing: {path}")
    return pd.read_parquet(path)


def _read_optional(path: Path) -> pd.DataFrame | None:
    return pd.read_parquet(path) if path.exists() else None


def _with_common_aliases(df: pd.DataFrame) -> pd.DataFrame:
    if "spread" not in df.columns and {"bid", "ask"} <= set(df.columns):
        df["spread"] = df["ask"] - df["bid"]
    if "depth_bid" not in df.columns and "bid_size" in df.columns:
        df["depth_bid"] = df["bid_size"]
    if "depth_ask" not in df.columns and "ask_size" in df.columns:
        df["depth_ask"] = df["ask_size"]
    return df


def _safe_float(value) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def _numeric_sum(df: pd.DataFrame, column: str) -> float:
    if df.empty or column not in df.columns:
        return 0.0
    return float(pd.to_numeric(df[column], errors="coerce").fillna(0).sum())


def _numeric_mean(series: pd.Series) -> float | None:
    values = pd.to_numeric(series, errors="coerce").dropna()
    return None if values.empty else float(values.mean())


def _numeric_median(series: pd.Series) -> float | None:
    values = pd.to_numeric(series, errors="coerce").dropna()
    return None if values.empty else float(values.median())


def _numeric_min(series: pd.Series) -> float | None:
    values = pd.to_numeric(series, errors="coerce").dropna()
    return None if values.empty else float(values.min())


def _numeric_max(series: pd.Series) -> float | None:
    values = pd.to_numeric(series, errors="coerce").dropna()
    return None if values.empty else float(values.max())


def _numeric_abs_max(series: pd.Series) -> float | None:
    values = pd.to_numeric(series, errors="coerce").dropna()
    return None if values.empty else float(values.abs().max())


def _nearest_row_with_value(
    snap: pd.DataFrame,
    underlying: float | None,
    value_column: str,
) -> pd.Series | None:
    if underlying is None or snap.empty or "strike" not in snap.columns:
        return None
    candidates = snap.copy()
    if value_column in candidates.columns:
        candidates = candidates[candidates[value_column].notna()]
    if candidates.empty:
        return None
    nearest_idx = (candidates["strike"].astype(float) - float(underlying)).abs().idxmin()
    return candidates.loc[nearest_idx]


def _positions_from_greeks(greeks_df: pd.DataFrame | None) -> pd.DataFrame | None:
    if greeks_df is None or "position" not in greeks_df.columns:
        return None
    cols = ["timestamp", "strike", "side", "position"]
    if not set(cols) <= set(greeks_df.columns):
        return None
    return greeks_df[cols].copy()
