"""Rolling smile fit-quality panel — R² and RMSE over time."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QVBoxLayout, QWidget

from src.dashboard.qt.options.data_loader import OptionsDataLoader
from src.dashboard.qt.options.shared.theme import apply_white_theme
from src.dashboard.qt.options.snap_controller import SnapController


class FitQualitySeriesPanel(QWidget):
    """Plot rolling R² and RMSE of smile fit over time."""

    def __init__(
        self,
        loader: OptionsDataLoader,
        controller: SnapController,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._loader = loader
        self._controller = controller

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.plot = pg.PlotWidget()
        apply_white_theme(self.plot, title="Fit Quality", left_label="R² / RMSE")
        self.plot.setDownsampling(auto=True, mode="peak")
        self.plot.setClipToView(True)
        self.plot.addLegend()
        layout.addWidget(self.plot)

        self._series: pd.DataFrame = self._compute_fit_quality()
        self._r2_curve: pg.PlotDataItem | None = None
        self._rmse_curve: pg.PlotDataItem | None = None
        self._threshold_line: pg.InfiniteLine | None = None
        self._vline: pg.InfiniteLine | None = None

        self._controller.timestamp_changed.connect(self._on_timestamp_changed)
        self._refresh()

    # -- slots ------------------------------------------------------------

    def _on_timestamp_changed(self, timestamp: int) -> None:
        self._refresh(timestamp)

    # -- internals --------------------------------------------------------

    def _compute_fit_quality(self) -> pd.DataFrame:
        if self._loader.fit_quality_df is not None and not self._loader.fit_quality_df.empty:
            required = {"timestamp", "r2", "rmse"}
            if required <= set(self._loader.fit_quality_df.columns):
                return (
                    self._loader.fit_quality_df[["timestamp", "r2", "rmse"]]
                    .copy()
                    .sort_values("timestamp")
                    .reset_index(drop=True)
                )

        df = self._loader.chain_df
        if df.empty or "iv" not in df.columns or "strike" not in df.columns:
            return pd.DataFrame(
                {
                    "timestamp": pd.Series(dtype="int64"),
                    "r2": pd.Series(dtype="float64"),
                    "rmse": pd.Series(dtype="float64"),
                }
            )

        rows: list[dict] = []
        for ts, grp in df.groupby("timestamp"):
            grp = grp[grp["iv"].notna()]
            strikes = grp["strike"].to_numpy(dtype=float)
            ivs = grp["iv"].to_numpy(dtype=float)
            if len(strikes) < 3 or np.std(ivs) == 0:
                continue

            underlying = grp["underlying_mid"].iloc[0] if "underlying_mid" in grp.columns else None
            if underlying is not None and underlying > 0:
                x = strikes / underlying  # moneyness
            else:
                x = strikes

            degree = min(2, len(strikes) - 1)
            coeffs = np.polyfit(x, ivs, degree)
            y_pred = np.polyval(coeffs, x)

            ss_res = np.sum((ivs - y_pred) ** 2)
            ss_tot = np.sum((ivs - np.mean(ivs)) ** 2)
            r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
            rmse = float(np.sqrt(ss_res / len(ivs)))

            rows.append({"timestamp": int(ts), "r2": float(r2), "rmse": float(rmse)})

        return pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)

    def _refresh(self, timestamp: int | None = None) -> None:
        ts = timestamp if timestamp is not None else self._controller.current_timestamp
        self.plot.clear()
        self.plot.addLegend()

        if self._series.empty:
            return

        x = self._series["timestamp"].to_numpy(dtype=float)

        if "r2" in self._series.columns:
            y_r2 = self._series["r2"].to_numpy(dtype=float)
            self._r2_curve = pg.PlotDataItem(
                x=x, y=y_r2, pen=pg.mkPen("#1e88e5", width=2), name="R²",
            )
            self.plot.addItem(self._r2_curve)

        if "rmse" in self._series.columns:
            y_rmse = self._series["rmse"].to_numpy(dtype=float)
            self._rmse_curve = pg.PlotDataItem(
                x=x, y=y_rmse, pen=pg.mkPen("#e53935", width=2), name="RMSE",
            )
            self.plot.addItem(self._rmse_curve)

        self._threshold_line = pg.InfiniteLine(
            pos=0.85, angle=0, pen=pg.mkPen("#9e9e9e", width=1, style=Qt.PenStyle.DashLine),
        )
        self.plot.addItem(self._threshold_line)

        self._vline = pg.InfiniteLine(
            pos=float(ts), angle=90, pen=pg.mkPen("#111111", width=1, style=Qt.PenStyle.DashLine),
        )
        self.plot.addItem(self._vline)
