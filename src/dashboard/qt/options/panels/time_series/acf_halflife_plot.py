"""ACF + half-life panel for the selected strike's residual series."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from src.dashboard.qt.options.data_loader import OptionsDataLoader
from src.dashboard.qt.options.shared.theme import apply_white_theme
from src.dashboard.qt.options.snap_controller import SnapController


class AcfHalflifePanel(QWidget):
    """Left: ACF bar chart (lags 1-10). Right: half-life text."""

    def __init__(
        self,
        loader: OptionsDataLoader,
        controller: SnapController,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._loader = loader
        self._controller = controller

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.plot = pg.PlotWidget()
        apply_white_theme(self.plot, title="ACF (Lags 1-10)", left_label="ACF")
        self.plot.setDownsampling(auto=True, mode="peak")
        self.plot.setClipToView(True)
        layout.addWidget(self.plot, stretch=3)

        text_layout = QVBoxLayout()
        text_layout.setContentsMargins(8, 8, 8, 8)
        self._hl_label = QLabel("Half-life: —", self)
        self._hl_label.setStyleSheet("font-size: 12px; color: #111;")
        text_layout.addWidget(self._hl_label)
        text_layout.addStretch()
        layout.addLayout(text_layout, stretch=1)

        self._bars: pg.BarGraphItem | None = None

        self._controller.timestamp_changed.connect(self._on_timestamp_changed)
        self._controller.strike_changed.connect(self._on_strike_changed)
        self._refresh()

    # -- slots ------------------------------------------------------------

    def _on_timestamp_changed(self, timestamp: int) -> None:
        self._refresh(timestamp)

    def _on_strike_changed(self, strike: int) -> None:
        self._refresh()

    # -- internals --------------------------------------------------------

    @staticmethod
    def _compute_acf(series: np.ndarray, max_lag: int = 10) -> np.ndarray:
        n = len(series)
        if n < 2:
            return np.full(max_lag, np.nan)
        series = series - np.mean(series)
        c0 = np.dot(series, series) / n
        if c0 == 0:
            return np.full(max_lag, np.nan)
        acf = np.empty(max_lag)
        for lag in range(1, max_lag + 1):
            if lag >= n:
                acf[lag - 1] = np.nan
                continue
            c_lag = np.dot(series[:-lag], series[lag:]) / n
            acf[lag - 1] = c_lag / c0
        return acf

    @staticmethod
    def _compute_halflife(series: np.ndarray) -> float:
        n = len(series)
        if n < 2:
            return np.inf
        x = np.asarray(series, dtype=float)
        dx = x[1:] - x[:-1]
        x_lag = x[:-1]
        if len(dx) >= 2 and np.var(x_lag) > 0:
            beta = np.cov(dx, x_lag)[0, 1] / np.var(x_lag)
            theta = -beta
            if theta > 1e-12:
                return float(np.log(2) / theta)
        return np.inf

    def _residual_series_for_strike(self, strike: int) -> np.ndarray:
        df = self._loader.chain_df
        if df.empty or "smile_residual" not in df.columns:
            return np.array([])
        mask = df["strike"] == strike
        sub = df.loc[mask, ["timestamp", "smile_residual"]].copy()
        sub = sub.dropna(subset=["smile_residual"]).sort_values("timestamp")
        return sub["smile_residual"].to_numpy(dtype=float)

    def _refresh(self, timestamp: int | None = None) -> None:
        self.plot.clear()
        strike = self._controller.current_strike
        if strike is None:
            # Default to ATM strike at current timestamp
            ts = timestamp if timestamp is not None else self._controller.current_timestamp
            snap = self._loader.snapshot_at(ts)
            if not snap.empty and "underlying_mid" in snap.columns:
                underlying = snap["underlying_mid"].iloc[0]
                strike = int(snap.loc[(snap["strike"] - underlying).abs().idxmin(), "strike"])
            else:
                self._hl_label.setText("Half-life: —")
                return

        residuals = self._residual_series_for_strike(strike)
        if len(residuals) < 2:
            self._hl_label.setText("Half-life: —")
            return

        acf = self._compute_acf(residuals, max_lag=10)
        hl = self._compute_halflife(residuals)

        valid_mask = ~np.isnan(acf)
        x_vals = np.arange(1, 11)[valid_mask]
        y_vals = acf[valid_mask]

        if len(x_vals) > 0:
            width = 0.6
            self._bars = pg.BarGraphItem(
                x=x_vals, height=y_vals, width=width,
                brush=pg.mkBrush("#1e88e5"), pen=pg.mkPen("#0d47a1", width=0.5),
            )
            self.plot.addItem(self._bars)
            self.plot.setXRange(0, 11)

        if np.isfinite(hl):
            self._hl_label.setText(f"Half-life: {hl:.1f}")
        else:
            self._hl_label.setText("Half-life: ∞")
