"""Smile plot panel — IV vs moneyness scatter + fitted curve."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QVBoxLayout, QWidget

from src.dashboard.qt.options.data_loader import OptionsDataLoader
from src.dashboard.qt.options.shared.theme import apply_white_theme
from src.dashboard.qt.options.snap_controller import SnapController


class SmilePlotPanel(QWidget):
    """pyqtgraph PlotWidget showing IV vs moneyness scatter + fit curve."""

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
        apply_white_theme(self.plot, title="Smile Fit", left_label="IV")
        self.plot.setLabel("bottom", "strike / underlying", color="#111111")
        self.plot.setDownsampling(auto=True, mode="peak")
        self.plot.setClipToView(True)
        layout.addWidget(self.plot)

        self._scatter: pg.ScatterPlotItem | None = None
        self._fit_curve: pg.PlotDataItem | None = None
        self._atm_line: pg.InfiniteLine | None = None
        self._selected_line: pg.InfiniteLine | None = None

        self._controller.timestamp_changed.connect(self._on_timestamp_changed)
        self._controller.strike_changed.connect(self._on_strike_changed)
        self._refresh()

    # -- slots ------------------------------------------------------------

    def _on_timestamp_changed(self, timestamp: int) -> None:
        self._refresh(timestamp)

    def _on_strike_changed(self, strike: int) -> None:
        self._refresh()

    # -- internals --------------------------------------------------------

    def _refresh(self, timestamp: int | None = None) -> None:
        ts = timestamp if timestamp is not None else self._controller.current_timestamp
        snap = self._loader.snapshot_at(ts)
        self.plot.clear()
        if snap.empty or "iv" not in snap.columns or "mid" not in snap.columns:
            return

        underlying = self._loader.underlying_price_at(ts)
        if underlying is None or underlying <= 0:
            return
        snap = snap[snap["iv"].notna()].sort_values("strike")
        if snap.empty:
            return
        strikes = snap["strike"].to_numpy(dtype=float)
        ivs = snap["iv"].to_numpy(dtype=float)
        moneyness = strikes / underlying
        brush = [self._brush_for_residual(snap, i) for i in range(len(strikes))]

        self._scatter = pg.ScatterPlotItem(
            x=moneyness,
            y=ivs,
            size=9,
            brush=brush,
            pen=pg.mkPen("#111111", width=0.7),
        )
        self.plot.addItem(self._scatter)

        # Fit curve — simple quadratic through moneyness points
        if len(strikes) >= 3:
            coeffs = np.polyfit(moneyness, ivs, min(2, len(strikes) - 1))
            x_fit = np.linspace(moneyness.min(), moneyness.max(), 200)
            y_fit = np.polyval(coeffs, x_fit)
            self._fit_curve = pg.PlotDataItem(
                x=x_fit, y=y_fit, pen=pg.mkPen("#1565c0", width=2.5),
            )
            self.plot.addItem(self._fit_curve)

        self._atm_line = pg.InfiniteLine(
            pos=1.0,
            angle=90,
            pen=pg.mkPen("#333333", width=1, style=Qt.PenStyle.DashLine),
        )
        self.plot.addItem(self._atm_line)

        if self._controller.current_strike is not None:
            self._selected_line = pg.InfiniteLine(
                pos=float(self._controller.current_strike) / underlying,
                angle=90,
                pen=pg.mkPen("#f9a825", width=1.5),
            )
            self.plot.addItem(self._selected_line)

    @staticmethod
    def _brush_for_residual(snap, idx: int):
        if "smile_residual" not in snap.columns:
            return pg.mkBrush("#9e9e9e")
        r = float(snap["smile_residual"].iloc[idx])
        if r > 0.01:
            return pg.mkBrush("#e53935")
        if r < -0.01:
            return pg.mkBrush("#43a047")
        return pg.mkBrush("#9e9e9e")
