"""Portfolio greeks path panel — delta, gamma, theta, vega over time."""

from __future__ import annotations

import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QVBoxLayout, QWidget

from src.dashboard.qt.options.data_loader import OptionsDataLoader
from src.dashboard.qt.options.shared.theme import apply_white_theme
from src.dashboard.qt.options.snap_controller import SnapController


class GreeksPathPanel(QWidget):
    """Plot portfolio-level delta, gamma, theta, vega over time."""

    _GREEKS = ["delta", "gamma", "theta", "vega"]
    _COLORS = {
        "delta": "#1e88e5",
        "gamma": "#43a047",
        "theta": "#e53935",
        "vega": "#fdd835",
    }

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
        apply_white_theme(self.plot, title="Greeks Path", left_label="Greek")
        self.plot.setDownsampling(auto=True, mode="peak")
        self.plot.setClipToView(True)
        self.plot.addLegend()
        layout.addWidget(self.plot)

        self._series: pd.DataFrame = self._compute_portfolio_greeks()
        self._curves: dict[str, pg.PlotDataItem] = {}
        self._vline: pg.InfiniteLine | None = None

        self._controller.timestamp_changed.connect(self._on_timestamp_changed)
        self._refresh()

    # -- slots ------------------------------------------------------------

    def _on_timestamp_changed(self, timestamp: int) -> None:
        self._refresh(timestamp)

    # -- internals --------------------------------------------------------

    def _compute_portfolio_greeks(self) -> pd.DataFrame:
        gdf = self._loader.greeks_df
        if gdf is None or gdf.empty:
            return pd.DataFrame({"timestamp": pd.Series(dtype="int64")})

        greek_cols = [greek for greek in self._GREEKS if greek in gdf.columns]
        agg = gdf.groupby("timestamp")[greek_cols].sum().reset_index()
        return agg.sort_values("timestamp").reset_index(drop=True)

    def _refresh(self, timestamp: int | None = None) -> None:
        ts = timestamp if timestamp is not None else self._controller.current_timestamp
        self.plot.clear()
        self.plot.addLegend()
        self._curves = {}

        if self._series.empty or len(self._series.columns) <= 1:
            return

        x = self._series["timestamp"].to_numpy(dtype=float)

        for greek in self._GREEKS:
            if greek not in self._series.columns:
                continue
            y = self._series[greek].to_numpy(dtype=float)
            color = self._COLORS.get(greek, "#111111")
            curve = pg.PlotDataItem(
                x=x, y=y, pen=pg.mkPen(color, width=2), name=greek,
            )
            self.plot.addItem(curve)
            self._curves[greek] = curve

        self._vline = pg.InfiniteLine(
            pos=float(ts), angle=90, pen=pg.mkPen("#111111", width=1, style=Qt.PenStyle.DashLine),
        )
        self.plot.addItem(self._vline)
