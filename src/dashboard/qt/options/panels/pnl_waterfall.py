"""P&L attribution waterfall panel."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from src.dashboard.qt.options.data_loader import OptionsDataLoader
from src.dashboard.qt.options.shared.theme import apply_white_theme
from src.dashboard.qt.options.snap_controller import SnapController


class PnlWaterfallPanel(QWidget):
    """Cumulative P&L attribution through the current timestamp."""

    _COMPONENTS = ["delta_pnl", "gamma_pnl", "theta_pnl", "vega_pnl", "residual_pnl"]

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
        layout.setSpacing(2)

        self._summary = QLabel(self)
        self._summary.setStyleSheet("background: #f5f5f5; color: #111; padding: 4px;")
        layout.addWidget(self._summary)

        self.plot = pg.PlotWidget()
        apply_white_theme(self.plot, title="P&L Attribution", left_label="P&L")
        self.plot.setLabel("bottom", "component", color="#111111")
        layout.addWidget(self.plot)

        self._bars: pg.BarGraphItem | None = None
        self._totals: dict[str, float] = {}

        self._controller.timestamp_changed.connect(self._on_timestamp_changed)
        self._refresh()

    def _on_timestamp_changed(self, timestamp: int) -> None:
        self._refresh(timestamp)

    def _refresh(self, timestamp: int | None = None) -> None:
        ts = timestamp if timestamp is not None else self._controller.current_timestamp
        self.plot.clear()
        self._bars = None
        pnl = self._loader.pnl_attribution()
        if pnl.empty or "timestamp" not in pnl.columns:
            self._summary.setText(f"t={ts} | no P&L attribution data")
            self._totals = {}
            return

        pnl = pnl[pnl["timestamp"] <= ts]
        if pnl.empty:
            self._summary.setText(f"t={ts} | waiting for first attribution transition")
            self._totals = {}
            return

        self._totals = {
            component: float(pnl[component].sum())
            for component in self._COMPONENTS
            if component in pnl.columns
        }
        if not self._totals:
            self._summary.setText(f"t={ts} | no attribution components")
            return

        names = list(self._totals.keys())
        values = np.array([self._totals[name] for name in names], dtype=float)
        colors = ["#43a047" if value >= 0.0 else "#e53935" for value in values]
        for idx, (value, color) in enumerate(zip(values, colors, strict=True)):
            bars = pg.BarGraphItem(
                x=np.array([float(idx)]),
                height=np.array([value]),
                width=0.72,
                brush=pg.mkBrush(color),
                pen=pg.mkPen(color, width=0.5),
            )
            self.plot.addItem(bars)
            self._bars = bars

        axis = self.plot.getAxis("bottom")
        axis.setTicks([[(float(i), name.replace("_pnl", "")) for i, name in enumerate(names)]])
        actual = float(pnl["actual_pnl"].sum()) if "actual_pnl" in pnl.columns else values.sum()
        model = float(pnl["model_pnl"].sum()) if "model_pnl" in pnl.columns else values.sum()
        self._summary.setText(f"t={ts} | actual {actual:.2f}  model {model:.2f}")
