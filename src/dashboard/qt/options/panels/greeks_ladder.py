"""Greeks ladder panel."""

from __future__ import annotations

import pyqtgraph as pg
from PySide6.QtWidgets import QVBoxLayout, QWidget

from src.dashboard.qt.options.data_loader import OptionsDataLoader
from src.dashboard.qt.options.shared.theme import apply_white_theme
from src.dashboard.qt.options.snap_controller import SnapController


class GreeksLadderPanel(QWidget):
    """Bar chart of aggregate delta by strike."""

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
        apply_white_theme(self.plot, title="Greeks Ladder", left_label="delta")
        self.plot.setDownsampling(auto=True, mode="peak")
        self.plot.setClipToView(True)
        layout.addWidget(self.plot)

        self._bar_item: pg.BarGraphItem | None = None

        self._controller.timestamp_changed.connect(self._on_timestamp_changed)
        self._refresh()

    # -- slots ------------------------------------------------------------

    def _on_timestamp_changed(self, timestamp: int) -> None:
        self._refresh(timestamp)

    # -- internals --------------------------------------------------------

    def _refresh(self, timestamp: int | None = None) -> None:
        ts = timestamp if timestamp is not None else self._controller.current_timestamp
        greeks = self._loader.greeks_at(ts)
        self.plot.clear()
        if greeks is None or greeks.empty or "delta" not in greeks.columns:
            return
        strikes = greeks["strike"].to_numpy(dtype=float)
        deltas = greeks["delta"].to_numpy(dtype=float)
        widths = (strikes[1] - strikes[0]) * 0.8 if len(strikes) > 1 else 1.0
        self._bar_item = pg.BarGraphItem(
            x=strikes, height=deltas, width=widths,
            brush=pg.mkBrush("#1e88e5"), pen=pg.mkPen("#0d47a1", width=0.5),
        )
        self.plot.addItem(self._bar_item)
