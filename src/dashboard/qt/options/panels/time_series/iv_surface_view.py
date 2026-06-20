"""IV surface view panel — static multi-curve smile comparison."""

from __future__ import annotations

import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QVBoxLayout, QWidget

from src.dashboard.qt.options.data_loader import OptionsDataLoader
from src.dashboard.qt.options.shared.theme import apply_white_theme
from src.dashboard.qt.options.snap_controller import SnapController


class IvSurfaceViewPanel(QWidget):
    """Show three smile curves (first, middle, last) on the same plot."""

    _COLORS = ["#1e88e5", "#43a047", "#e53935"]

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
        apply_white_theme(self.plot, title="IV Surface (Static)", left_label="IV")
        self.plot.setDownsampling(auto=True, mode="peak")
        self.plot.setClipToView(True)
        self.plot.addLegend()
        layout.addWidget(self.plot)

        self._curves: list[pg.PlotDataItem] = []
        self._selected_vline: pg.InfiniteLine | None = None

        # Pick first, middle, last timestamps
        ts = loader.timestamps
        if len(ts) >= 3:
            self._sample_ts = [ts[0], ts[len(ts) // 2], ts[-1]]
        elif len(ts) >= 1:
            self._sample_ts = [ts[0]]
        else:
            self._sample_ts = []

        self._controller.timestamp_changed.connect(self._on_timestamp_changed)
        self._refresh()

    # -- slots ------------------------------------------------------------

    def _on_timestamp_changed(self, timestamp: int) -> None:
        self._refresh(timestamp)

    # -- internals --------------------------------------------------------

    def _refresh(self, timestamp: int | None = None) -> None:
        ts = timestamp if timestamp is not None else self._controller.current_timestamp
        self.plot.clear()
        self.plot.addLegend()
        self._curves = []

        for idx, sample_ts in enumerate(self._sample_ts):
            snap = self._loader.snapshot_at(sample_ts)
            if snap.empty or "iv" not in snap.columns or "strike" not in snap.columns:
                continue
            strikes = snap["strike"].to_numpy(dtype=float)
            ivs = snap["iv"].to_numpy(dtype=float)
            if len(strikes) < 2:
                continue

            color = self._COLORS[idx % len(self._COLORS)]
            curve = pg.PlotDataItem(
                x=strikes, y=ivs,
                pen=pg.mkPen(color, width=2),
                name=f"t={sample_ts}",
            )
            self.plot.addItem(curve)
            self._curves.append(curve)

        # Highlight current timestamp with a faint vertical line if it matches a sample
        if self._sample_ts:
            closest = min(self._sample_ts, key=lambda t: abs(t - ts))
            if abs(closest - ts) < 1:
                self._selected_vline = pg.InfiniteLine(
                    pos=float(closest), angle=90,
                    pen=pg.mkPen("#111111", width=1, style=Qt.PenStyle.DashLine),
                )
                self.plot.addItem(self._selected_vline)
