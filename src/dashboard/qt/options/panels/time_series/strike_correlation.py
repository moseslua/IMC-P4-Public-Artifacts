"""Strike correlation panel — cross-strike IV correlation matrix."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6.QtWidgets import QVBoxLayout, QWidget

from src.dashboard.qt.options.data_loader import OptionsDataLoader
from src.dashboard.qt.options.shared.theme import apply_white_theme
from src.dashboard.qt.options.snap_controller import SnapController


class StrikeCorrelationPanel(QWidget):
    """Cross-strike IV correlation matrix displayed as a heatmap image."""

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
        apply_white_theme(self.plot, title="Strike Correlation", left_label="Strike")
        self.plot.setDownsampling(auto=True, mode="peak")
        self.plot.setClipToView(True)
        layout.addWidget(self.plot)

        self._corr_matrix: np.ndarray | None = None
        self._strikes: list[float] = []
        self._image: pg.ImageItem | None = None

        self._precompute_correlation()

        self._controller.timestamp_changed.connect(self._on_timestamp_changed)
        self._refresh()

    def _precompute_correlation(self) -> None:
        df = self._loader.chain_df
        if df.empty or "iv" not in df.columns or "strike" not in df.columns:
            self._corr_matrix = None
            self._strikes = []
            return

        # Pivot: timestamps x strikes, take mean if duplicates
        pivot = df.pivot_table(index="timestamp", columns="strike", values="iv", aggfunc="mean")
        if pivot.empty or len(pivot.columns) < 2:
            self._corr_matrix = None
            self._strikes = []
            return

        corr = pivot.corr().to_numpy(dtype=float)
        self._corr_matrix = corr
        self._strikes = [float(c) for c in pivot.columns]

    def _on_timestamp_changed(self, timestamp: int) -> None:
        self._refresh(timestamp)

    def _refresh(self, timestamp: int | None = None) -> None:
        self.plot.clear()
        self._image = None

        if self._corr_matrix is None or len(self._strikes) < 2:
            return

        n = len(self._strikes)
        corr = self._corr_matrix

        # Normalize [-1, 1] -> [0, 1], replacing NaN with 0.5 (neutral grey)
        norm = (corr + 1.0) / 2.0
        norm = np.clip(norm, 0.0, 1.0)
        norm = np.nan_to_num(norm, nan=0.5)


        # Build RGBA: blue (-1) -> white (0) -> red (1)
        rgba = np.zeros((n, n, 4), dtype=np.uint8)
        for i in range(n):
            for j in range(n):
                v = norm[i, j]
                if v < 0.5:
                    t = v * 2.0
                    rgba[i, j] = [int(255 * t), int(255 * t), 255, 255]
                else:
                    t = (v - 0.5) * 2.0
                    rgba[i, j] = [255, int(255 * (1.0 - t)), int(255 * (1.0 - t)), 255]

        # pyqtgraph ImageItem origin is bottom-left by default; flip vertically
        self._image = pg.ImageItem(image=np.flipud(rgba))
        self.plot.addItem(self._image)

        self.plot.setAspectLocked(True)
        self.plot.setXRange(-0.5, n - 0.5)
        self.plot.setYRange(-0.5, n - 0.5)

        # Tick labels
        ticks = [(i, f"{self._strikes[i]:.1f}") for i in range(n)]
        self.plot.getAxis("bottom").setTicks([ticks])
        self.plot.getAxis("left").setTicks([ticks])
