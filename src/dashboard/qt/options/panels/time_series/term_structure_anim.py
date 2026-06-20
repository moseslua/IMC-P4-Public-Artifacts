"""Term structure animation panel — IV vs TTE for current timestamp."""

from __future__ import annotations

import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QVBoxLayout, QWidget

from src.dashboard.qt.options.data_loader import OptionsDataLoader
from src.dashboard.qt.options.shared.theme import apply_white_theme
from src.dashboard.qt.options.snap_controller import SnapController
from src.options.term_structure import analyze_term_structure


class TermStructureAnimPanel(QWidget):
    """IV vs TTE line plot with vertical markers for current tenors."""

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
        apply_white_theme(self.plot, title="Term Structure", left_label="IV")
        self.plot.setDownsampling(auto=True, mode="peak")
        self.plot.setClipToView(True)
        layout.addWidget(self.plot)

        chain = loader.chain_df
        if "iv" not in chain.columns or "tte" not in chain.columns:
            self._term_df: pd.DataFrame = pd.DataFrame(
                {
                    "timestamp": pd.Series(dtype="int64"),
                    "tte": pd.Series(dtype="float64"),
                    "atm_iv": pd.Series(dtype="float64"),
                    "fitted_iv": pd.Series(dtype="float64"),
                    "residual": pd.Series(dtype="float64"),
                    "slope": pd.Series(dtype="float64"),
                    "curvature": pd.Series(dtype="float64"),
                }
            )
        else:
            self._term_df: pd.DataFrame = analyze_term_structure(chain)

        self._curve: pg.PlotDataItem | None = None
        self._markers: list[pg.InfiniteLine] = []

        self._controller.timestamp_changed.connect(self._on_timestamp_changed)
        self._refresh()

    def _on_timestamp_changed(self, timestamp: int) -> None:
        self._refresh(timestamp)

    def _refresh(self, timestamp: int | None = None) -> None:
        self.plot.clear()
        self._markers = []

        ts = timestamp if timestamp is not None else self._controller.current_timestamp

        if self._term_df.empty:
            # Single expiry or missing data — nothing to draw
            return

        snap_ts = self._term_df[self._term_df["timestamp"] == ts]
        if snap_ts.empty:
            return

        ttes = snap_ts["tte"].to_numpy(dtype=float)
        ivs = snap_ts["atm_iv"].to_numpy(dtype=float)

        if len(ttes) < 2:
            return

        self._curve = pg.PlotDataItem(
            x=ttes,
            y=ivs,
            pen=pg.mkPen("#1e88e5", width=2),
            symbol="o",
            symbolBrush=pg.mkBrush("#1e88e5"),
            symbolSize=6,
        )
        self.plot.addItem(self._curve)

        # Vertical line markers for each tenor at this timestamp
        for tte in ttes:
            line = pg.InfiniteLine(
                pos=float(tte),
                angle=90,
                pen=pg.mkPen("#e53935", width=1, style=Qt.PenStyle.DashLine),
            )
            self.plot.addItem(line)
            self._markers.append(line)
