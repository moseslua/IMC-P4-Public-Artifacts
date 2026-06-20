"""IV rank and percentile series panel."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QVBoxLayout, QWidget

from src.dashboard.qt.options.data_loader import OptionsDataLoader
from src.dashboard.qt.options.shared.theme import apply_white_theme
from src.dashboard.qt.options.snap_controller import SnapController
from src.options.vol_cone import compute_vol_cone


class IvRankSeriesPanel(QWidget):
    """IV rank (0–100) and IV percentile over time."""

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
        apply_white_theme(self.plot, title="IV Rank & Percentile", left_label="Rank / Percentile")
        self.plot.setDownsampling(auto=True, mode="peak")
        self.plot.setClipToView(True)
        self.plot.addLegend()
        layout.addWidget(self.plot)

        # compute_vol_cone requires moneyness and iv
        chain = loader.chain_df.copy()
        if chain.empty or "iv" not in chain.columns:
            self._series: pd.DataFrame = pd.DataFrame(
                {
                    "timestamp": pd.Series(dtype="float64"),
                    "iv_rank": pd.Series(dtype="float64"),
                    "iv_percentile": pd.Series(dtype="float64"),
                    "rv_20d": pd.Series(dtype="float64"),
                    "rv_60d": pd.Series(dtype="float64"),
                    "atm_iv": pd.Series(dtype="float64"),
                }
            )
        else:
            if "moneyness" not in chain.columns and "underlying_mid" in chain.columns:
                chain["moneyness"] = chain["strike"] / chain["underlying_mid"] - 1.0
            self._series: pd.DataFrame = compute_vol_cone(chain)
        self._rank_curve: pg.PlotDataItem | None = None
        self._pct_curve: pg.PlotDataItem | None = None
        self._ref_lines: list[pg.InfiniteLine] = []
        self._vline: pg.InfiniteLine | None = None

        self._controller.timestamp_changed.connect(self._on_timestamp_changed)
        self._refresh()

    def _on_timestamp_changed(self, timestamp: int) -> None:
        self._refresh(timestamp)

    def _refresh(self, timestamp: int | None = None) -> None:
        self.plot.clear()
        self.plot.addLegend()
        self._ref_lines = []

        ts = timestamp if timestamp is not None else self._controller.current_timestamp

        if self._series.empty:
            return

        x = self._series["timestamp"].to_numpy(dtype=float)

        if "iv_rank" in self._series.columns:
            y_rank = self._series["iv_rank"].to_numpy(dtype=float) * 100.0
            valid = ~np.isnan(y_rank)
            if valid.any():
                self._rank_curve = pg.PlotDataItem(
                    x=x[valid],
                    y=y_rank[valid],
                    pen=pg.mkPen("#1e88e5", width=2),
                    name="IV Rank",
                )
                self.plot.addItem(self._rank_curve)

        if "iv_percentile" in self._series.columns:
            y_pct = self._series["iv_percentile"].to_numpy(dtype=float) * 100.0
            valid = ~np.isnan(y_pct)
            if valid.any():
                self._pct_curve = pg.PlotDataItem(
                    x=x[valid],
                    y=y_pct[valid],
                    pen=pg.mkPen("#e53935", width=2),
                    name="IV Percentile",
                )
                self.plot.addItem(self._pct_curve)

        # Reference lines at 25, 50, 75
        for val, color in [(25.0, "#9e9e9e"), (50.0, "#111111"), (75.0, "#9e9e9e")]:
            line = pg.InfiniteLine(
                pos=val,
                angle=0,
                pen=pg.mkPen(color, width=1, style=Qt.PenStyle.DashLine),
            )
            self.plot.addItem(line)
            self._ref_lines.append(line)

        self._vline = pg.InfiniteLine(
            pos=float(ts),
            angle=90,
            pen=pg.mkPen("#e53935", width=1, style=Qt.PenStyle.DashLine),
        )
        self.plot.addItem(self._vline)
