"""ATM implied-volatility time-series panel."""

from __future__ import annotations

import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QVBoxLayout, QWidget

from src.dashboard.qt.options.data_loader import OptionsDataLoader
from src.dashboard.qt.options.shared.theme import apply_white_theme
from src.dashboard.qt.options.snap_controller import SnapController


class AtmIvSeriesPanel(QWidget):
    """Plot ATM IV (strike closest to underlying) over the full session."""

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
        apply_white_theme(self.plot, title="ATM IV Series", left_label="IV")
        self.plot.setDownsampling(auto=True, mode="peak")
        self.plot.setClipToView(True)
        layout.addWidget(self.plot)

        self._series: pd.DataFrame = self._compute_atm_iv_series()
        self._curve: pg.PlotDataItem | None = None
        self._vline: pg.InfiniteLine | None = None

        self._controller.timestamp_changed.connect(self._on_timestamp_changed)
        self._refresh()

    # -- slots ------------------------------------------------------------

    def _on_timestamp_changed(self, timestamp: int) -> None:
        self._refresh(timestamp)

    # -- internals --------------------------------------------------------

    def _compute_atm_iv_series(self) -> pd.DataFrame:
        df = self._loader.chain_df
        if df.empty or "iv" not in df.columns or "underlying_mid" not in df.columns:
            return pd.DataFrame(
                {
                    "timestamp": pd.Series(dtype="int64"),
                    "atm_iv": pd.Series(dtype="float64"),
                }
            )

        rows: list[dict] = []
        for ts, grp in df.groupby("timestamp"):
            underlying = grp["underlying_mid"].iloc[0]
            grp = grp.copy()
            grp["dist"] = (grp["strike"] - underlying).abs()
            atm_rows = grp.nsmallest(1, "dist")
            if "side" in atm_rows.columns:
                atm_iv = atm_rows["iv"].mean()
            else:
                atm_iv = float(atm_rows["iv"].iloc[0])
            rows.append({"timestamp": int(ts), "atm_iv": float(atm_iv)})

        return pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)

    def _refresh(self, timestamp: int | None = None) -> None:
        ts = timestamp if timestamp is not None else self._controller.current_timestamp
        self.plot.clear()

        if self._series.empty:
            return

        x = self._series["timestamp"].to_numpy(dtype=float)
        y = self._series["atm_iv"].to_numpy(dtype=float)

        self._curve = pg.PlotDataItem(
            x=x, y=y, pen=pg.mkPen("#1e88e5", width=2),
        )
        self.plot.addItem(self._curve)

        self._vline = pg.InfiniteLine(
            pos=float(ts), angle=90, pen=pg.mkPen("#e53935", width=1, style=Qt.PenStyle.DashLine),
        )
        self.plot.addItem(self._vline)
