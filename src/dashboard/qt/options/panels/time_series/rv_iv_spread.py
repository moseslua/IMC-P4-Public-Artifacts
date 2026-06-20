"""RV minus ATM-IV spread panel."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QVBoxLayout, QWidget

from src.dashboard.qt.options.data_loader import OptionsDataLoader
from src.dashboard.qt.options.shared.theme import apply_white_theme
from src.dashboard.qt.options.snap_controller import SnapController


class RvIvSpreadPanel(QWidget):
    """Realized vol (rolling 20-tick) minus ATM IV over time."""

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
        apply_white_theme(self.plot, title="RV – ATM IV Spread", left_label="RV – IV")
        self.plot.setDownsampling(auto=True, mode="peak")
        self.plot.setClipToView(True)
        layout.addWidget(self.plot)

        self._series: pd.DataFrame = self._compute_rv_iv_spread()
        self._curve: pg.PlotDataItem | None = None
        self._zero_line: pg.InfiniteLine | None = None
        self._vline: pg.InfiniteLine | None = None

        self._controller.timestamp_changed.connect(self._on_timestamp_changed)
        self._refresh()

    # -- slots ------------------------------------------------------------

    def _on_timestamp_changed(self, timestamp: int) -> None:
        self._refresh(timestamp)

    # -- internals --------------------------------------------------------

    def _compute_rv_iv_spread(self) -> pd.DataFrame:
        df = self._loader.chain_df
        if df.empty or "underlying_mid" not in df.columns or "iv" not in df.columns:
            return pd.DataFrame(
                {
                    "timestamp": pd.Series(dtype="int64"),
                    "spread": pd.Series(dtype="float64"),
                }
            )

        # Underlying price per timestamp
        price_df = (
            df.groupby("timestamp")["underlying_mid"]
            .first()
            .reset_index()
            .sort_values("timestamp")
        )
        price_df["log_return"] = np.log(
            price_df["underlying_mid"] / price_df["underlying_mid"].shift(1)
        )
        price_df["rv"] = price_df["log_return"].rolling(window=20, min_periods=2).std()

        # ATM IV per timestamp
        atm_rows: list[dict] = []
        for ts, grp in df.groupby("timestamp"):
            underlying = grp["underlying_mid"].iloc[0]
            grp = grp.copy()
            grp["dist"] = (grp["strike"] - underlying).abs()
            nearest = grp.nsmallest(1, "dist")
            if "side" in nearest.columns:
                atm_iv = nearest["iv"].mean()
            else:
                atm_iv = float(nearest["iv"].iloc[0])
            atm_rows.append({"timestamp": int(ts), "atm_iv": float(atm_iv)})

        atm_df = pd.DataFrame(atm_rows).sort_values("timestamp")
        merged = pd.merge(price_df, atm_df, on="timestamp", how="inner")
        merged["spread"] = merged["rv"] - merged["atm_iv"]
        merged = merged.dropna(subset=["spread"])
        return merged[["timestamp", "spread"]].reset_index(drop=True)

    def _refresh(self, timestamp: int | None = None) -> None:
        ts = timestamp if timestamp is not None else self._controller.current_timestamp
        self.plot.clear()

        if self._series.empty:
            return

        x = self._series["timestamp"].to_numpy(dtype=float)
        y = self._series["spread"].to_numpy(dtype=float)

        self._curve = pg.PlotDataItem(
            x=x, y=y, pen=pg.mkPen("#1e88e5", width=2),
        )
        self.plot.addItem(self._curve)

        self._zero_line = pg.InfiniteLine(
            pos=0.0, angle=0, pen=pg.mkPen("#9e9e9e", width=1, style=Qt.PenStyle.DashLine),
        )
        self.plot.addItem(self._zero_line)

        self._vline = pg.InfiniteLine(
            pos=float(ts), angle=90, pen=pg.mkPen("#e53935", width=1, style=Qt.PenStyle.DashLine),
        )
        self.plot.addItem(self._vline)
