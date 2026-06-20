"""Volume profile panel — total volume by strike."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyqtgraph as pg
from PySide6.QtWidgets import QVBoxLayout, QWidget

from src.dashboard.qt.options.data_loader import OptionsDataLoader
from src.dashboard.qt.options.shared.theme import apply_white_theme
from src.dashboard.qt.options.snap_controller import SnapController


class VolumeProfilePanel(QWidget):
    """Vertical bar chart of total volume by strike over the full session."""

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
        apply_white_theme(self.plot, title="Volume Profile", left_label="Volume")
        self.plot.setDownsampling(auto=True, mode="peak")
        self.plot.setClipToView(True)
        layout.addWidget(self.plot)

        self._profile: pd.DataFrame = self._compute_volume_profile()
        self._bars: pg.BarGraphItem | None = None
        self._highlight: pg.BarGraphItem | None = None

        self._controller.timestamp_changed.connect(self._on_timestamp_changed)
        self._controller.strike_changed.connect(self._on_strike_changed)
        self._refresh()

    def _on_timestamp_changed(self, timestamp: int) -> None:
        self._refresh(timestamp)

    def _on_strike_changed(self, strike: int) -> None:
        self._refresh()

    def _compute_volume_profile(self) -> pd.DataFrame:
        df = self._loader.chain_df
        if df.empty or "last_trade_qty" not in df.columns:
            return pd.DataFrame(
                {"strike": pd.Series(dtype="int64"), "volume": pd.Series(dtype="float64")}
            )

        profile = df.groupby("strike")["last_trade_qty"].sum().reset_index()
        profile = profile.rename(columns={"last_trade_qty": "volume"})
        return profile.sort_values("strike").reset_index(drop=True)

    def _refresh(self, timestamp: int | None = None) -> None:
        self.plot.clear()
        self._bars = None
        self._highlight = None

        if self._profile.empty:
            return

        strikes = self._profile["strike"].to_numpy(dtype=float)
        volumes = self._profile["volume"].to_numpy(dtype=float)

        width = float(np.min(np.diff(strikes)) * 0.8) if len(strikes) > 1 else 1.0

        self._bars = pg.BarGraphItem(
            x=strikes,
            height=volumes,
            width=width,
            brush=pg.mkBrush("#1e88e5"),
            pen=pg.mkPen("#0d47a1", width=0.5),
        )
        self.plot.addItem(self._bars)

        # Highlight current strike
        ts = timestamp if timestamp is not None else self._controller.current_timestamp
        snap = self._loader.snapshot_at(ts)
        current_strike = self._controller.current_strike
        if current_strike is None and not snap.empty and "underlying_mid" in snap.columns:
            underlying = float(snap["underlying_mid"].iloc[0])
            current_strike = int(snap.loc[(snap["strike"] - underlying).abs().idxmin(), "strike"])

        if current_strike is not None:
            mask = self._profile["strike"] == current_strike
            if mask.any():
                hl_strike = self._profile.loc[mask, "strike"].to_numpy(dtype=float)
                hl_vol = self._profile.loc[mask, "volume"].to_numpy(dtype=float)
                self._highlight = pg.BarGraphItem(
                    x=hl_strike,
                    height=hl_vol,
                    width=width,
                    brush=pg.mkBrush("#e53935"),
                    pen=pg.mkPen("#b71c1c", width=0.5),
                )
                self.plot.addItem(self._highlight)
