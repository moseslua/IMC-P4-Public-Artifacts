"""Opportunity ranking panel."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QListWidget, QListWidgetItem, QVBoxLayout, QWidget

from src.dashboard.qt.options.data_loader import OptionsDataLoader
from src.dashboard.qt.options.snap_controller import SnapController


class OpportunityListPanel(QWidget):
    """Ranked current-tick candidate trades."""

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

        self._list = QListWidget(self)
        layout.addWidget(self._list)

        self._controller.timestamp_changed.connect(self._on_timestamp_changed)
        self._list.itemClicked.connect(self._on_item_clicked)
        self._refresh()

    # -- slots ------------------------------------------------------------

    def _on_timestamp_changed(self, timestamp: int) -> None:
        self._refresh(timestamp)

    def _on_item_clicked(self, item: QListWidgetItem) -> None:
        strikes = _as_list(item.data(Qt.ItemDataRole.UserRole))
        if strikes:
            self._controller.current_strike = int(strikes[0])

    # -- internals --------------------------------------------------------

    def _refresh(self, timestamp: int | None = None) -> None:
        timestamp = timestamp if timestamp is not None else self._controller.current_timestamp
        snap = self._loader.snapshot_at(timestamp)
        self._list.clear()
        opportunities = self._loader.opportunities_at(timestamp)
        if opportunities.empty:
            self._list.addItem(f"t={timestamp} — no ranked opportunities across {len(snap)} rows")
            return

        opportunities = opportunities.sort_values(
            ["confidence", "expected_edge"],
            ascending=[False, False],
        )
        for _, row in opportunities.iterrows():
            strikes = _as_list(row.get("strikes", []))
            item = QListWidgetItem(self._format_row(row))
            item.setData(Qt.ItemDataRole.UserRole, strikes)
            self._list.addItem(item)

    @staticmethod
    def _format_row(row) -> str:
        strikes = _as_list(row.get("strikes", []))
        sides = _as_list(row.get("sides", []))
        legs = " ".join(
            f"{side}{int(strike)}"
            for strike, side in zip(strikes, sides, strict=False)
            if str(strike) != "nan"
        )
        opp_type = row.get("opp_type", "opportunity")
        edge = float(row.get("expected_edge", 0.0))
        confidence = float(row.get("confidence", 0.0))
        headroom = int(row.get("headroom", 0))
        return f"{opp_type} {legs} edge={edge:.4f} conf={confidence:.2f} room={headroom}"


def _as_list(value) -> list:
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if hasattr(value, "tolist"):
        converted = value.tolist()
        return converted if isinstance(converted, list) else [converted]
    if value is None:
        return []
    return [value]
