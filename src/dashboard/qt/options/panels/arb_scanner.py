"""Arbitrage scanner panel."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QListWidget, QListWidgetItem, QVBoxLayout, QWidget

from src.dashboard.qt.options.data_loader import OptionsDataLoader
from src.dashboard.qt.options.snap_controller import SnapController


class ArbScannerPanel(QWidget):
    """Current-tick no-arbitrage and parity violations."""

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
        violations = self._loader.violations_at(timestamp)
        if violations.empty:
            self._list.addItem(f"t={timestamp} — no arb violations across {len(snap)} rows")
            return

        for _, row in violations.iterrows():
            strikes = _as_list(row.get("strikes", []))
            label = self._format_row(row)
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, strikes)
            self._list.addItem(item)

    @staticmethod
    def _format_row(row) -> str:
        vtype = row.get("violation_type", "violation")
        strikes = _as_list(row.get("strikes", []))
        metrics = row.get("metrics", {})
        strike_text = "/".join(str(int(s)) for s in strikes if str(s) != "nan")
        edge = ""
        if isinstance(metrics, dict):
            value = metrics.get("diff", metrics.get("excess", metrics.get("value")))
            if value is not None:
                edge = f" edge={float(value):.3f}"
        description = row.get("description", "")
        return f"{vtype} {strike_text}{edge} — {description}"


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
