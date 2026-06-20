"""Unusual activity ticker panel."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QListWidget, QListWidgetItem, QVBoxLayout, QWidget

from src.dashboard.qt.options.data_loader import OptionsDataLoader
from src.dashboard.qt.options.snap_controller import SnapController


class UnusualTickerPanel(QWidget):
    """Timestamp-synced unusual-activity alert list."""

    _SEVERITY_COLORS = {
        "info": "#e3f2fd",
        "warning": "#fff8e1",
        "critical": "#ffebee",
    }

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

    def _on_timestamp_changed(self, timestamp: int) -> None:
        self._refresh(timestamp)

    def _on_item_clicked(self, item: QListWidgetItem) -> None:
        payload = item.data(Qt.ItemDataRole.UserRole) or {}
        timestamp = payload.get("timestamp")
        strikes = _as_list(payload.get("strikes"))
        if timestamp is not None:
            self._controller.current_timestamp = int(timestamp)
        if strikes:
            self._controller.current_strike = int(strikes[0])

    def _refresh(self, timestamp: int | None = None) -> None:
        timestamp = timestamp if timestamp is not None else self._controller.current_timestamp
        self._list.clear()
        alerts = self._loader.alerts_at(timestamp)
        if alerts.empty:
            self._list.addItem(f"t={timestamp} — no unusual activity")
            return

        severity_order = {"critical": 0, "warning": 1, "info": 2}
        alerts = alerts.assign(
            _severity_rank=alerts["severity"].map(severity_order).fillna(3)
            if "severity" in alerts.columns
            else 3
        ).sort_values(["_severity_rank", "alert_type"])

        for _, row in alerts.iterrows():
            item = QListWidgetItem(self._format_row(row))
            severity = str(row.get("severity", "info"))
            item.setBackground(QColor(self._SEVERITY_COLORS.get(severity, "#f5f5f5")))
            item.setData(
                Qt.ItemDataRole.UserRole,
                {
                    "timestamp": int(row.get("timestamp", timestamp)),
                    "strikes": _as_list(row.get("strikes", [])),
                },
            )
            self._list.addItem(item)

    @staticmethod
    def _format_row(row) -> str:
        alert_type = row.get("alert_type", "alert")
        severity = row.get("severity", "info")
        strikes = _as_list(row.get("strikes", []))
        strike_text = ",".join(str(int(s)) for s in strikes if str(s) != "nan")
        description = row.get("description", "")
        prefix = f"{severity} {alert_type}"
        if strike_text:
            prefix = f"{prefix} [{strike_text}]"
        return f"{prefix} — {description}"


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
