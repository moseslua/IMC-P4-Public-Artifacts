"""Timeline scrubber panel — QSlider for timestamp selection."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSlider, QWidget

from src.dashboard.qt.options.data_loader import OptionsDataLoader
from src.dashboard.qt.options.snap_controller import SnapController


class TimelineScrubberPanel(QWidget):
    """QSlider scrubber wired to a SnapController."""

    def __init__(
        self,
        loader: OptionsDataLoader,
        controller: SnapController,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._loader = loader
        self._controller = controller

        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        self._min_label = QLabel("—", self)
        self._max_label = QLabel("—", self)
        self._current_label = QLabel("—", self)
        self._current_label.setStyleSheet("font-weight: bold; min-width: 60px;")

        self._slider = QSlider(Qt.Orientation.Horizontal, self)
        self._slider.setMinimum(0)
        self._slider.setMaximum(max(0, len(loader.timestamps) - 1))
        self._slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self._slider.setTickInterval(max(1, len(loader.timestamps) // 20))

        layout.addWidget(self._min_label)
        layout.addWidget(self._slider, stretch=1)
        layout.addWidget(self._max_label)
        layout.addWidget(self._current_label)

        self._slider.valueChanged.connect(self._on_slider_changed)
        self._controller.timestamp_changed.connect(self._on_timestamp_changed)
        self._sync_labels()

    # -- slots ------------------------------------------------------------

    def _on_slider_changed(self, value: int) -> None:
        if 0 <= value < len(self._loader.timestamps):
            self._controller.current_timestamp = self._loader.timestamps[value]

    def _on_timestamp_changed(self, timestamp: int) -> None:
        try:
            idx = self._loader.timestamps.index(timestamp)
        except ValueError:
            return
        self._slider.blockSignals(True)
        self._slider.setValue(idx)
        self._slider.blockSignals(False)
        self._sync_labels()

    # -- internals --------------------------------------------------------

    def _sync_labels(self) -> None:
        ts = self._controller.current_timestamp
        self._current_label.setText(str(ts))
        if self._loader.timestamps:
            self._min_label.setText(str(self._loader.timestamps[0]))
            self._max_label.setText(str(self._loader.timestamps[-1]))
