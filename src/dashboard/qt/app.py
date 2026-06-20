"""Qt dashboard entry point.

Usage:
    python -m src.dashboard.qt <run_dir>

`<run_dir>` is a `backtests/local/<variant>/<ts>/` directory
produced with `capture_detail=True`. On Windows 11 + WSL2, the
window opens natively via WSLg; on headless / test envs, set
`QT_QPA_PLATFORM=offscreen` to construct widgets without a display.

Layout matches the Frankfurt screenshot's 7-zone structure:

    ┌────────────────────────┬──────────────┐
    │ MainPlotPanel      [1] │ InfoPane   [4]│
    │                        ├──────────────┤
    │ PnLPanel           [2] │ LogControls[5]│
    │ PositionPanel      [3] ├──────────────┤
    │                        │ TraderGrid [6]│
    ├────────────────────────┼──────────────┤
    │ LogViewerDock (bottom, dockable) [4+] │
    └────────────────────────┴──────────────┘
"""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from src.dashboard.qt.controls import (
    EventNavigator,
    FillInspector,
    InfoPane,
    LevelFilter,
    LogControls,
    ThresholdSliders,
    TraderGrid,
)
from src.dashboard.qt.data import RunData, load
from src.dashboard.qt.hover import HoverController
from src.dashboard.qt.panels import (
    LogViewerDock,
    MainPlotPanel,
    PnLPanel,
    PositionPanel,
)


class QtDashboardMainWindow(QMainWindow):
    """Top-level window arranging the 7-zone Frankfurt layout."""

    def __init__(self, run_data: RunData, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._run_data = run_data
        self._fitting = False  # re-entrancy guard for WSL maximize fit
        self._apply_title()

        # Left column: main plot + pnl + position + LOG VIEWER as a
        # single vertical QSplitter. Log viewer used to be a QDockWidget
        # at the bottom-dock area; that added a class of WSLg/Qt layout
        # bugs that repeatedly collapsed the position panel on maximize
        # (three rounds of attempted dock clamps didn't fix it — the
        # root cause is deep in QMainWindow+dock interaction on WSLg).
        # A flat 4-way splitter is correct by construction; user can
        # still drag the handles to resize each panel. Detachable-log
        # feature retired.
        self.main_panel = MainPlotPanel(run_data, self)
        self.pnl_panel = PnLPanel(run_data, self)
        self.position_panel = PositionPanel(run_data, self)
        self.log_panel = LogViewerDock(run_data, self)
        self.log_dock = self.log_panel  # back-compat alias for tests
        self.main_panel.setMinimumHeight(220)
        self.pnl_panel.setMinimumHeight(100)
        self.position_panel.setMinimumHeight(100)
        self.log_panel.setMinimumHeight(120)
        left = QSplitter(Qt.Orientation.Vertical, self)
        left.addWidget(self.main_panel)
        left.addWidget(self.pnl_panel)
        left.addWidget(self.position_panel)
        left.addWidget(self.log_panel)
        left.setStretchFactor(0, 6)
        left.setStretchFactor(1, 2)
        left.setStretchFactor(2, 2)
        left.setStretchFactor(3, 2)
        for i in range(4):
            left.setCollapsible(i, False)
        left.setSizes([600, 180, 180, 200])

        # Right column: info + log controls + trader grid + thresholds.
        # Flex bounds (not FixedWidth) so the column participates in resize
        # events — using setFixedWidth broke maximize transitions on WSLg.
        right = QWidget(self)
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(4, 4, 4, 4)
        self.info_pane = InfoPane(run_data, self)
        self.log_controls = LogControls(run_data, self)
        self.event_navigator = EventNavigator(run_data, self)
        self.fill_inspector = FillInspector(run_data, self)
        self.level_filter = LevelFilter(max_level=4, parent=self)
        self.trader_grid = TraderGrid(run_data, self)
        self.threshold_sliders = ThresholdSliders(run_data, self)
        right_layout.addWidget(self.info_pane, stretch=5)
        right_layout.addWidget(self.log_controls, stretch=1)
        right_layout.addWidget(self.event_navigator, stretch=1)
        right_layout.addWidget(self.fill_inspector, stretch=4)
        right_layout.addWidget(self.level_filter, stretch=1)
        right_layout.addWidget(self.trader_grid, stretch=2)
        right_layout.addWidget(self.threshold_sliders, stretch=1)
        right.setMinimumWidth(280)
        right.setMaximumWidth(520)

        # Top-level splitter
        top_split = QSplitter(Qt.Orientation.Horizontal, self)
        top_split.addWidget(left)
        top_split.addWidget(right)
        top_split.setStretchFactor(0, 4)
        top_split.setStretchFactor(1, 1)
        top_split.setCollapsible(0, False)  # left column always visible
        top_split.setCollapsible(1, False)
        top_split.setSizes([1280, 320])  # initial split hint
        self.setCentralWidget(top_split)

        # (Log viewer is now the 4th widget in `left`, not a dock.)

        # Hover wiring — connects mouse move → crosshair + info + log
        self.hover = HoverController(
            run_data,
            main=self.main_panel, pnl=self.pnl_panel, position=self.position_panel,
            info=self.info_pane, log=self.log_dock,
        )

        # Control → panel bindings
        self.log_controls.product_changed.connect(self.main_panel.set_product)
        self.log_controls.product_changed.connect(self.info_pane.set_product)
        self.log_controls.product_changed.connect(self.event_navigator.set_product)
        self.log_controls.product_changed.connect(self.fill_inspector.set_product)
        self.log_controls.normalize_changed.connect(self.main_panel.set_normalize_mode)
        self.trader_grid.filter_changed.connect(self.main_panel.set_participation_filter)
        self.trader_grid.qty_range_changed.connect(self.main_panel.set_qty_range)
        self.threshold_sliders.min_label_qty_changed.connect(
            self.main_panel.set_min_label_qty,
        )
        self.level_filter.visibility_changed.connect(
            self.main_panel.set_level_visibility,
        )
        self.event_navigator.jump_requested.connect(self.hover.jump_to_timestamp)
        self.event_navigator.event_highlight_requested.connect(self.hover.highlight_event)
        self.fill_inspector.jump_requested.connect(self.hover.jump_to_timestamp)
        self.hover.timestamp_changed.connect(self.event_navigator.set_current_timestamp)
        self.hover.timestamp_changed.connect(self.fill_inspector.set_current_timestamp)

        # Menu bar — provides window controls even when WSLg chrome is missing
        self._build_menubar()

        # Status bar with the run-dir path and a hint
        self.statusBar().showMessage(
            f"{run_data.run_dir}  ·  Ctrl+Q to quit",
        )

        self._resize_and_center()

    def changeEvent(self, event) -> None:  # type: ignore[override]
        """Log window-state transitions — no more dock reclamp (splitter-based)."""
        import logging
        import os

        from PySide6.QtCore import QEvent, QTimer
        if event.type() == QEvent.Type.WindowStateChange:
            state = self.windowState()
            flags = []
            if state & Qt.WindowState.WindowMaximized:
                flags.append("Maximized")
            if state & Qt.WindowState.WindowMinimized:
                flags.append("Minimized")
            if state & Qt.WindowState.WindowFullScreen:
                flags.append("FullScreen")
            if not flags:
                flags.append("Normal")
            logging.info(
                "[qt] StateChange -> %s | win=%dx%d@(%d,%d) | "
                "main=%d pnl=%d pos=%d log=%d",
                "+".join(flags), self.width(), self.height(),
                self.x(), self.y(),
                self.main_panel.height(), self.pnl_panel.height(),
                self.position_panel.height(), self.log_panel.height(),
            )

            is_wsl = bool(
                os.environ.get("WSL_DISTRO_NAME")
                or os.environ.get("WSLENV")
            )

            def _fake_maximize_on_wsl() -> None:
                """Replace WSLg's broken maximize with manual fit.

                WSLg draws window chrome (title bar + borders) OUTSIDE
                the Qt geometry rect but reports `frameGeometry() ==
                geometry()` (zero insets). So when Qt "maximizes" to
                `avail`, the WSLg-drawn title bar lands 27 px ABOVE
                `avail.top` — off-screen, unreachable.

                Fix: detect the transition INTO Maximized, revert to
                Normal state, and manually `setGeometry()` into a rect
                that leaves room for the WSLg chrome. Measured chrome
                (Windows 11 WSLg 2026-04 @ 125% scale): 27 px top, 6
                px L/R/bottom.

                The `_fitting` guard prevents our `showNormal()` from
                triggering another recursive changeEvent handler.
                """
                if not is_wsl or self._fitting:
                    return
                if not self.isMaximized():
                    return
                self._fitting = True
                try:
                    avail = QApplication.primaryScreen().availableGeometry()
                    TOP_CHROME = 27
                    SIDE_CHROME = 6
                    BOTTOM_CHROME = 6
                    # Leave maximized state first so Qt/WM stops
                    # re-clamping our geometry to its maximize rect.
                    self.showNormal()
                    self.setGeometry(
                        avail.x() + SIDE_CHROME,
                        avail.y() + TOP_CHROME,
                        avail.width() - 2 * SIDE_CHROME,
                        avail.height() - TOP_CHROME - BOTTOM_CHROME,
                    )
                finally:
                    self._fitting = False

            def _log_post() -> None:
                def _g(w):
                    if not w:
                        return "nil"
                    p = w.mapToGlobal(w.rect().topLeft())
                    return f"vis={w.isVisible()} @({p.x()},{p.y()}) {w.width()}x{w.height()}"
                logging.info(
                    "[qt] post-state | win=%dx%d@(%d,%d) | main=%s | pnl=%s | pos=%s | log=%s",
                    self.width(), self.height(), self.x(), self.y(),
                    _g(self.main_panel), _g(self.pnl_panel),
                    _g(self.position_panel), _g(self.log_panel),
                )

            # Run fit after the current event processes (so the state
            # change completes first), then log from the settled state.
            QTimer.singleShot(0, _fake_maximize_on_wsl)
            QTimer.singleShot(100, _log_post)
            QTimer.singleShot(300, _log_post)
        super().changeEvent(event)

    def _resize_and_center(self) -> None:
        """Size the window to ~85% of the primary screen and center it.

        Also caps `setMaximumSize` to the primary screen's available
        geometry so maximize transitions can't spread across multi-
        monitor setups (which was clipping the position panel onto a
        shorter secondary screen in the user's 2026-04-21 repro).
        """
        import logging
        screen = QApplication.primaryScreen()
        if screen is None:
            self.resize(1600, 1000)
            return
        avail = screen.availableGeometry()
        w = max(1200, int(avail.width() * 0.85))
        h = max(800, int(avail.height() * 0.85))
        w = min(w, avail.width() - 20)
        h = min(h, avail.height() - 40)
        self.resize(w, h)
        self.move(
            avail.x() + (avail.width() - w) // 2,
            avail.y() + (avail.height() - h) // 2,
        )
        # Cap maximize to primary-screen area — prevents Qt/WSLg from
        # expanding across a multi-monitor virtual desktop where the
        # bottom rows would land on a shorter secondary monitor.
        # Skip on WSL: we handle maximize manually in changeEvent via
        # `_fake_maximize_on_wsl`, and a setMaximumSize cap interferes
        # with that geometry (Qt clamps our setGeometry calls).
        import os
        if not (os.environ.get("WSL_DISTRO_NAME") or os.environ.get("WSLENV")):
            self.setMaximumSize(avail.width(), avail.height())
        # Log detected screens for diagnostic.
        screens = QApplication.screens()
        logging.info(
            "[qt] primary availableGeometry=%dx%d at (%d,%d); max-clamped",
            avail.width(), avail.height(), avail.x(), avail.y(),
        )
        for i, s in enumerate(screens):
            g = s.geometry()
            ag = s.availableGeometry()
            logging.info(
                "[qt]   screen[%d] %s  geom=%dx%d@(%d,%d)  avail=%dx%d@(%d,%d)",
                i, s.name(),
                g.width(), g.height(), g.x(), g.y(),
                ag.width(), ag.height(), ag.x(), ag.y(),
            )
        logging.info(
            "[qt] window %dx%d at (%d,%d)",
            w, h, self.x(), self.y(),
        )

    def _build_menubar(self) -> None:
        menubar = self.menuBar()
        file_menu = menubar.addMenu("&File")
        act_quit = QAction("&Quit", self)
        act_quit.setShortcut(QKeySequence("Ctrl+Q"))
        act_quit.triggered.connect(self.close)
        file_menu.addAction(act_quit)

        view_menu = menubar.addMenu("&View")
        act_toggle_log = QAction("Show &log viewer", self)
        act_toggle_log.setCheckable(True)
        act_toggle_log.setChecked(True)
        act_toggle_log.toggled.connect(self.log_panel.setVisible)
        view_menu.addAction(act_toggle_log)

    def _apply_title(self) -> None:
        meta = self._run_data.meta
        strategy = meta.get("strategy_name", "unknown")
        round_num = meta.get("round", "?")
        day = meta.get("day", "?")
        self.setWindowTitle(f"{strategy} — Round {round_num} Day {day} (Qt)")


def build(run_dir: str | Path) -> QtDashboardMainWindow:
    """Construct the Qt main window for `run_dir` — no show() / exec().

    Safe to call under `QT_QPA_PLATFORM=offscreen`; useful for tests.
    """
    run_data = load(run_dir)
    # QApplication must exist before any widget is created.
    app = QApplication.instance() or QApplication([])
    _ = app  # keep reference alive for widget ownership
    return QtDashboardMainWindow(run_data)


def main(argv: list[str] | None = None) -> int:
    import argparse
    import logging
    args = argv if argv is not None else sys.argv[1:]
    parser = argparse.ArgumentParser(description="Launch the Qt backtest dashboard.")
    parser.add_argument("run_dir", help="Path to a backtests/local/<variant>/<ts> run directory")
    parsed = parser.parse_args(args)
    run_dir = Path(parsed.run_dir)
    if not run_dir.is_dir():
        print(f"error: run_dir not a directory: {run_dir}", file=sys.stderr)
        return 2

    # Verbose logging so maximize transitions are diagnosable.
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
    )

    app = QApplication.instance() or QApplication(sys.argv)
    win = QtDashboardMainWindow(load(run_dir))
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
