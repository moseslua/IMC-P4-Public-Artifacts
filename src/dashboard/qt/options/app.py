"""Options replay dashboard main window."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QGridLayout,
    QHBoxLayout,
    QMainWindow,
    QMenu,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from src.dashboard.qt.options.data_loader import OptionsDataLoader
from src.dashboard.qt.options.panels import (
    ArbScannerPanel,
    ChainTablePanel,
    GreeksLadderPanel,
    MarketSnapshotPanel,
    OpportunityListPanel,
    PnlWaterfallPanel,
    PositionRiskPanel,
    PriceExplorerPanel,
    ResidualHeatmapPanel,
    SmilePlotPanel,
    TimelineScrubberPanel,
    UnderlyingStripPanel,
    UnusualTickerPanel,
)
from src.dashboard.qt.options.panels.time_series import (
    AcfHalflifePanel,
    AtmIvSeriesPanel,
    FitQualitySeriesPanel,
    FlowImbalanceHeatmapPanel,
    GammaExposureMapPanel,
    GreeksPathPanel,
    IvRankSeriesPanel,
    IvSurfaceViewPanel,
    RvIvSpreadPanel,
    SkewIndexSeriesPanel,
    StrikeCorrelationPanel,
    TermStructureAnimPanel,
    VolumeProfilePanel,
)
from src.dashboard.qt.options.snap_controller import SnapController


class OptionsQtDashboardMainWindow(QMainWindow):
    """Top-level window arranging the options replay layout.

    Uses a QTabWidget as the central widget:
        - Tab 1 "Prices"  : underlying and option mid-price replay
        - Tab 2 "Time Series" : grid of time-series panels
        - Tab 3 "Risk"    : greeks ladder, position risk, gamma exposure
        - Tab 4 "Opportunities" : opportunity list + arb scanner + alerts
    """

    def __init__(
        self,
        loader: OptionsDataLoader,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._loader = loader
        self._controller = SnapController(loader)

        self.setWindowTitle("Options Replay Dashboard")
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background: #ffffff;
                color: #111111;
            }
            QTabWidget::pane {
                border: 1px solid #c8d2dc;
                top: -1px;
            }
            QTabBar::tab {
                background: #eef3f8;
                color: #111111;
                padding: 7px 12px;
                border: 1px solid #c8d2dc;
                border-bottom: 0;
                min-width: 96px;
            }
            QTabBar::tab:selected {
                background: #ffffff;
                font-weight: 700;
            }
            QListWidget {
                background: #ffffff;
                alternate-background-color: #f7f9fb;
                color: #111111;
                border: 1px solid #d9e1e8;
                font-size: 11px;
            }
            QListWidget::item {
                padding: 5px 6px;
                border-bottom: 1px solid #eef3f8;
            }
            QListWidget::item:selected {
                background: #d8e8ff;
                color: #111111;
            }
            QMenuBar, QMenu {
                background: #ffffff;
                color: #111111;
            }
            """
        )

        # -- panels ---------------------------------------------------------
        self.underlying_strip = UnderlyingStripPanel(loader, self._controller, self)
        self.price_explorer = PriceExplorerPanel(loader, self._controller, self)
        self.chain_table = ChainTablePanel(loader, self._controller, self)
        self.smile_plot = SmilePlotPanel(loader, self._controller, self)
        self.residual_heatmap = ResidualHeatmapPanel(loader, self._controller, self)
        self.greeks_ladder = GreeksLadderPanel(loader, self._controller, self)
        self.market_snapshot = MarketSnapshotPanel(loader, self._controller, self)
        self.opportunity_list = OpportunityListPanel(loader, self._controller, self)
        self.arb_scanner = ArbScannerPanel(loader, self._controller, self)
        self.timeline_scrubber = TimelineScrubberPanel(loader, self._controller, self)
        self.position_risk = PositionRiskPanel(loader, self._controller, self)
        self.pnl_waterfall = PnlWaterfallPanel(loader, self._controller, self)
        self.unusual_ticker = UnusualTickerPanel(loader, self._controller, self)
        self.opportunity_alerts = UnusualTickerPanel(loader, self._controller, self)

        # Time-series panels
        self.atm_iv_series = AtmIvSeriesPanel(loader, self._controller, self)
        self.iv_surface_view = IvSurfaceViewPanel(loader, self._controller, self)
        self.rv_iv_spread = RvIvSpreadPanel(loader, self._controller, self)
        self.greeks_path = GreeksPathPanel(loader, self._controller, self)
        self.acf_halflife_plot = AcfHalflifePanel(loader, self._controller, self)
        self.fit_quality_series = FitQualitySeriesPanel(loader, self._controller, self)
        self.volume_profile = VolumeProfilePanel(loader, self._controller, self)
        self.term_structure_anim = TermStructureAnimPanel(loader, self._controller, self)
        self.flow_imbalance_heatmap = FlowImbalanceHeatmapPanel(loader, self._controller, self)
        self.strike_correlation = StrikeCorrelationPanel(loader, self._controller, self)
        self.iv_rank_series = IvRankSeriesPanel(loader, self._controller, self)
        self.skew_index_series = SkewIndexSeriesPanel(loader, self._controller, self)
        self.gamma_exposure_map = GammaExposureMapPanel(loader, self._controller, self)
        self.risk_gamma_exposure_map = GammaExposureMapPanel(loader, self._controller, self)

        # -- Tab 1 : Prices -------------------------------------------------
        tab_prices = self._build_prices_tab()

        # -- Tab 2 : Time Series --------------------------------------------
        tab_time_series = self._build_time_series_tab()

        # -- Tab 3 : Risk ---------------------------------------------------
        tab_risk = self._build_risk_tab()

        # -- Tab 4 : Opportunities ------------------------------------------
        tab_opportunities = self._build_opportunities_tab()

        # -- QTabWidget -----------------------------------------------------
        self._tab_widget = QTabWidget(self)
        self._tab_widget.addTab(tab_prices, "Prices")
        self._tab_widget.addTab(tab_time_series, "Time Series")
        self._tab_widget.addTab(tab_risk, "Risk")
        self._tab_widget.addTab(tab_opportunities, "Opportunities")
        self.setCentralWidget(self._tab_widget)

        # -- View menu ------------------------------------------------------
        self._build_menu_bar()

        self._resize_and_center()

    # ------------------------------------------------------------------
    # Tab builders
    # ------------------------------------------------------------------

    def _build_prices_tab(self) -> QWidget:
        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(self.price_explorer)
        split.addWidget(self.chain_table)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setCollapsible(0, False)
        split.setCollapsible(1, False)
        split.setSizes([560, 280])

        wrapper = QWidget()
        wlayout = QVBoxLayout(wrapper)
        wlayout.setContentsMargins(0, 0, 0, 0)
        wlayout.setSpacing(2)
        wlayout.addWidget(self.underlying_strip)
        wlayout.addWidget(split)
        wlayout.addWidget(self.timeline_scrubber)
        return wrapper

    def _build_time_series_tab(self) -> QWidget:
        widget = QWidget()
        grid = QGridLayout(widget)
        grid.setContentsMargins(4, 4, 4, 4)
        grid.setSpacing(4)

        panels = [
            self.atm_iv_series,
            self.iv_surface_view,
            self.rv_iv_spread,
            self.greeks_path,
            self.acf_halflife_plot,
            self.fit_quality_series,
            self.volume_profile,
            self.term_structure_anim,
            self.flow_imbalance_heatmap,
            self.strike_correlation,
            self.iv_rank_series,
            self.skew_index_series,
            self.gamma_exposure_map,
        ]

        cols = 3
        for idx, panel in enumerate(panels):
            row = idx // cols
            col = idx % cols
            grid.addWidget(panel, row, col)

        return widget

    def _build_risk_tab(self) -> QWidget:
        widget = QWidget()
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        left = QVBoxLayout()
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(2)
        left.addWidget(self.greeks_ladder, stretch=2)
        left.addWidget(self.position_risk, stretch=2)

        right = QVBoxLayout()
        right.setContentsMargins(0, 0, 0, 0)
        right.setSpacing(2)
        right.addWidget(self.market_snapshot, stretch=1)
        right.addWidget(self.risk_gamma_exposure_map, stretch=2)

        left_w = QWidget()
        left_w.setLayout(left)
        right_w = QWidget()
        right_w.setLayout(right)

        layout.addWidget(left_w, stretch=2)
        layout.addWidget(right_w, stretch=1)
        return widget

    def _build_opportunities_tab(self) -> QWidget:
        widget = QWidget()
        layout = QHBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self.opportunity_list, stretch=1)
        layout.addWidget(self.arb_scanner, stretch=1)
        layout.addWidget(self.opportunity_alerts, stretch=1)
        return widget

    # ------------------------------------------------------------------
    # Menu
    # ------------------------------------------------------------------

    def _build_menu_bar(self) -> None:
        menubar = self.menuBar()
        view_menu = QMenu("View", self)

        self._panel_visibility_actions: dict[str, object] = {}
        panel_map = {
            "Underlying Strip": self.underlying_strip,
            "Price Explorer": self.price_explorer,
            "Chain Table": self.chain_table,
            "Smile Plot": self.smile_plot,
            "Residual Heatmap": self.residual_heatmap,
            "Greeks Ladder": self.greeks_ladder,
            "Market Quality": self.market_snapshot,
            "Position Risk": self.position_risk,
            "P&L Attribution": self.pnl_waterfall,
            "Opportunity List": self.opportunity_list,
            "Arb Scanner": self.arb_scanner,
            "Unusual Activity": self.unusual_ticker,
            "Opportunity Alerts": self.opportunity_alerts,
            "Timeline Scrubber": self.timeline_scrubber,
            "ATM IV Series": self.atm_iv_series,
            "IV Surface View": self.iv_surface_view,
            "RV/IV Spread": self.rv_iv_spread,
            "Greeks Path": self.greeks_path,
            "ACF/Half-life": self.acf_halflife_plot,
            "Fit Quality": self.fit_quality_series,
            "Volume Profile": self.volume_profile,
            "Term Structure": self.term_structure_anim,
            "Flow Imbalance": self.flow_imbalance_heatmap,
            "Strike Correlation": self.strike_correlation,
            "IV Rank": self.iv_rank_series,
            "Skew Index": self.skew_index_series,
            "Gamma Exposure": self.gamma_exposure_map,
            "Risk Gamma Exposure": self.risk_gamma_exposure_map,
        }

        for name, panel in panel_map.items():
            action = view_menu.addAction(name)
            action.setCheckable(True)
            action.setChecked(True)
            action.triggered.connect(panel.setVisible)
            self._panel_visibility_actions[name] = action

        menubar.addMenu(view_menu)

    # ------------------------------------------------------------------
    # Sizing helpers (mirrors QtDashboardMainWindow)
    # ------------------------------------------------------------------

    def _resize_and_center(self) -> None:
        screen = QApplication.primaryScreen()
        if screen is None:
            self.resize(1400, 900)
            return
        avail = screen.availableGeometry()
        w = max(1200, int(avail.width() * 0.80))
        h = max(800, int(avail.height() * 0.80))
        w = min(w, avail.width() - 20)
        h = min(h, avail.height() - 40)
        self.resize(w, h)
        self.move(
            avail.x() + (avail.width() - w) // 2,
            avail.y() + (avail.height() - h) // 2,
        )
        logging.info(
            "[options-qt] window %dx%d at (%d,%d)",
            w, h, self.x(), self.y(),
        )


def build(run_dir: str | Path) -> OptionsQtDashboardMainWindow:
    """Construct the options Qt dashboard for a run directory."""
    loader = OptionsDataLoader.from_run_dir(run_dir)
    app = QApplication.instance() or QApplication([])
    _ = app
    return OptionsQtDashboardMainWindow(loader)


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if not args:
        print("usage: python -m src.dashboard.qt.options <run_dir>", file=sys.stderr)
        return 2
    run_dir = Path(args[0])
    if not run_dir.is_dir():
        print(f"error: run_dir not a directory: {run_dir}", file=sys.stderr)
        return 2

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    app = QApplication.instance() or QApplication(sys.argv)
    win = OptionsQtDashboardMainWindow(OptionsDataLoader.from_run_dir(run_dir))
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
