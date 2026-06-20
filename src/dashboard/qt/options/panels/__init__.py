"""Options dashboard panels."""

from __future__ import annotations

from src.dashboard.qt.options.panels.arb_scanner import ArbScannerPanel
from src.dashboard.qt.options.panels.chain_table import ChainTablePanel
from src.dashboard.qt.options.panels.greeks_ladder import GreeksLadderPanel
from src.dashboard.qt.options.panels.market_snapshot import MarketSnapshotPanel
from src.dashboard.qt.options.panels.opportunity_list import OpportunityListPanel
from src.dashboard.qt.options.panels.pnl_waterfall import PnlWaterfallPanel
from src.dashboard.qt.options.panels.position_risk import PositionRiskPanel
from src.dashboard.qt.options.panels.price_explorer import PriceExplorerPanel
from src.dashboard.qt.options.panels.residual_heatmap import ResidualHeatmapPanel
from src.dashboard.qt.options.panels.smile_plot import SmilePlotPanel
from src.dashboard.qt.options.panels.timeline_scrubber import TimelineScrubberPanel
from src.dashboard.qt.options.panels.underlying_strip import UnderlyingStripPanel
from src.dashboard.qt.options.panels.unusual_ticker import UnusualTickerPanel

__all__ = [
    "ArbScannerPanel",
    "ChainTablePanel",
    "GreeksLadderPanel",
    "MarketSnapshotPanel",
    "OpportunityListPanel",
    "PnlWaterfallPanel",
    "PositionRiskPanel",
    "PriceExplorerPanel",
    "ResidualHeatmapPanel",
    "SmilePlotPanel",
    "TimelineScrubberPanel",
    "UnusualTickerPanel",
    "UnderlyingStripPanel",
]
