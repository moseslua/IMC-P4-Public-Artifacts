"""Round 4 VEV ladder alpha engine.

The package is intentionally separate from uploadable ``Trader`` files.  It
turns Round 4 CSV data into synchronized features, leak-safe signals, and an
execution-aware research backtest for the VEV middle-ladder thesis.
"""

from src.vev_alpha.config import VevAlphaConfig

__all__ = ["VevAlphaConfig"]
