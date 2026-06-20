"""Sample strategies demonstrating the ``Trader`` class contract.

Each module defines a top-level ``Trader`` class inheriting from
``src.strategy.base.BaseTrader``.  They can be:

- Loaded by the CLI::

    suite run src/strategy/samples/simple_mm.py 1 0

- Imported and instantiated in tests::

    from src.strategy.samples.simple_mm import Trader
    trader = Trader()

- Discovered via the registry::

    from src.strategy import registry
    trader = registry.load("sample:simple_mm")
"""

from __future__ import annotations

from src.strategy.samples.simple_mm import Trader as SimpleMMTrader
from src.strategy.samples.fv_taker import Trader as FVTakerTrader
from src.strategy.samples.multi_product import Trader as MultiProductTrader
from src.strategy.samples.options_scaffold import Trader as OptionsScaffoldTrader

__all__ = [
    "SimpleMMTrader",
    "FVTakerTrader",
    "MultiProductTrader",
    "OptionsScaffoldTrader",
]
