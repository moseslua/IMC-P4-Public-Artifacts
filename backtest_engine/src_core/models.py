"""IMC Prosperity 4 official dataclasses.

These types replicate the official IMC API exactly so that strategy code
written for the competition runs unmodified inside our suite.
"""

from dataclasses import dataclass, field


@dataclass
class Listing:
    symbol: str
    product: str
    denomination: str


@dataclass
class Order:
    symbol: str
    price: int
    quantity: int


@dataclass
class OrderDepth:
    buy_orders: dict[int, int] = field(default_factory=dict)
    sell_orders: dict[int, int] = field(default_factory=dict)


@dataclass
class Trade:
    symbol: str
    price: int
    quantity: int
    buyer: str = ""
    seller: str = ""
    timestamp: int = 0


@dataclass
class ConversionObservation:
    bidPrice: float
    askPrice: float
    transportFees: float
    exportTariff: float
    importTariff: float
    sugarPrice: float
    sunlightIndex: float


@dataclass
class Observation:
    plainValueObservations: dict[str, int] = field(default_factory=dict)
    conversionObservations: dict[str, ConversionObservation] = field(default_factory=dict)


@dataclass
class TradingState:
    traderData: str = ""
    timestamp: int = 0
    listings: dict[str, Listing] = field(default_factory=dict)
    order_depths: dict[str, OrderDepth] = field(default_factory=dict)
    own_trades: dict[str, list[Trade]] = field(default_factory=dict)
    market_trades: dict[str, list[Trade]] = field(default_factory=dict)
    position: dict[str, int] = field(default_factory=dict)
    observations: Observation = field(default_factory=Observation)
