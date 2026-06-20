"""Calibrated bot quoting models extracted from chrispyroberts/imc-prosperity-4.

Source: vendor/imc-prosperity-4/calibration/ and rust_simulator/src/main.rs
Calibration accuracy: 97-99% match on bid/ask prices against tutorial data.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class VolumeRange:
    """Uniform integer distribution [lo, hi] inclusive."""
    lo: int
    hi: int


@dataclass(frozen=True)
class WeightedSizes:
    """Discrete distribution: size -> weight (unnormalized)."""
    weights: dict[int, int]

    @property
    def total(self) -> int:
        return sum(self.weights.values())

    def prob(self, size: int) -> float:
        return self.weights.get(size, 0) / self.total


@dataclass(frozen=True)
class Bot1Model:
    """Wall bot — deepest level, always present, symmetric."""
    offset: int  # distance from round(FV) on each side
    volume: VolumeRange


@dataclass(frozen=True)
class Bot2Model:
    """Inner bot — best bid/ask, always present, asymmetric rounding."""
    bid_formula: str  # human-readable quoting rule
    ask_formula: str
    volume: VolumeRange


@dataclass(frozen=True)
class Bot3BidModel:
    """Bot 3 bid quoting: passive vs aggressive."""
    passive_offsets: tuple[int, ...]  # from round(FV)
    passive_volume: VolumeRange
    passive_prob: float  # fraction of bids that are passive
    aggressive_offsets: tuple[int, ...]
    aggressive_volume: VolumeRange


@dataclass(frozen=True)
class Bot3AskModel:
    """Bot 3 ask quoting: passive vs aggressive."""
    passive_offsets: tuple[int, ...]
    passive_volume: VolumeRange
    passive_prob: float
    aggressive_offsets: tuple[int, ...]
    aggressive_volume: VolumeRange


@dataclass(frozen=True)
class Bot3Model:
    """Near-FV bot — rare, single-sided, sometimes aggressive."""
    presence_rate: float  # probability of appearing on any tick
    side_bid_prob: float  # probability of bidding (vs asking)
    bid: Bot3BidModel
    ask: Bot3AskModel


@dataclass(frozen=True)
class FairValueModel:
    """Fair-value dynamics for a product."""
    initial_values: dict[int, float]  # day -> starting FV
    sigma_per_tick: float  # Gaussian step volatility (0 = fixed FV)
    quantization: str  # "none", "half", "quarter"


@dataclass(frozen=True)
class TradeActivityModel:
    """Probability of market trades occurring."""
    active_prob: float  # probability a trade happens on any tick
    buy_prob: float  # probability trade is a buy (given active)
    buy_sizes: WeightedSizes
    sell_sizes: WeightedSizes
    second_trade_prob: float  # probability of a second trade on same tick


@dataclass(frozen=True)
class ProductCalibration:
    """Complete calibration for one product in one round."""
    product: str
    round: str
    position_limit: int
    fair_value: FairValueModel
    bot1: Bot1Model
    bot2: Bot2Model
    bot3: Bot3Model
    trades: TradeActivityModel


# ---------------------------------------------------------------------------
# Round 0 calibrations
# ---------------------------------------------------------------------------

TOMATOES_ROUND0 = ProductCalibration(
    product="TOMATOES",
    round="round0",
    position_limit=80,
    fair_value=FairValueModel(
        initial_values={-2: 5000.0, -1: 5006.0},
        sigma_per_tick=0.496,
        quantization="quarter",
    ),
    bot1=Bot1Model(
        offset=8,
        volume=VolumeRange(15, 25),
    ),
    bot2=Bot2Model(
        bid_formula="floor(FV + 0.75) - 7",
        ask_formula="ceil(FV + 0.25) + 6",
        volume=VolumeRange(5, 10),
    ),
    bot3=Bot3Model(
        presence_rate=0.063,  # 125/1999 timestamps
        side_bid_prob=0.50,
        bid=Bot3BidModel(
            passive_offsets=(-2, -1),
            passive_volume=VolumeRange(2, 6),
            passive_prob=2 / 3,
            aggressive_offsets=(0, 1),
            aggressive_volume=VolumeRange(5, 12),
        ),
        ask=Bot3AskModel(
            passive_offsets=(0, 1),
            passive_volume=VolumeRange(2, 6),
            passive_prob=2 / 3,
            aggressive_offsets=(-2, -1),
            aggressive_volume=VolumeRange(5, 12),
        ),
    ),
    trades=TradeActivityModel(
        active_prob=819 / 20_000,  # 4.095%
        buy_prob=387 / 820,  # 47.20%
        buy_sizes=WeightedSizes({2: 99, 3: 85, 4: 101, 5: 100, 6: 2}),
        sell_sizes=WeightedSizes({2: 110, 3: 125, 4: 101, 5: 97}),
        second_trade_prob=1 / 819,
    ),
)

EMERALDS_ROUND0 = ProductCalibration(
    product="EMERALDS",
    round="round0",
    position_limit=80,
    fair_value=FairValueModel(
        initial_values={-2: 10_000.0, -1: 10_000.0},
        sigma_per_tick=0.0,  # fixed FV
        quantization="none",
    ),
    bot1=Bot1Model(
        offset=8,
        volume=VolumeRange(10, 15),
    ),
    bot2=Bot2Model(
        bid_formula="FV - 10",
        ask_formula="FV + 10",
        volume=VolumeRange(20, 30),
    ),
    bot3=Bot3Model(
        presence_rate=0.0327,  # 654/20000 total (bid+ask)
        side_bid_prob=321 / 654,  # 49.1%
        bid=Bot3BidModel(
            passive_offsets=(0,),
            passive_volume=VolumeRange(5, 10),
            passive_prob=1.0,  # emerald bot3 bids at FV
            aggressive_offsets=(),
            aggressive_volume=VolumeRange(0, 0),
        ),
        ask=Bot3AskModel(
            passive_offsets=(0,),
            passive_volume=VolumeRange(5, 10),
            passive_prob=1.0,  # emerald bot3 asks at FV
            aggressive_offsets=(),
            aggressive_volume=VolumeRange(0, 0),
        ),
    ),
    trades=TradeActivityModel(
        active_prob=399 / 20_000,  # 1.995%
        buy_prob=195 / 399,  # 48.87%
        buy_sizes=WeightedSizes({3: 32, 4: 30, 5: 34, 6: 36, 7: 29, 8: 34}),
        sell_sizes=WeightedSizes({3: 28, 4: 33, 5: 40, 6: 49, 7: 30, 8: 24}),
        second_trade_prob=0.0,
    ),
)

# Registry keyed by (product, round)
CALIBRATIONS: dict[tuple[str, str], ProductCalibration] = {
    ("TOMATOES", "round0"): TOMATOES_ROUND0,
    ("EMERALDS", "round0"): EMERALDS_ROUND0,
}


def get_calibration(product: str, round_id: str = "round0") -> ProductCalibration:
    """Look up calibration for a product and round.

    Raises KeyError if no calibration exists for the given combination.
    """
    return CALIBRATIONS[(product, round_id)]
