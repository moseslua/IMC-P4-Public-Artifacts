"""MAF quote resampler — inflate an order book to simulate +f market access.

Used to estimate V, the value of winning the R2 Market Access Fee auction,
by replaying a candidate strategy through a synthesised book whose per-side
volume is (1 + f) * input with the extra volume split between level
thickening and new inside-spread price ticks (see design.md).
"""

from src.analyzer.quote_resampler.fit import fit_from_csv
from src.analyzer.quote_resampler.resampler import (
    ResamplerConfig,
    resample_book,
)
from src.analyzer.quote_resampler.stream import ResamplingLoader

__all__ = [
    "ResamplerConfig",
    "ResamplingLoader",
    "fit_from_csv",
    "resample_book",
]
