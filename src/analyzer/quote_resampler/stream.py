"""DataLoader wrapper that applies `resample_book` to every tick.

Swapping `engine.loader = ResamplingLoader(engine.loader, config)` is
sufficient to run the backtester end-to-end against a resampled stream
without any engine-side edits. market_trades, own_trades, observations,
listings, and timestamp are all passed through unchanged — only
`state.order_depths` per product is modified.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np

from src.analyzer.quote_resampler.resampler import ResamplerConfig, resample_book
from src.core.loader import DataLoader
from src.core.models_ext import FVMethod, TimestepData


@dataclass
class PerProductConfig:
    """Optional per-product override of ResamplerConfig."""
    overrides: dict[str, ResamplerConfig]
    default: ResamplerConfig

    def get(self, product: str) -> ResamplerConfig:
        return self.overrides.get(product, self.default)


class ResamplingLoader:
    """Wraps a DataLoader and mutates `order_depths` per tick."""

    def __init__(
        self,
        real_loader: DataLoader,
        config: ResamplerConfig | PerProductConfig,
    ) -> None:
        self._real = real_loader
        self._config = config

    # Mirror DataLoader's public surface used by BacktestEngine
    @property
    def data_dir(self):  # pragma: no cover
        return self._real.data_dir

    def available(self):  # pragma: no cover
        return self._real.available()

    def load(
        self,
        round_num: int,
        day: int,
        fv_method: FVMethod = FVMethod.MAX_VOLUME_WALL,
    ) -> list[TimestepData]:
        timesteps = self._real.load(round_num, day, fv_method)

        for tick_idx, td in enumerate(timesteps):
            for product, od in list(td.state.order_depths.items()):
                cfg = (
                    self._config.get(product)
                    if isinstance(self._config, PerProductConfig)
                    else self._config
                )
                # Derive a per-tick seed so different ticks don't draw
                # identical random numbers, while (base_seed, day, product)
                # remains deterministic across runs.
                tick_seed = _mix_seed(cfg.seed, day, product, tick_idx)
                tick_cfg = ResamplerConfig(f=cfg.f, alpha=cfg.alpha, seed=tick_seed)
                td.state.order_depths[product] = resample_book(od, tick_cfg)

        return timesteps

    def load_df(self, round_num: int, day: int):  # pragma: no cover
        return self._real.load_df(round_num, day)


def _mix_seed(base_seed: int, day: int, product: str, tick_idx: int) -> int:
    """Deterministic seed mix — stable across platforms.

    Uses numpy SeedSequence to combine the components so each
    (seed, day, product, tick) produces an independent substream.
    """
    key = (
        int(base_seed) & 0xFFFFFFFF,
        int(day) & 0xFFFFFFFF,
        int(zlib.crc32(product.encode("utf-8"))) & 0xFFFFFFFF,
        int(tick_idx) & 0xFFFFFFFF,
    )
    ss = np.random.SeedSequence(list(key))
    return int(ss.generate_state(1)[0])
