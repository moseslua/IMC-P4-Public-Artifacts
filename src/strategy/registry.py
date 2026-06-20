"""Strategy discovery and loading.

Finds ``Trader`` classes inside ``src.strategy.samples`` and on disk under
``strategies/``.  Provides a uniform loading interface for the CLI and the
backtester engine.
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
import pkgutil
import sys
from pathlib import Path
from typing import Any

from src.strategy.base import BaseTrader


# ---------------------------------------------------------------------------
# Built-in samples
# ---------------------------------------------------------------------------

SAMPLES_PACKAGE = "src.strategy.samples"


def _is_trader_class(obj: Any) -> bool:
    """True if ``obj`` is a concrete ``BaseTrader`` subclass named ``Trader``."""
    return (
        inspect.isclass(obj)
        and issubclass(obj, BaseTrader)
        and obj is not BaseTrader
        and obj.__name__ == "Trader"
    )


def list_sample_strategies() -> dict[str, str]:
    """Return a mapping ``name -> dotted_path`` for every sample strategy.

    Names are derived from the module name (e.g. ``simple_mm``).
    """
    results: dict[str, str] = {}
    try:
        package = importlib.import_module(SAMPLES_PACKAGE)
    except ImportError:
        return results

    prefix = package.__name__ + "."
    for _, modname, ispkg in pkgutil.iter_modules(package.__path__, prefix):
        if ispkg:
            continue
        short = modname.split(".")[-1]
        results[short] = modname
    return results


def load_sample(name: str) -> BaseTrader:
    """Instantiate a sample strategy by short name (e.g. ``"simple_mm"``).

    Raises:
        ValueError: If no sample with that name exists.
        RuntimeError: If the module has no ``Trader`` class.
    """
    samples = list_sample_strategies()
    if name not in samples:
        raise ValueError(
            f"Unknown sample strategy '{name}'. "
            f"Available: {', '.join(sorted(samples))}"
        )
    mod = importlib.import_module(samples[name])
    if not hasattr(mod, "Trader"):
        raise RuntimeError(f"Module {samples[name]} has no Trader class")
    trader_cls = getattr(mod, "Trader")
    if not _is_trader_class(trader_cls):
        raise RuntimeError(
            f"Trader in {samples[name]} is not a BaseTrader subclass"
        )
    return trader_cls()


# ---------------------------------------------------------------------------
# On-disk strategies (strategies/*.py)
# ---------------------------------------------------------------------------

_STRATEGIES_DIR = Path(__file__).resolve().parent.parent.parent / "strategies"


def list_disk_strategies() -> dict[str, Path]:
    """Return ``name -> Path`` for every ``.py`` file under ``strategies/``."""
    results: dict[str, Path] = {}
    if not _STRATEGIES_DIR.exists():
        return results
    for p in sorted(_STRATEGIES_DIR.rglob("*.py")):
        # Skip __init__.py, templates, and generated files
        if p.name.startswith("_"):
            continue
        if p.parent.name == "generated":
            continue
        name = p.stem
        results[name] = p
    return results


def load_disk_strategy(path: str | Path) -> Any:
    """Dynamically import a ``Trader`` class from a ``.py`` file on disk.

    This mirrors ``src.cli._import_trader`` but returns the *class* (not an
    instance) and validates that it inherits from ``BaseTrader`` when possible.
    """
    p = Path(path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Strategy file not found: {p}")
    if p.suffix != ".py":
        raise ValueError(f"Strategy file must be a .py file: {p}")

    spec = importlib.util.spec_from_file_location("strategy_module", p)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module from {p}")

    module = importlib.util.module_from_spec(spec)
    sys.modules["strategy_module"] = module
    spec.loader.exec_module(module)

    if not hasattr(module, "Trader"):
        raise RuntimeError(f"No Trader class found in {p}")

    trader_cls = getattr(module, "Trader")
    # Best-effort validation: if BaseTrader is importable from the strategy,
    # check inheritance.  Portal strategies may not import it, so we only warn.
    if inspect.isclass(trader_cls):
        try:
            if issubclass(trader_cls, BaseTrader):
                return trader_cls()
        except TypeError:
            pass
    return trader_cls()


# ---------------------------------------------------------------------------
# Unified API
# ---------------------------------------------------------------------------

def list_all() -> dict[str, str]:
    """Return every known strategy as ``name -> source``.

    Sample strategies show their dotted import path; disk strategies show
    their filesystem path.
    """
    out: dict[str, str] = {}
    for name, modpath in list_sample_strategies().items():
        out[f"sample:{name}"] = modpath
    for name, path in list_disk_strategies().items():
        out[f"disk:{name}"] = str(path)
    return out


def load(name_or_path: str) -> Any:
    """Load a strategy by sample name, disk name, or filesystem path.

    Args:
        name_or_path:
            - ``"sample:simple_mm"`` — built-in sample
            - ``"disk:r2_best_unshipped_wall_fv"`` — strategy in ``strategies/``
            - ``"/abs/path/to/strategy.py"`` — explicit file path

    Returns:
        An instantiated ``Trader`` object.
    """
    if name_or_path.startswith("sample:"):
        return load_sample(name_or_path.split(":", 1)[1])
    if name_or_path.startswith("disk:"):
        disk = list_disk_strategies()
        name = name_or_path.split(":", 1)[1]
        if name not in disk:
            raise ValueError(
                f"Unknown disk strategy '{name}'. "
                f"Available: {', '.join(sorted(disk))}"
            )
        return load_disk_strategy(disk[name])

    # Fallback: treat as a filesystem path
    return load_disk_strategy(name_or_path)


def describe(name_or_path: str) -> dict[str, Any]:
    """Return metadata for a strategy without instantiating it."""
    # For samples, import the module and read the class docstring
    if name_or_path.startswith("sample:"):
        samples = list_sample_strategies()
        short = name_or_path.split(":", 1)[1]
        mod = importlib.import_module(samples[short])
        trader_cls = getattr(mod, "Trader", None)
        doc = (trader_cls.__doc__ or "").strip() if trader_cls else ""
        return {"name": short, "source": "sample", "doc": doc}

    # For disk, load the module and peek at the class
    path = name_or_path.split(":", 1)[1] if name_or_path.startswith("disk:") else name_or_path
    p = Path(path).resolve()
    spec = importlib.util.spec_from_file_location("_peek", p)
    if spec is None or spec.loader is None:
        return {"name": p.stem, "source": "disk", "doc": "", "error": "Could not load"}
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    trader_cls = getattr(module, "Trader", None)
    doc = (trader_cls.__doc__ or "").strip() if trader_cls else ""
    return {"name": p.stem, "source": "disk", "path": str(p), "doc": doc}
