# Backtest Engine

This folder is a curated view of the general Prosperity backtester.

Primary implementation:

- `../src/core/` - data models, loader, and fair-value helpers.
- `../src/backtester/` - engine, matching, fill models, event log, and portal
  reconcile tools.
- `../src/persistence.py` and `../src/cli.py` - persistence and command-line
  entry points.

Included mirror:

- `src_core/` - direct copy of `src/core/`
- `src_backtester/` - direct copy of `src/backtester/`
- `tests_core/` and `tests_backtester/` - direct copies of the focused tests.

Use the importable package paths for execution:

```bash
pytest tests/core tests/backtester -q
python -m src.cli --help
```
