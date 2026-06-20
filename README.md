# IMC-P4-Public-Artifacts

Public artifact bundle for the IMC Prosperity 4 research codebase. This export
separates the option research harness, the general backtest engine, built tools,
and final submitted strategy files into browsable folders while keeping the
`src/` package layout intact so imports and tests still work.

## Layout

- `final_submitted_strategies/` - final and near-final uploadable strategy
  files. Each file exposes an IMC-compatible `Trader` class.
- `options_backtest_engine/` - curated copy of the options research/backtest
  modules and their tests.
- `backtest_engine/` - curated copy of the core data models, matching/fill
  engine, portal reconcile code, and their tests.
- `built_tools/` - CLI scripts and portal/variant tooling used to build,
  compare, and inspect strategies.
- `src/` - importable Python package used by tests and scripts.
- `strategies/` - importable strategy package mirroring the public final
  strategy files.
- `tests/` - runnable pytest suite for the included surfaces.
- `ROUND_3/`, `ROUND_5/`, and `data/` - compact public data artifacts and
  processed Round 5 summaries used by the included tools.
- `vendor/visualizer/` - vendored visualizer source/build without dependency
  caches.

## Setup

Python 3.12+ is expected.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Verification

Fast smoke checks:

```bash
pytest tests/options tests/backtester tests/core tests/tools tests/strategy -q
python -m src.options.historical_backtester --data-dir ROUND_3 --strategy intrinsic-link
```

Some historical integration tests skip automatically when older Round 1/2 raw
data is not present. The massive generated `backtests/` tree from the private
workspace is intentionally omitted.

## Notes

- No Git history from the private working repository is included.
- Generated caches, virtual environments, `node_modules`, and large local
  backtest outputs are omitted.
- The top-level grouped folders are for navigation; use the `src/` and
  `strategies/` packages for imports.
