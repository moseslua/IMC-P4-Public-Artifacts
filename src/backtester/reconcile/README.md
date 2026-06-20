# Portal Replay Reconciliation

Forced-replay harness: parse a Prosperity portal download, feed its own
submitted orders through our Python fill model, and diff the results
against the portal's ground-truth `tradeHistory` + `activitiesLog`.

No strategy code runs during replay — the matcher is the only variable.

## The 5-tier gate

| Tier | What it checks | Interpretation |
| ---: | --- | --- |
| 1 | Per-tick fill set (multiset of (product, price, side, qty)) | **The** fill-model fidelity metric |
| 2 | Per-tick position after the tick | Derived from Tier 1; bookkeeping sanity |
| 3 | Per-tick cash delta (integer-exact) | Derived from Tier 1; $ equivalent |
| 4 | Portal-equivalent mid-price rule | Should be 100% — bug if not |
| 5 | PnL = cash + pos·mid vs `gt_pnl` | **Diagnostic only** — portal uses a different mark formula; routinely fails without indicating a matcher bug |

Per-tick diff records carry the fill-set symmetric difference so you can
tell whether we `replay_only` (over-filled) or `gt_only` (under-filled).

## State modes

- **oracle** (default): reset position to portal's `position_before` at the
  start of each tick. Each tick's Tier 1/2 is independent — diagnostic
  mode for picking a fill model.
- **accumulate**: our own fills feed the next tick's starting position.
  Answers "would our engine reproduce the whole run end-to-end?" — any
  Tier-1 miss drifts all downstream ticks.

## Position-limit rules

Toggle between:
- **`keep_one_side`** (`fill_models._check_limits` behavior): only the
  breaching side is cancelled.
- **`cancel_all`** (`matching.check_position_limits`, wiki §6.2 literal):
  all orders for the product are cancelled on any breach.

## CLI

```bash
# Smoke a single log
python scripts/reconcile_portal_run.py performance/287517/287517.log

# A/B both fill models
python scripts/reconcile_portal_run.py performance/287517/287517.log --all-models

# Full validation set (287517, 282720, 288091), both models, both rules
python scripts/reconcile_portal_run.py --validation-set --all-models --both-limit-rules
```

## Artifacts

Per run under `reports/verification/<sub_id>/` (or
`reports/verification/<sub_id>/<model>__<rule>/` in multi-config mode):

- `summary.md` — Tier 1–5 match rates, fill-divergence classification,
  cumulative cash drift, first 20 divergent ticks.
- `tick_diffs.csv` — one row per (timestamp, product) for pandas/Excel.
- `tick_diffs.jsonl` — one line per row, includes the full fill-set
  symmetric difference; suitable for Plotly/Dash ingest.

Cross-run scorecard at `reports/verification/backtest-engine-report.md`:
aggregate Tier rates, fill-count ratio, cumulative cash drift, and a
verdict section recommending a fill model + position-limit rule.

## Known parser subtleties

1. `lambdaLog` stores `market_trades` sticky per symbol (the same trade
   gets re-emitted at every subsequent tick until a new one arrives).
   We ignore `state[5]` and reconstruct per-tick market flow from
   `tradeHistory` instead.
2. SUBMISSION-involving trades in `tradeHistory` are re-emitted as
   synthetic "BOT_AGGRESSOR" market trades so `InterceptFill` can
   reproduce passive fills that the portal matched for us.
3. `activitiesLog.mid_price` uses the existing side on one-sided books;
   we mirror that rule via `mid_rules.portal_mid`.
4. Portal prices are floats (`13007.0`); we coerce to int and reject
   non-integral values at parse time.
