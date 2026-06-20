# `src/analyzer/events/` — OSMIUM event-detector library

Research tooling. No strategy-layer impact. See
`openspec/changes/osmium-event-atlas/` for motivation and design.

## Detector roster (13 classes)

| Class | Trigger | Direction |
|---|---|---|
| `daily_extreme_buy` | trade ≤ running-min mid for the day | +1 |
| `daily_extreme_sell` | trade ≥ running-max mid for the day | −1 |
| `near_extreme_buy` | trade within N ticks of running-min (default N=50) | +1 |
| `near_extreme_sell` | trade within N ticks of running-max | −1 |
| `size_quantile_top` | trade qty ≥ day's 90th percentile | inferred |
| `level_sweep` | trade consumes full L1 size at aggressed side | inferred |
| `volume_cluster` | ≥5 trades at the same integer price within 200 ticks | 0 |
| `anchor_contact` | trade when mid = 10 000 exactly | 0 |
| `inside_posting` | strict BBO improvement (no size threshold) | bid=+1, ask=−1 |
| `narrowing_burst` | wraps `book_events.detect_depth_narrowing` | bid=+1, ask=−1 |
| `signed_ofi_z` | trailing-100-tick L1 OFI z-score crosses ±2 AND trade matches direction | sign(OFI) |
| `quiet_to_jump` | ≥20 quiet (Δmid=0) ticks followed by |Δmid|≥2 | sign(jump) |
| `reversal_signature` | trade at t, followed within 50 ticks by mid moving ≥2σ opposite | trade's direction |

## Shared event schema

Every detector emits rows with these required columns:
`timestamp`, `round`, `day`, `symbol`, `detector`, `direction` (∈ {−1, 0, +1}),
`price`, `mid`, `meta_json`.

The forward-return harness (`forward_returns.annotate`) appends 24 columns:
`edge_h`, `base_rand_h`, `base_rand_std_h`, `base_local_h` for
`h ∈ {5, 10, 30, 100, 300, 1000}` (in ticks; 1 tick = 100 timestamp units).

## Output paths

- Per-day events: `data/events/ASH_COATED_OSMIUM/r{round}d{day}.parquet`
- Per-day atlas:  `reports/round-2/event-atlas/r{round}d{day}.html`
- Cross-day observations: `reports/round-2/event-atlas/observations.md`

## CLI

The original atlas drivers were archived with the sealed Round 2 research
scripts. They are kept for audit/history, but they are not part of the active
root script surface. If you need to reproduce the atlas workflow, consult the
Round 2 archive rather than expecting live root entrypoints here.

## Adding a new detector

1. Write the function in the most-thematically-appropriate module
   (`extremum.py`, `trades.py`, `microstructure.py`, `dynamics.py`) or a new
   one.
2. Decorate it with `@register("my_class_name")`. The `__init__.py`
   import chain will pick it up automatically.
3. Return a DataFrame conforming to the required-columns schema (use
   `common.emit_frame` to stamp per-day fields and dtype everything).
4. Add a color + marker symbol in `style.py`.
5. Re-run the archived detector driver to regenerate parquets.
