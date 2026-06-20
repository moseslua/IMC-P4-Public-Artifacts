# src/backtester/archive/

Dead-code fill models retained for reference only. Nothing here is wired into
the production engine. Production fill-model selection:

- `InterceptFill` — authoritative, Tier-1 100% post-queue-fix
- `AcceleratedFill` — pessimistic floor for ship-gate stress tests

See `src/backtester/fill_models.py` for active models.

## Archived models

### `prob_queue_fill.py` — `ProbQueueFill`, `PowerProbFunc`, `QueuePosition`

Probabilistic queue-position fill model. The engine places fresh orders each
timestep and the model resets its queue state inside `on_timestep` (see the
"Reset queues for this symbol — we place fresh orders each timestep" comment
in the archived file), so the multi-tick tracking machinery
(`PowerProbFunc`, `QueuePosition`, `self._prev_depths`) never actually
tracks across ticks. The model collapses to noisy single-tick estimates.
Reconciliation against portal runs picked `InterceptFill` over this model
definitively.

Preserved in case a future engine variant persists queue state across ticks.

### `legacy_fill.py` — `LegacyFill`

Wraps `src/backtester/matching.py::process_orders`, the
pre-fill-model-refactor matching engine. No production callers.

Note: `matching.py` itself is NOT archived. It still exports
`check_position_limits` for the `cancel_all` position-limit-rule toggle in
`src/backtester/reconcile/replay_runner.py`.
