# Built Tools

Tooling used around the strategy workflow:

- `scripts/` - analysis, variant generation, portal replay, report, and
  comparison utilities.
- `tools/auto_submitter/` - portal submission orchestration helpers.

The private workspace's generated `backtests/` outputs are not included. Tools
that need portal downloads or generated run directories expect those artifacts
to be supplied locally.
