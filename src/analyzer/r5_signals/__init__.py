"""R5 Signal Processing & RNN Research Pipeline.

Three-tier stratified analysis for Round 5 (50 products, 10 families):
  Tier 1 — PEBBLES, SNACKPACK: pure classical (basket identity, cointegration)
  Tier 2 — GALAXY_SOUNDS, UV_VISOR, OXYGEN_SHAKE: white noise classification
           + spectral + GARCH + contrarian
  Tier 3 — PANEL, ROBOT, SLEEP_POD, TRANSLATOR, MICROCHIP: baseline + contrarian

White noise classification supersedes spectral entropy as primary T2 triage:
  - IID_GAUSSIAN (35 products): pure market-making optimal
  - ACF_ARCH (5 products): contrarian signal + GARCH volatility forecasting
  - ARCH_ONLY (5 products): MM with vol-adapted quoting
  - ACF_ONLY (5 products): MM + small contrarian overlay

See local://PLAN.md for the full RALPLAN-approved research plan.
"""
