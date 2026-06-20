# R5 Structural Report
Generated: 2026-04-29T21:11:20.321557

## Tier Assignments
| Family | Initial | Final | Reason |
|--------|---------|-------|--------|
| GALAXY_SOUNDS | T2 | T2 | — |
| MICROCHIP | T3 | T3 | — |
| OXYGEN_SHAKE | T2 | T2 | — |
| PANEL | T3 | T3 | — |
| PEBBLES | T1 | T1 | — |
| ROBOT | T3 | T3 | — |
| SLEEP_POD | T3 | T3 | — |
| SNACKPACK | T1 | T1 | — |
| TRANSLATOR | T3 | T3 | — |
| UV_VISOR | T2 | T2 | — |

## PEBBLES Basket Identity
Residual mean: -0.0604
Residual std:  2.7985
Hurst exponent: 0.5286
Basket intact: True
ADF classification: ideal
  N=500: p=0.000000
  N=1000: p=0.000000
  N=2000: p=0.000000
  N=5000: p=0.000000
  N=10000: p=0.000000

## SNACKPACK Correlations
Drift flags: 0

## ANOVA (between-product variance)
  GALAXY_SOUNDS: max_abs_corr=0.013, between_var_pct=0.00%
  MICROCHIP: max_abs_corr=0.013, between_var_pct=0.01%
  OXYGEN_SHAKE: max_abs_corr=0.013, between_var_pct=0.00%
  PANEL: max_abs_corr=0.011, between_var_pct=0.00%
  PEBBLES: max_abs_corr=0.506, between_var_pct=0.00%
  ROBOT: max_abs_corr=0.014, between_var_pct=0.00%
  SLEEP_POD: max_abs_corr=0.009, between_var_pct=0.00%
  SNACKPACK: max_abs_corr=0.923, between_var_pct=0.00%
  TRANSLATOR: max_abs_corr=0.018, between_var_pct=0.00%
  UV_VISOR: max_abs_corr=0.020, between_var_pct=0.00%

## Trade Sparsity
  GALAXY_SOUNDS: 0.0711
  MICROCHIP: 0.0559
  OXYGEN_SHAKE: 0.0711
  PANEL: 0.0711
  PEBBLES: 0.0626
  ROBOT: 0.0711
  SLEEP_POD: 0.0711
  SNACKPACK: 0.0711
  TRANSLATOR: 0.0711
  UV_VISOR: 0.0711

## Same-data Limitation
The structural priors for tier assignment and all validation data (backtests, parameter estimates, RNN train/val/test) are derived from the same 3 days of R5 data. True out-of-sample validation requires a different day or a different round's data. Live trading performance may diverge from backtest results.