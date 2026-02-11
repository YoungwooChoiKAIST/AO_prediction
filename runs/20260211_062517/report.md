# Iteration Report — Cycle 2 (20260211_062517)

## What changed (diff summary)
- Added optional correlation-based SelectKBest-style feature selection into CV and final model training.
- Added `--feature_select_k` argument and ran with `feature_select_k=12`.
- Persisted selected feature indices/names with serialized models.
- Feature summary is now generated on selected features when feature selection is enabled.

## Why it changed (hypothesis)
After another <1% RMSE gain in cycle 1, policy calls for robustness and feature selection comparison. The hypothesis was that reducing noise/collinearity via top-k correlation features would stabilize folds and potentially improve RMSE.

## Metrics (before vs after)
| Metric | Previous best run (20260211_062131) | This run (20260211_062517) | Delta |
|---|---:|---:|---:|
| Best CV RMSE | 1.9061567118e-24 | 1.9061567118e-24 | 0.00% |
| Best model | Lasso (baseline) | Lasso (baseline) | unchanged |
| LinearRegression RMSE std/mean | 1.51 | 0.68 | improved stability |
| Ridge RMSE std/mean | 1.00 | 0.67 | improved stability |

## Fold-variance note
- Fold-to-fold variance reduced substantially for LinearRegression and Ridge with feature selection, but best RMSE did not improve.

## Next suggested experiment
- Stop early per policy (2 consecutive no-improvement cycles).
- If continuing later, evaluate stronger Lasso-based feature selection thresholds and/or repeated CV with different seeds to verify whether the performance plateau is data-limited.
