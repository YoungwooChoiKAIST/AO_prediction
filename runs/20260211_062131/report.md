# Iteration Report — Cycle 1 (20260211_062131)

## What changed (diff summary)
- Reduced default model complexity for tree ensembles:
  - RandomForest: `n_estimators` 60→40, `max_depth` 4→3, `min_samples_split` 3→5.
  - GradientBoosting: `n_estimators` 100→80, `learning_rate` 0.05→0.03, `max_depth` 2→1.
- Increased linear-model regularization defaults and search ranges:
  - Ridge default `alpha` 0.2→0.5 and search shifted to higher values.
  - Lasso default `alpha` 0.01→0.02 and search shifted up.
  - ElasticNet default `alpha/l1_ratio` 0.02/0.4→0.05/0.7 and search shifted to higher `alpha` and `l1_ratio`.

## Why it changed (hypothesis)
Previous best CV RMSE had plateaued. Per iteration policy (<1% improvement), this cycle prioritizes robustness by reducing capacity in tree models and increasing regularization in linear models, aiming for lower fold variance and less overfitting.

## Metrics (before vs after)
| Metric | Previous best run (20260210_050111) | This run (20260211_062131) | Delta |
|---|---:|---:|---:|
| Best CV RMSE | 1.9061567118e-24 | 1.9061567118e-24 | 0.00% |
| Best model | Lasso (baseline) | Lasso (baseline) | unchanged |
| High-variance folds (std/mean > 0.5) | LinearRegression, Ridge | LinearRegression, Ridge | unchanged |

## Fold-variance note
- Variance is still high for LinearRegression and Ridge (std/mean > 0.5), so simpler/regularized defaults remain preferred.

## Next suggested experiment
- Add explicit feature selection (SelectKBest-style) and compare against full-feature training while keeping regularized defaults.
