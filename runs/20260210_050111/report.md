# Regression Experiment Report

## Baseline

| Model | RMSE | MAE | R2 | RMSE std |
|---|---:|---:|---:|---:|
| Lasso | 1.9062e-24 | 1.5454e-24 | -0.4861 | 5.3325e-25 |
| ElasticNet | 1.9062e-24 | 1.5454e-24 | -0.4861 | 5.3325e-25 |
| GradientBoostingRegressor | 1.9062e-24 | 1.5454e-24 | -0.4861 | 5.3325e-25 |
| RandomForestRegressor | 1.9159e-24 | 1.5482e-24 | -0.4996 | 5.3055e-25 |
| Ridge | 3.7041e-24 | 2.5939e-24 | -22.9326 | 4.2828e-24 |
| LinearRegression | 9.8406e-24 | 5.8372e-24 | -244.8480 | 1.4839e-23 |

## Tuning (Top-2 by baseline RMSE)

| Model | Params | RMSE (before) | RMSE (after) | Improvement |
|---|---|---:|---:|---:|
| Lasso | `{'alpha': 0.01}` | 1.9062e-24 | 1.9062e-24 | 0.0000e+00 |
| ElasticNet | `{'alpha': 0.01, 'l1_ratio': 0.8}` | 1.9062e-24 | 1.9062e-24 | 0.0000e+00 |

## Stability Notes

- LinearRegression: high fold variance detected (std/mean=1.51); constrained tree depth/regularization used in defaults.
- Ridge: high fold variance detected (std/mean=1.16); constrained tree depth/regularization used in defaults.
