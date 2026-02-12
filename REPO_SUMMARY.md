# ML Experiment Pipeline Summary

## Dataset inputs and target
- Baseline dataset: `properties_database_STAR_MISSE2_Filtered.csv`.
- Alternate dataset: `properties_database_STAR_MISSE2_Filtered_x.csv`.
- Default target column: `MISSE-2 erosion yield (cm^3/atom)`.
- Features are selected automatically from CSV columns by detecting numeric-like columns (>=90% of non-empty values convertible to float), excluding the target column.
- Rows with missing target are dropped; missing feature values are retained as NaN and later imputed.

## Preprocessing
- Per-fold pipeline inside each estimator:
  1. `SimpleImputer(strategy="median")` for missing feature values.
  2. `StandardScaler()` on features.
  3. Regressor model.
- Target transform is always wrapped via `TransformedTargetRegressor` using `log10(y + eps)`:
  - `eps = 0` if all targets are positive.
  - Otherwise eps is chosen so all transformed values are valid.
  - Predictions are inverse-transformed before metric computation.
- Optional univariate feature selection: choose top-k features by absolute correlation with training-fold target.

## Train/validation strategy
- Outer validation uses `KFold(n_splits=5, shuffle=True, random_state=seed)` by default.
- Seed default is `42`; model seeds vary by fold (`seed + fold_id`).
- All evaluation reported as out-of-fold metrics aggregated across folds.

## Models and hyperparameters
- Baseline model registry:
  - `RidgeCV` (`alphas=logspace(1e-6,1e6)`, internal `cv=5`).
  - `LassoCV` (`alphas=logspace(1e-8,1e2)`, internal `cv=5`, `max_iter=20000`).
  - `RandomForestRegressor`.
  - `GradientBoostingRegressor`.
- Tuning strategy:
  - Rank baseline models by mean CV RMSE.
  - Tune only top-2 models.
  - Sample 12 random configs from hard-coded search grids per model (plus baseline params), evaluate with the same outer CV, keep best RMSE config.

## Evaluation and reporting
- Metrics per fold and aggregate:
  - MAE
  - RMSE
  - R²
- Report artifacts include:
  - `metrics.json`
  - `oof_predictions.csv`
  - `feature_summary.json`
  - `report.md`
  - plots in `plots/`:
    - `leaderboard_rmse.png`
    - `fold_variance.png`
    - `parity_best_model.png`
    - `residuals_best_model.png`
- Multi-dataset run writes `comparison.md` at run root summarizing winners and deltas.

## Output locations
- Runs are written under `runs/<timestamp>/`.
- Subfolders for datasets in two-dataset mode:
  - `runs/<timestamp>/baseline/`
  - `runs/<timestamp>/x/`

## Reliability improvements (small-data focused)
1. Replace plain KFold with **RepeatedKFold** or repeated CV over multiple seeds and report confidence intervals (reduces split luck sensitivity).
2. Use **nested CV** for model/parameter selection to avoid optimistic bias from tuning on the same folds used for final scoring.
3. Add a simple **holdout sanity check** (e.g., 80/20 once, seed-logged) in addition to CV to detect leakage/overfit mismatch.
4. Add **uncertainty reporting** (bootstrap CI for RMSE/MAE and fold-wise distribution plots) in `report.md`.
5. Add **null/permutation baseline checks** (predict-mean and shuffled-target score) to verify that model performance exceeds trivial/accidental signal.
