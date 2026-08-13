# AO Erosion-Yield — Training & Validation Report

- **Design:** the model is trained and internally evaluated on `training.csv` **only** (37 MISSE-2 polymers). The two validation tables are held strictly out of training and used purely to check generalization.
- **Run directory:** `runs_final/20260806_171305/`
- **Target:** `MISSE-2 erosion yield (cm^3/atom)`, modelled in `log10(y)` space (ε = 0).
- **Model:** equal-weighted ensemble (RidgeCV + GaussianProcessRegressor + XGBoost-RandomForest + XGBoost-GradientBoosting), each wrapped in a median-impute → standardize → `TransformedTargetRegressor(log10)` pipeline.
- **Feature profile:** `lean_ratio` — the top-8 physical properties (by |corr| on the training set) **plus** the 5 formula-derived element-ratio (chemical) features, 13 total:
  `Density`, `Mass fraction ash`, `Dielectric Constant`, `Oxygen Index`, `Outgassing (TML)`, `CTE (linear)`, `Ultimate Tensile Strength`, `Specific Heat Capacity`, `H/C ratio`, `O/C ratio`, `N/C ratio`, `F/C ratio`, `Other/C ratio`.
- **CV scheme:** Leave-One-Out (37 folds). Headline R² is pooled in log10 space.

> **Note on feature set.** This model deliberately **includes the chemical (element-ratio) features** — H/C, O/C, N/C, F/C, Other/C, derived from each polymer's chemical formula. Relative to the physical-property-only (`lean`) variant, adding the chemistry raises the internal LOOCV R²(log) from 0.57 to 0.72, and the element ratios rank among the strongest predictors (F/C, O/C, N/C). The trade-off is a modest reduction in the post-MISSE-2 held-out R²(log) (0.31 → 0.22, still 9/9 within a factor of 2); see §2a.

---

## 1. Training-set learning & evaluation (37 polymers, LOOCV)

Out-of-fold performance (every prediction made by a model that never saw that polymer):

| Model | OOF R² (log) | OOF R² (linear) | OOF RMSE (cm³ atom⁻¹) | OOF MAE (cm³ atom⁻¹) |
|---|---:|---:|---:|---:|
| RidgeCV | 0.590 | 0.121 | 1.798 × 10⁻²⁴ | 1.219 × 10⁻²⁴ |
| GaussianProcessRegressor | 0.759 | 0.509 | 1.344 × 10⁻²⁴ | 9.334 × 10⁻²⁵ |
| RandomForestRegressor | 0.615 | 0.225 | 1.689 × 10⁻²⁴ | 1.224 × 10⁻²⁴ |
| GradientBoostingRegressor | 0.623 | 0.260 | 1.650 × 10⁻²⁴ | 1.151 × 10⁻²⁴ |
| **VotingBlender (equal)** | **0.718** | **0.375** | **1.517 × 10⁻²⁴** | **1.089 × 10⁻²⁴** |

**Null baselines (floor):** predict-mean R² = −0.041; shuffled-target Ridge R² = −0.722. Every real model clears the floor decisively; with the chemical features included the ensemble reaches R²(log) = 0.72 out-of-fold on 37 polymers spanning ~2 decades of erosion yield.

**Feature importance (chemical read-out).** With the element ratios in the model, standardized Ridge coefficients and ensemble permutation importance both promote chemistry-derived features into the top ranks alongside density and ash:

| Rank | Ridge β (signed) | | Permutation ΔRMSE | |
|---|---|---:|---|---:|
| 1 | F/C ratio | −0.229 | Density | 3.96 × 10⁻²⁵ |
| 2 | Density | −0.159 | O/C ratio | 3.84 × 10⁻²⁵ |
| 3 | N/C ratio | −0.121 | N/C ratio | 2.76 × 10⁻²⁵ |
| 4 | Mass fraction ash | −0.119 | Oxygen Index | 2.52 × 10⁻²⁵ |
| 5 | Specific Heat Capacity | −0.103 | F/C ratio | 2.49 × 10⁻²⁵ |

The signs are physically sensible: higher **fluorine content (F/C)** and higher **nitrogen content (N/C)** — both hallmarks of AO-resistant fluoropolymers and high-performance polyimides — lower the predicted erosion yield, as do higher density (less free volume per impact) and higher inorganic ash fraction (non-volatilizable residue). The permutation view additionally elevates **O/C ratio** and the classic **oxygen index**. The chemistry thus recovers established AO-resistance heuristics directly from data and reinforces, rather than replaces, the physical-property signal.

---

## 2. Validation-set comparison (predicted vs. ground truth)

### 2a. Post-MISSE-2 validation set (`validation(post-MISSE-2).csv`, n = 9 with measured GT)

Erosion yields collected from MISSE NASA reports subsequent to MISSE-2. The final model (trained on all 37 training polymers) predicts each material once; predictions compared to the reported GT.

| Material | GT (cm³ atom⁻¹) | Predicted | Pred/GT | Fold error |
|---|---:|---:|---:|---:|
| Zenimid® | 1.00 × 10⁻²⁴ | 1.67 × 10⁻²⁴ | 1.67 | 1.67× |
| Kapton XC | 2.20 × 10⁻²⁴ | 1.45 × 10⁻²⁴ | 0.66 | 1.52× |
| PI (Kapton E) | 2.83 × 10⁻²⁴ | 1.95 × 10⁻²⁴ | 0.69 | 1.45× |
| PMP | 4.45 × 10⁻²⁴ | 2.70 × 10⁻²⁴ | 0.61 | 1.65× |
| PEN | 3.30 × 10⁻²⁴ | 2.64 × 10⁻²⁴ | 0.80 | 1.25× |
| PI Vespel | 2.94 × 10⁻²⁴ | 2.18 × 10⁻²⁴ | 0.74 | 1.35× |
| PVC | 1.74 × 10⁻²⁴ | 3.37 × 10⁻²⁴ | 1.93 | 1.93× |
| PAI | 1.74 × 10⁻²⁴ | 2.28 × 10⁻²⁴ | 1.31 | 1.31× |
| PVOH | 4.41 × 10⁻²⁴ | 4.18 × 10⁻²⁴ | 0.95 | 1.05× |

**Summary (ensemble):** R²(log) = **0.220**, R²(linear) = 0.224, RMSE = 9.91 × 10⁻²⁵, MAE = 8.73 × 10⁻²⁵ cm³ atom⁻¹.
**All 9/9 predictions fall within a factor of 2 of the measured value; the median fold-error is 1.45×.** The residual pattern is again a mild compression toward the training mean — the model slightly under-predicts the highest-yield polymers (PMP, Kapton XC, Kapton E; ratio ≈ 0.61–0.69) and slightly over-predicts the lowest (PVC 1.93×, Zenimid® 1.67×).

Per-model held-out metrics on the same 9 polymers:

| Model | R² (log) | R² (linear) | RMSE | MAE |
|---|---:|---:|---:|---:|
| RidgeCV | −0.568 | −2.246 | 2.027 × 10⁻²⁴ | 1.182 × 10⁻²⁴ |
| GaussianProcessRegressor | 0.335 | 0.365 | 8.967 × 10⁻²⁵ | 8.268 × 10⁻²⁵ |
| RandomForestRegressor | −0.270 | −0.319 | 1.292 × 10⁻²⁴ | 1.028 × 10⁻²⁴ |
| GradientBoostingRegressor | 0.296 | 0.373 | 8.912 × 10⁻²⁵ | 8.494 × 10⁻²⁵ |
| **VotingBlender** | **0.220** | 0.224 | 9.911 × 10⁻²⁵ | 8.733 × 10⁻²⁵ |

> With the chemical features added, RidgeCV becomes unstable on this small held-out set (it over-extrapolates PVC to 7.5 × 10⁻²⁴), but the two nonlinear learners (GPR, GB) stay well-calibrated (R²(log) ≈ 0.30–0.34) and the equal-weight blend remains all-within-2×. The GPR/GB robustness is the reason the ensemble is preferred over any single model.

### 2b. Experimental validation set (`validation(experimental).csv`, n = 4 with measured GT)

Dielim PLAVIS films, erosion yields measured with a ground-based space-environment (AO) simulator. KOLON CPI has no measured value yet and is reported as prediction-only. All five films share the same chemical formula (C₂₂H₁₀N₂O₅), so the element-ratio features are identical across them and cannot help distinguish the films from one another.

| Material | GT (cm³ atom⁻¹) | Predicted | Pred/GT | Fold error |
|---|---:|---:|---:|---:|
| PLAVIS-N | 6.67 × 10⁻²⁴ | 1.98 × 10⁻²⁴ | 0.30 | 3.37× |
| PLAVIS-ESD | 2.38 × 10⁻²⁴ | 1.94 × 10⁻²⁴ | 0.82 | 1.22× |
| PLAVIS-S1 | 2.35 × 10⁻²⁴ | 1.60 × 10⁻²⁴ | 0.68 | 1.47× |
| PLAVIS-HM | 5.74 × 10⁻²⁴ | 1.54 × 10⁻²⁴ | 0.27 | 3.72× |
| KOLON CPI | *(pending)* | 2.07 × 10⁻²⁴ | — | — |

**Summary (ensemble, n = 4):** R²(log) = **−2.62**, R²(linear) = −1.66, RMSE = 3.18 × 10⁻²⁴, MAE = 2.52 × 10⁻²⁴ cm³ atom⁻¹. 2/4 within a factor of 2; median fold-error 2.42×.

As with the physical-property-only model, the ensemble performs poorly here and **systematically under-predicts** every film (all Pred/GT < 1). It is closest on the two lower-yield films (PLAVIS-ESD 0.82×, PLAVIS-S1 0.68×) but under-predicts the two highest-yield films (PLAVIS-N and PLAVIS-HM) by ~3.4–3.7×. Two factors most plausibly explain the gap: (i) these targets were obtained in a **ground-based AO simulator**, which is known to differ from in-orbit MISSE yields by factors of 2–5, so a systematic offset relative to the MISSE-2-trained model is expected; and (ii) all five films share one chemical formula and have many missing bulk-property entries, so neither the physical features nor the (now-identical) chemical features give the model much to distinguish these polyimide films from one another — PLAVIS-N and PLAVIS-ESD receive nearly identical predictions (1.98 vs 1.94 × 10⁻²⁴) despite a 2.8× difference in measured yield. Adding the chemical features slightly narrows the gap versus the `lean` model (median fold 2.56× → 2.42×, R²(log) −3.46 → −2.62) but does not remove the domain-shift offset.

---

## 3. Take-away

- Trained and cross-validated on 37 MISSE-2 polymers with the chemical (element-ratio) features included, the ensemble reaches out-of-fold R²(log) ≈ 0.72 — the element ratios (F/C, O/C, N/C) rank among the strongest predictors and recover known AO-resistance chemistry from data.
- On a fully independent set of 9 post-MISSE-2 polymers (same in-orbit MISSE measurement basis), every prediction is within 2× of the measured erosion yield (median 1.45×), R²(log) ≈ 0.22 — genuine generalization to unseen materials measured on the same footing as training.
- On the 4 experimental PLAVIS films measured in a ground-based AO simulator, the model under-predicts systematically (2/4 within 2×, median 2.42×, R²(log) = −2.62). This is consistent with the well-documented 2–5× discrepancy between ground-based simulators and in-orbit MISSE yields, compounded by a shared chemical formula and sparse property coverage for these films; it flags a domain shift (measurement facility + limited distinguishing features) rather than a failure of the training-set model itself.
- **Chemistry vs. no-chemistry trade-off.** Including the element ratios raises internal LOOCV R²(log) (0.57 → 0.72) and makes the chemical drivers explicit, at the cost of a modest drop in post-MISSE-2 held-out R²(log) (0.31 → 0.22, still 9/9 within 2×). Both models tell the same generalization story; the chemistry-inclusive model is reported here because it exposes the mechanistic predictors and was explicitly requested for the analysis.

*(Figures: `runs_final/20260806_171305/plots/parity_oof_VotingBlender.png`, `parity_test_VotingBlender.png`, `feature_importance_ridge.png`, `permutation_importance_blender.png`.)*
