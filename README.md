# AO prediction from bulk polymer properties

Code, trained model and numerical results supporting **Data-driven prediction of atomic-oxygen erosion yield in polymers from bulk physical properties**.

The model estimates atomic-oxygen (AO) erosion yield in cm³ atom⁻¹ using 14 descriptors: nine bulk properties and five elemental ratios. It is a screening framework; the external comparisons do not establish consistent superiority over constant baselines or transfer to unseen polymer families.

## Which results should I use?

**Use `flux_update_261116/` for the current ground-exposure comparison.** The adopted facility flux was corrected from 1.42 × 10¹⁵ to **1.32 × 10¹⁵ atoms cm⁻² s⁻¹**. For a four-hour exposure, the adopted fluence is **1.9008 × 10¹⁹ atoms cm⁻²**.

Flux is not a model descriptor. This correction changes experimental reference yields and comparison metrics, **not the saved model or its predictions**.

| Evaluation | R²(log) | Within a factor of two | Interpretation |
|---|---:|---:|---|
| Frozen ensemble, training OOF | 0.753 | 30/37 | Conditional on training-table-level ensemble selection |
| Additional nested LOOCV audit | 0.747 | 30/37 | Selection performed within each outer training set |
| External orbital comparison | 0.093 | 9/9 | Nine scored samples; PVC excluded |
| PLAVIS, corrected ground reference | −6.947 | 4/4 | Provisional calibration-based comparison |
| PLAVIS + MS, corrected ground reference | −0.232 | 5/5 | Includes the conditional MS rescaling described below |

The corrected MS reference yield is 9.488181818… × 10⁻²⁵ cm³ atom⁻¹; the ensemble prediction is 1.750368486… × 10⁻²⁴, giving a fold-error of **1.844788…**.

The original ground labels in `ml_code(updated)/validation(experimental).csv` and ground metrics in `results/current_input_metrics.json` are retained as **pre-correction records**. They should not be mixed with the corrected reference yields. `results/experimental_predictions_OI41.csv` contains model predictions, which remain unchanged.

## Repository contents

| Path | Contents |
|---|---|
| `ml_code(updated)/training.csv` | 37 MISSE-2 training polymers |
| `ml_code(updated)/validation(post-MISSE-2).csv` | External orbital descriptor records; nine samples scored |
| `ml_code(updated)/scripts/` | Training/evaluation and saved-model inference |
| `ml_code(updated)/src/` | Supporting Python modules |
| `trained_model(updated)/VotingBlender.pkl` | Frozen ensemble and base estimators |
| `trained_model(updated)/model_metadata.json` | Feature order, model settings, weights and software versions |
| `results/` | Frozen-model OOF predictions, orbital predictions, NASA matched-material comparison and earlier ground results |
| `nested_audit.py` | Additional outer leave-one-out evaluation |
| `nested_results/` | Protocol, 37 fold records, per-sample outer predictions and metrics |
| `flux_update_261116/` | Corrected ground reference data, unchanged model predictions and recomputed comparison metrics |
| `manifest.json` | Original reproducibility-package manifest, including the frozen model SHA-256 |
| `panels/` | Earlier exported panels; these are not automatically updated by the flux correction |

### Current ground-comparison files

- `validation_experimental_flux132.csv`: unchanged descriptors with corrected evaluation labels.
- `predictions_rechecked.csv`: saved-model inference using that input file.
- `ground_comparison_flux132.csv`: reference yields, base-model/ensemble/constant-baseline predictions, prediction-to-measurement ratios and fold-errors.
- `metrics_flux132.json`: group metrics, baseline values, witness-calibration check and source hashes.
- `calculation_record.py`: provenance of the correction calculation. This is a local calculation record with author-machine paths and additional local dependencies, not a portable entry point. Use the supplied CSV/JSON results for this calculation.

## Environment

Use **Python 3.11** and the pinned dependencies to load the saved estimators. The recorded model environment uses scikit-learn 1.5.1 and XGBoost 2.1.4; serialized estimators are not guaranteed to work across library versions.

From the repository root:

```sh
python -m pip install -r "ml_code(updated)/requirements.txt"
```

On Windows PowerShell, set UTF-8 console output before running the scripts:

```powershell
$env:PYTHONIOENCODING = "utf-8"
```

## Reproduce current experimental predictions

From the repository root:

```sh
python "ml_code(updated)/scripts/predict.py" --input "flux_update_261116/validation_experimental_flux132.csv" --model "trained_model(updated)/VotingBlender.pkl" --output "reproduced_experimental_predictions.csv"
```

This writes a new output file and uses the frozen model without retraining. Compare its prediction columns with `flux_update_261116/predictions_rechecked.csv`.

To reproduce orbital predictions:

```sh
python "ml_code(updated)/scripts/predict.py" --input "ml_code(updated)/validation(post-MISSE-2).csv" --model "trained_model(updated)/VotingBlender.pkl" --output "reproduced_orbital_predictions.csv"
```

The orbital input contains ten records. PVC can receive a prediction but is excluded from the nine-sample evaluation because its reported yield is a lower bound.

The saved model uses equal weights of 0.25 for Ridge, Gaussian-process regression, XGBoost random-forest-style regression and XGBoost gradient boosting, combined in log-target space. Volume resistivity is log10-transformed; the precise feature order is in the model metadata.

## Nested evaluation

```sh
python nested_audit.py
```

The script uses 37 outer leave-one-out folds, five-fold inner validation, and the grids and seeds documented in `nested_results/protocol.json`. It uses four worker processes and does not replace the frozen inference model.

**Existing fold files are reused.** With all supplied fold files present, running the script reconstructs the summary outputs rather than retraining all folds. To recompute from scratch, work in a separate copy of the repository and rename its `nested_results` directory before running. Do not mix cached folds from different data or code versions.

The nested result evaluates a selection procedure; it is not a second score for an always-equal-weight ensemble. The recorded selections comprise 32 equal-weight, three regularized-simplex and two inverse-log-RMSE folds.

For the separate frozen-model training workflow, inspect its available options with:

```sh
python "ml_code(updated)/scripts/train_and_evaluate.py" --help
```

Retraining is not required for inference or for applying the ground-reference flux correction.

## Model identity and provenance

Frozen `VotingBlender.pkl` SHA-256:

```text
dcc6be67a3cdad4bb7419addc02f4dcf70a0a7a30b0b945684615341a9785dfb
```

The hash is recorded in `manifest.json` and in the flux-update metrics. The manifest describes the earlier reproducibility package; it is **not an exhaustive checksum inventory of the current repository**, including subsequently added flux-update files.

Training labels originate from NASA MISSE-2 PEACE reports. The orbital labels originate from subsequent flight campaigns. Bulk-property descriptors were collated from MatWeb, PolyInfo and the sources described in the manuscript and Supplementary Information. Source provenance and surrogate-value qualifications should be read alongside the numerical tables.

## Interpretation limits

- The nine-sample orbital target range is narrow, and the training-mean baseline also achieves 9/9 within a factor of two.
- The four Kapton HN exposures calibrate the mean facility flux; they were separate calibration runs, not witnesses co-exposed with each test specimen.
- PLAVIS reference yields are recomputed from recorded mass losses, densities, exposed area and the adopted flux without intermediate rounding.
- The MS correction assumes its previous yield used the earlier flux: 8.82 × 10⁻²⁵ × 1.42/1.32. Its corrected reference and pooled metrics remain conditional on that provenance.
- Air-TGA terminal residues are protocol-dependent ash proxies, not verified equivalents of RF-plasma ash.
- The NASA 2009 matched-37 results are published fit-derived predictions, not a new execution of the NASA tool on all external samples.
- Leave-one-family-out validation and a non-fluoropolymer-only evaluation are not reported here.
- Factor-of-two bands are not confidence intervals. Displayed computational precision is not measurement accuracy.

Please cite the associated manuscript and the original data sources when using these materials. A publication DOI will be added when available.
