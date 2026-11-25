"""
Predict AO erosion yield for new materials with a trained model.

Loads the VotingBlender (and its base models) saved by ``train_and_evaluate.py``
and applies them to a new CSV of material properties (e.g. ``application.csv``),
reproducing the exact training-time preprocessing:

  * keep only the features the model was trained on (``feature_names`` stored in
    the pickle — already reflects the chosen feature profile + top-k selection),
  * log10-compress the heavy-tailed columns (Volume Resistivity),
  * missing values are imputed with the *training* medians (the SimpleImputer
    inside each base-model pipeline handles this automatically).

The input CSV only needs the property columns used by the model; the target
column is NOT required. Any missing columns are filled with NaN and imputed, but
a warning is printed so you know the prediction leans on the training median for
those features.

Usage
-----
    python scripts/predict.py --input application.csv
    python scripts/predict.py --input application.csv --model runs/<ts>/models/VotingBlender.pkl
    python scripts/predict.py --input application.csv --output my_predictions.csv
"""
from __future__ import annotations

import argparse
import csv
import pickle
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import sklearn

try:
    import xgboost  # type: ignore
except ImportError:  # pragma: no cover
    xgboost = None  # type: ignore

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
for p in (str(ROOT), str(SCRIPTS)):
    if p not in sys.path:
        sys.path.insert(0, p)

# Import the training module so that (a) the custom LogSpaceWeightedBlender class
# is importable for pickle.load, and (b) we reuse its constants/helpers.
import train_and_evaluate as tae  # noqa: E402
import __main__  # noqa: E402

# The blender was pickled from ``__main__`` when the training script ran, so
# pickle looks for ``__main__.LogSpaceWeightedBlender``. Register it here.
__main__.LogSpaceWeightedBlender = tae.LogSpaceWeightedBlender

LOG_FEATURES = set(tae.LOG_FEATURES)


def find_latest_blender(runs_dir: Path) -> Path:
    """Return the VotingBlender.pkl from the most recent run that has one."""
    if not runs_dir.exists():
        raise FileNotFoundError(f"runs directory not found: {runs_dir}")
    run_dirs = sorted(p for p in runs_dir.iterdir() if p.is_dir())
    for run in reversed(run_dirs):
        pkl = run / "models" / "VotingBlender.pkl"
        if pkl.exists():
            return pkl
    raise FileNotFoundError(f"No VotingBlender.pkl found under any run in {runs_dir}")


def resolve_model_path(model_arg: str | None, runs_dir: Path) -> Path:
    if model_arg is None:
        return find_latest_blender(runs_dir)
    path = Path(model_arg)
    if path.is_dir():
        # Allow passing a run directory or a run/models directory.
        for cand in (path / "models" / "VotingBlender.pkl", path / "VotingBlender.pkl"):
            if cand.exists():
                return cand
        raise FileNotFoundError(f"No VotingBlender.pkl inside directory: {path}")
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    return path


def build_feature_matrix(
    rows: List[Dict[str, str]], feature_names: List[str], log_features=None,
) -> tuple[np.ndarray, List[str]]:
    """Assemble the model input matrix in ``feature_names`` order.

    Values for LOG_FEATURES are log10-compressed exactly as in training. Columns
    absent from the CSV are left as NaN (imputed downstream) and reported.
    """
    active_logs = LOG_FEATURES if log_features is None else set(log_features)
    header = set(rows[0].keys()) if rows else set()
    missing_cols = [f for f in feature_names if f not in header]

    X = np.full((len(rows), len(feature_names)), np.nan, dtype=float)
    for i, row in enumerate(rows):
        for j, feat in enumerate(feature_names):
            raw = tae._to_float(row.get(feat))
            if feat in active_logs:
                X[i, j] = np.log10(raw) if (np.isfinite(raw) and raw > 0) else np.nan
            else:
                X[i, j] = raw
    return X, missing_cols


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default="application.csv",
                   help="CSV of new materials with property columns (default: application.csv).")
    p.add_argument("--model", default=None,
                   help="Path to VotingBlender.pkl or a run directory. "
                        "Default: the most recent run under --runs_dir.")
    p.add_argument("--runs_dir", default="runs",
                   help="Where to look for the latest run when --model is omitted.")
    p.add_argument("--output", default=None,
                   help="Output CSV path (default: <input stem>_predictions.csv).")
    p.add_argument("--id_col", default="Abbrev",
                   help="Column used to label each material in the output (default: Abbrev).")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    model_path = resolve_model_path(args.model, Path(args.runs_dir))
    with model_path.open("rb") as f:
        payload = pickle.load(f)

    # Pickled scikit-learn estimators are NOT portable across sklearn versions.
    # Warn loudly if the training and prediction environments differ (this is the
    # usual cause of errors like "SimpleImputer has no attribute '_fill_dtype'").
    trained_ver = payload.get("sklearn_version")
    if trained_ver and trained_ver != sklearn.__version__:
        print(f"[WARN] sklearn version mismatch: model was saved with {trained_ver}, "
              f"but this environment has {sklearn.__version__}.\n"
              f"       Pickled models are not portable across versions. If prediction "
              f"fails, retrain in THIS environment (same python) and predict again:\n"
              f"       python scripts/train_and_evaluate.py   # creates a fresh, compatible model")

    # XGBoost-backed RF/GB models are also NOT safe to unpickle across major
    # XGBoost versions: unlike a hard crash, a version mismatch here can silently
    # return garbage predictions (wrong scale) with no error at all, so this check
    # is the only signal the user gets.
    trained_xgb_ver = payload.get("xgboost_version")
    if trained_xgb_ver and xgboost is not None and trained_xgb_ver != xgboost.__version__:
        print(f"[WARN] xgboost version mismatch: model was saved with xgboost {trained_xgb_ver}, "
              f"but this environment has {xgboost.__version__}.\n"
              f"       XGBoost pickles are NOT forward/backward compatible across major versions: "
              f"predictions from the RandomForestRegressor/GradientBoostingRegressor base models "
              f"can be silently wrong (no error, wrong scale) instead of failing loudly. "
              f"Retrain in THIS environment and predict again:\n"
              f"       python scripts/train_and_evaluate.py   # creates a fresh, compatible model")

    blender = payload["blender"]
    base_models = payload["base_models"]
    weight_order = payload["weight_order"]
    feature_names: List[str] = payload["feature_names"]
    weights = payload["weights"]
    print(f"[INFO] Loaded model: {model_path}")
    print(f"[INFO] Model expects {len(feature_names)} features: {feature_names}")
    print(f"[INFO] Blend weights: "
          f"{dict(zip(weight_order, [round(float(w), 4) for w in weights]))}")

    in_path = Path(args.input)
    if not in_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {in_path}")
    with in_path.open(newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if any((v or "").strip() for v in r.values())]
    if not rows:
        raise ValueError(f"No data rows in {in_path}")
    print(f"[INFO] Read {len(rows)} material(s) from {in_path}")

    X, missing_cols = build_feature_matrix(rows, feature_names, payload.get("log_features", LOG_FEATURES))
    if missing_cols:
        print(f"[WARN] {len(missing_cols)} model feature(s) absent from the input CSV; "
              f"they will be imputed with the training median: {missing_cols}")

    # Predictions (blender + each base model for transparency).
    preds: Dict[str, np.ndarray] = {"VotingBlender": blender.predict(X)}
    for name in weight_order:
        preds[name] = base_models[name].predict(X)

    # Resolve labels.
    id_col = args.id_col if (rows and args.id_col in rows[0]) else None
    labels = [(row.get(id_col) or f"row_{i}").strip() if id_col else f"row_{i}"
              for i, row in enumerate(rows)]

    out_path = Path(args.output) if args.output else in_path.with_name(
        f"{in_path.stem}_predictions.csv")
    cols = [args.id_col, "pred_VotingBlender"] + [f"pred_{n}" for n in weight_order]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for i, lab in enumerate(labels):
            row = {args.id_col: lab,
                   "pred_VotingBlender": f"{float(preds['VotingBlender'][i]):.17e}"}
            for name in weight_order:
                row[f"pred_{name}"] = f"{float(preds[name][i]):.17e}"
            writer.writerow(row)

    print(f"\n[INFO] Wrote predictions -> {out_path}\n")
    # Console table.
    print(f"{'Material':24s} {'VotingBlender':>14s} {'(cm^3/atom)':>0s}")
    print("-" * 44)
    for i, lab in enumerate(labels):
        print(f"{lab[:24]:24s} {float(preds['VotingBlender'][i]):14.4e}")


if __name__ == "__main__":
    main()
