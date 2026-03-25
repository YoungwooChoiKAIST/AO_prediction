from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LassoCV, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
import warnings

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import load_dataset
from src.train_eval import make_target_transformer

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TARGET_COL_DEFAULT = "MISSE-2 erosion yield (cm^3/atom)"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train/tune multiple regressors and run immediate test prediction.")
    p.add_argument("--data_path", default="properties_database_STAR_MISSE2_Filtered_nonx.csv")
    p.add_argument("--test_csv", default="test.csv")
    p.add_argument("--target_col", default=TARGET_COL_DEFAULT)
    p.add_argument("--output_dir", default="runs/nonx_benchmark")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n_splits", type=int, default=5)
    p.add_argument("--enable_nn", action="store_true", default=False)
    return p.parse_args()


def _resolve_data_path(path: str) -> str:
    p = Path(path)
    if p.exists():
        return str(p)
    fallback = Path("properties_database_STAR_MISSE2_Filtered.csv")
    if fallback.exists():
        print(f"[WARN] {path} not found. Falling back to {fallback}.")
        return str(fallback)
    raise FileNotFoundError(f"Data file not found: {path}")


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _metric_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": _rmse(y_true, y_pred),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def _fit_and_oof(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    model_name: str,
    seed: int,
    n_splits: int,
    target_transformer: Any,
) -> dict[str, Any]:
    base_steps = [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]

    if model_name == "RidgeCV":
        estimator = RidgeCV(alphas=np.logspace(-8, 8, 81), cv=5)
        tune_grid = None
    elif model_name == "LassoCV":
        estimator = LassoCV(alphas=np.logspace(-10, 2, 120), cv=5, max_iter=50000, random_state=seed)
        tune_grid = None
    elif model_name == "GradientBoostingRegressor":
        estimator = GradientBoostingRegressor(random_state=seed)
        tune_grid = {
            "regressor__model__n_estimators": [120, 240],
            "regressor__model__learning_rate": [0.03, 0.05, 0.1],
            "regressor__model__max_depth": [1, 2, 3],
            "regressor__model__min_samples_leaf": [1, 2],
            "regressor__model__subsample": [0.8, 1.0],
        }
    elif model_name == "RandomForestRegressor":
        estimator = RandomForestRegressor(random_state=seed)
        tune_grid = {
            "regressor__model__n_estimators": [120, 240],
            "regressor__model__max_depth": [3, 6, None],
            "regressor__model__min_samples_split": [2, 6],
            "regressor__model__min_samples_leaf": [1, 2],
            "regressor__model__max_features": ["sqrt", 0.6],
        }
    elif model_name == "MLPRegressor":
        estimator = MLPRegressor(max_iter=4000, early_stopping=True, random_state=seed)
        tune_grid = {
            "regressor__model__hidden_layer_sizes": [(32,), (64,), (64, 32)],
            "regressor__model__alpha": [1e-4, 1e-3, 1e-2],
            "regressor__model__learning_rate_init": [5e-4, 1e-3],
        }
    else:
        raise ValueError(model_name)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros_like(y, dtype=float)
    fold_metrics: list[dict[str, float]] = []

    best_params: dict[str, Any] = {}
    for fold_id, (tr_idx, va_idx) in enumerate(kf.split(X)):
        X_tr, X_va = X[tr_idx], X[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]

        pipe = Pipeline([*base_steps, ("model", estimator)])
        wrapped = TransformedTargetRegressor(regressor=pipe, transformer=target_transformer)

        if tune_grid:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=ConvergenceWarning)
                grid = GridSearchCV(
                    wrapped,
                    tune_grid,
                    cv=2,
                    scoring="neg_root_mean_squared_error",
                    n_jobs=-1,
                )
                grid.fit(X_tr, y_tr)
            fitted = grid.best_estimator_
            best_params = grid.best_params_
        else:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=ConvergenceWarning)
                wrapped.fit(X_tr, y_tr)
            fitted = wrapped

        pred = fitted.predict(X_va)
        oof[va_idx] = pred
        m = _metric_dict(y_va, pred)
        m["fold"] = fold_id
        fold_metrics.append(m)

    agg = {
        "rmse_mean": float(np.mean([m["rmse"] for m in fold_metrics])),
        "rmse_std": float(np.std([m["rmse"] for m in fold_metrics])),
        "mae_mean": float(np.mean([m["mae"] for m in fold_metrics])),
        "r2_mean": float(np.mean([m["r2"] for m in fold_metrics])),
    }

    final_pipe = Pipeline([*base_steps, ("model", estimator)])
    final_wrapped = TransformedTargetRegressor(regressor=final_pipe, transformer=target_transformer)
    if tune_grid and best_params:
        final_wrapped.set_params(**best_params)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        final_wrapped.fit(X, y)

    model_core = final_wrapped.regressor_.named_steps["model"]
    rows: list[dict[str, Any]] = []

    if hasattr(model_core, "coef_"):
        coef = np.asarray(model_core.coef_).reshape(-1)
        for name, value in zip(feature_names, coef):
            rows.append({"feature": name, "importance": float(abs(value)), "signed": float(value), "method": "abs_coef"})
    elif hasattr(model_core, "feature_importances_"):
        for name, value in zip(feature_names, np.asarray(model_core.feature_importances_)):
            rows.append({"feature": name, "importance": float(value), "signed": float(value), "method": "tree"})
    else:
        perm = permutation_importance(
            final_wrapped,
            X,
            y,
            n_repeats=20,
            random_state=seed,
            scoring="neg_root_mean_squared_error",
        )
        for name, value in zip(feature_names, -perm.importances_mean):
            rows.append({"feature": name, "importance": float(value), "signed": float(value), "method": "permutation"})

    rows = sorted(rows, key=lambda r: r["importance"], reverse=True)
    return {
        "model_name": model_name,
        "fold_metrics": fold_metrics,
        "aggregate": agg,
        "oof_pred": oof,
        "best_params": best_params,
        "importance_rows": rows,
        "final_model": final_wrapped,
    }


def _save_parity(path: Path, y_true: np.ndarray, y_pred: np.ndarray, title: str) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    min_v = min(float(np.min(y_true)), float(np.min(y_pred)))
    max_v = max(float(np.max(y_true)), float(np.max(y_pred)))
    ax.scatter(y_true, y_pred, alpha=0.8)
    ax.plot([min_v, max_v], [min_v, max_v], "k--", linewidth=1)
    ax.set_xlabel("True")
    ax.set_ylabel("Pred")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _save_importance(path: Path, rows: list[dict[str, Any]], title: str) -> None:
    top = rows[:20]
    labels = [r["feature"] for r in top]
    vals = [r["importance"] for r in top]
    fig, ax = plt.subplots(figsize=(9, max(4.5, len(top) * 0.32)))
    y = np.arange(len(top))
    ax.barh(y, vals)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Importance")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def _to_float(value: str | None) -> float:
    text = (value or "").strip()
    if text == "":
        return float("nan")
    try:
        return float(text)
    except ValueError:
        return float("nan")


def _predict_on_test(
    model_payload: dict[str, Any],
    input_csv: str,
    output_csv: Path,
    parity_path: Path,
    target_col: str,
) -> dict[str, float] | None:
    with Path(input_csv).open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames or []

    feature_names = model_payload["feature_names"]
    kept_rows = []
    kept_raw = []
    for row in rows:
        y = _to_float(row.get(target_col))
        if np.isnan(y):
            continue
        feats = [_to_float(row.get(col)) for col in feature_names]
        kept_rows.append(feats)
        kept_raw.append(row)

    if not kept_rows:
        return None

    X = np.asarray(kept_rows, dtype=float)
    preds = model_payload["model"].predict(X)
    y_true = np.asarray([_to_float(r.get(target_col)) for r in kept_raw], dtype=float)

    if target_col not in fieldnames:
        fieldnames.append(target_col)
    pred_col = f"predicted_{target_col}"
    if pred_col not in fieldnames:
        fieldnames.append(pred_col)

    for row, pred in zip(kept_raw, preds):
        row[pred_col] = f"{float(pred):.10e}"

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(kept_raw)

    _save_parity(parity_path, y_true, preds, f"Test parity: {model_payload['model_name']}")
    return _metric_dict(y_true, preds)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_path = _resolve_data_path(args.data_path)
    ds = load_dataset(data_path, args.target_col)
    X = np.asarray(ds.X, dtype=float)
    y = np.asarray(ds.y, dtype=float)

    target_transform = make_target_transformer(ds.y).transformer
    model_list = ["RidgeCV", "LassoCV", "GradientBoostingRegressor", "RandomForestRegressor"]
    if args.enable_nn:
        model_list.append("MLPRegressor")

    result_rows: list[dict[str, Any]] = []
    ranking: list[dict[str, Any]] = []

    for model_name in model_list:
        print(f"[INFO] Running model: {model_name}")
        res = _fit_and_oof(
            X=X,
            y=y,
            feature_names=ds.feature_names,
            model_name=model_name,
            seed=args.seed,
            n_splits=args.n_splits,
            target_transformer=target_transform,
        )

        model_dir = out_dir / model_name
        model_dir.mkdir(parents=True, exist_ok=True)

        with (model_dir / "metrics.json").open("w", encoding="utf-8") as f:
            json.dump({"aggregate": res["aggregate"], "folds": res["fold_metrics"], "best_params": res["best_params"]}, f, indent=2)

        with (model_dir / "feature_importance.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["feature", "importance", "signed", "method"])
            w.writeheader()
            w.writerows(res["importance_rows"])

        _save_parity(model_dir / "parity_oof.png", y, np.asarray(res["oof_pred"]), f"OOF parity: {model_name}")
        _save_importance(model_dir / "feature_importance.png", res["importance_rows"], f"Feature importance: {model_name}")

        payload = {
            "model": res["final_model"],
            "model_name": model_name,
            "feature_names": ds.feature_names,
            "target_col": args.target_col,
        }
        with (model_dir / f"{model_name}.pkl").open("wb") as f:
            pickle.dump(payload, f)

        test_metrics = _predict_on_test(
            model_payload=payload,
            input_csv=args.test_csv,
            output_csv=model_dir / "test_predictions.csv",
            parity_path=model_dir / "parity_test.png",
            target_col=args.target_col,
        )

        ranking.append(
            {
                "model": model_name,
                **res["aggregate"],
                "test_rmse": None if test_metrics is None else test_metrics["rmse"],
                "test_mae": None if test_metrics is None else test_metrics["mae"],
                "test_r2": None if test_metrics is None else test_metrics["r2"],
            }
        )

        result_rows.append({"model": model_name, "path": str(model_dir), "best_params": res["best_params"]})

    ranking = sorted(ranking, key=lambda r: r["rmse_mean"])
    with (out_dir / "leaderboard.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ranking[0].keys()))
        w.writeheader()
        w.writerows(ranking)

    report_lines = [
        "# NonX Benchmark Report",
        "",
        f"- Training data: `{data_path}`",
        f"- Test data: `{args.test_csv}`",
        f"- Target: `{args.target_col}`",
        "",
        "## OOF Leaderboard",
        "",
        "| Model | RMSE(mean±std) | MAE(mean) | R2(mean) | Test RMSE | Test MAE | Test R2 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in ranking:
        test_rmse = "-" if row["test_rmse"] is None else f"{row['test_rmse']:.4e}"
        test_mae = "-" if row["test_mae"] is None else f"{row['test_mae']:.4e}"
        test_r2 = "-" if row["test_r2"] is None else f"{row['test_r2']:.4f}"
        report_lines.append(
            f"| {row['model']} | {row['rmse_mean']:.4e} ± {row['rmse_std']:.4e} | {row['mae_mean']:.4e} | {row['r2_mean']:.4f} | "
            f"{test_rmse} | {test_mae} | {test_r2} |"
        )

    report_lines.extend(["", "## Artifacts", ""])
    for row in result_rows:
        report_lines.append(f"- **{row['model']}**: `{row['path']}`")
        if row["best_params"]:
            report_lines.append(f"  - best_params: `{row['best_params']}`")

    (out_dir / "report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"[DONE] report: {out_dir / 'report.md'}")


if __name__ == "__main__":
    main()
