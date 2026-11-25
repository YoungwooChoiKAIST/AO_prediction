from __future__ import annotations

import csv
import json
import math
import pickle
import random
from itertools import product
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import warnings
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.models import build_model, get_model_registry, random_search_space
from src.viz import generate_run_plots, save_feature_importance_plot


def _get_pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


@dataclass
class CVResult:
    metrics_by_fold: List[Dict[str, float]]
    aggregate: Dict[str, float]
    oof_predictions: List[float]


@dataclass
class TargetTransformSpec:
    transformer: Any
    transform_name: str
    log_base: str
    epsilon: float
    note: str | None


def _std(values: List[float]) -> float:
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))


def _inverse_rmse_weights(metrics: Dict[str, object], model_order: List[str]) -> List[float]:
    epsilon = 1e-18
    inv_values: List[float] = []
    for name in model_order:
        baseline = metrics["baseline"].get(name)
        if baseline is None:
            inv_values.append(1.0)
            continue
        rmse = float(baseline["aggregate"]["rmse_mean"])
        inv_values.append(1.0 / max(rmse, epsilon))
    denom = sum(inv_values)
    if denom <= 0.0:
        return [1.0 / len(model_order)] * len(model_order)
    return [v / denom for v in inv_values]


def _corr(x: List[float], y: List[float]) -> float:
    mx = sum(x) / len(x)
    my = sum(y) / len(y)
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    den_x = math.sqrt(sum((a - mx) ** 2 for a in x))
    den_y = math.sqrt(sum((b - my) ** 2 for b in y))
    if den_x == 0.0 or den_y == 0.0:
        return 0.0
    return num / (den_x * den_y)


def _safe_log10(value: float, eps: float) -> float:
    adjusted = value + eps
    if adjusted <= 0.0:
        adjusted = 1e-300
    return float(np.log10(adjusted))


def _log10_with_eps(values: Any, eps: float) -> np.ndarray:
    return np.log10(np.asarray(values, dtype=float) + eps)


def _pow10_minus_eps(values: Any, eps: float) -> np.ndarray:
    return np.power(10.0, np.asarray(values, dtype=float)) - eps


def select_k_best_indices(X: List[List[float]], y: List[float], k: int | None) -> List[int]:
    n_features = len(X[0])
    if k is None or k <= 0 or k >= n_features:
        return list(range(n_features))
    cols = [[row[j] for row in X] for j in range(n_features)]
    ranked = sorted(range(n_features), key=lambda j: abs(_corr(cols[j], y)), reverse=True)
    return ranked[:k]


def project_features(X: List[List[float]], selected: List[int]) -> List[List[float]]:
    return [[row[j] for j in selected] for row in X]


def make_target_transformer(y: List[float]) -> TargetTransformSpec:
    y_np = np.asarray(y, dtype=float)
    min_y = float(np.min(y_np))
    positive = y_np[y_np > 0]
    min_pos = float(np.min(positive)) if positive.size > 0 else None

    if min_y > 0.0:
        epsilon = 0.0
        note = None
    else:
        if min_pos is not None:
            epsilon = max(1e-40, -min_y + 0.1 * min_pos)
            note = (
                f"Detected non-positive targets (min={min_y:.3e}); using epsilon={epsilon:.3e} "
                "computed as -min(y) + 0.1*min_positive."
            )
        else:
            epsilon = max(1e-40, -min_y + 1e-40)
            note = (
                "Detected non-positive targets with no positive entries; using epsilon="
                f"{epsilon:.3e} so log10(y+eps) is defined."
            )

    transformer = FunctionTransformer(
        func=_log10_with_eps,
        inverse_func=_pow10_minus_eps,
        kw_args={"eps": epsilon},
        inv_kw_args={"eps": epsilon},
        validate=False,
    )
    return TargetTransformSpec(
        transformer=transformer,
        transform_name="log10(y + eps)",
        log_base="log10",
        epsilon=float(epsilon),
        note=note,
    )


def _build_wrapped_estimator(
    model_name: str,
    seed: int,
    transformer: Any,
    params: Dict[str, float | int] | None = None,
) -> TransformedTargetRegressor:
    regressor = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", build_model(model_name, seed=seed, params=params)),
        ]
    )
    return TransformedTargetRegressor(regressor=regressor, transformer=clone(transformer))


def _extract_linear_coefficients(model: Any) -> np.ndarray:
    estimator = model
    if hasattr(estimator, "regressor_"):
        estimator = estimator.regressor_

    if isinstance(estimator, Pipeline):
        estimator = estimator.named_steps.get("model", estimator.steps[-1][1])

    if not hasattr(estimator, "coef_"):
        raise ValueError("Model does not expose coefficients via coef_.")
    coef = np.asarray(estimator.coef_, dtype=float)
    if coef.ndim > 1:
        coef = coef.ravel()
    return coef


def _save_ridge_feature_importance(
    run_path: Path,
    model: Any,
    feature_names: List[str],
    selected_indices: List[int],
    feature_select_k: int | None,
) -> tuple[Path, str | None]:
    coef = _extract_linear_coefficients(model)
    if coef.size != len(feature_names):
        raise ValueError(
            f"Coefficient length mismatch: got {coef.size} coefficients for {len(feature_names)} features."
        )

    selected_set = set(selected_indices)
    rows: List[Dict[str, object]] = []
    for idx, (name, coeff) in enumerate(zip(feature_names, coef)):
        rows.append(
            {
                "feature_name": name,
                "coefficient": float(coeff),
                "abs_coefficient": float(abs(coeff)),
                "selected": idx in selected_set,
            }
        )
    rows.sort(key=lambda r: float(r["abs_coefficient"]), reverse=True)
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank

    csv_path = run_path / "feature_importance_coefficients.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["feature_name", "coefficient", "abs_coefficient", "rank", "selected"],
        )
        writer.writeheader()
        writer.writerows(rows)

    top20 = rows[:20]
    plot_name = "feature_importance_top20.png"
    save_feature_importance_plot(top20, run_path / "plots" / plot_name)
    selection_note = None
    if feature_select_k is not None and feature_select_k > 0:
        selection_note = (
            f"Univariate feature selection was enabled with k={feature_select_k}; coefficients are available "
            "for selected training features in the final Ridge model."
        )
    return csv_path, selection_note


def cross_validate(
    X: List[List[float]],
    y: List[float],
    model_name: str,
    seed: int,
    n_splits: int,
    transformer: Any,
    params: Dict[str, float | int] | None = None,
    feature_select_k: int | None = None,
) -> CVResult:
    X_np = np.asarray(X, dtype=float)
    y_np = np.asarray(y, dtype=float)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    oof = np.zeros(len(y_np), dtype=float)
    fold_metrics: List[Dict[str, float]] = []

    for fold_id, (train_idx, test_idx) in enumerate(kf.split(X_np)):
        X_train = X_np[train_idx]
        y_train = y_np[train_idx]
        X_test = X_np[test_idx]
        y_test = y_np[test_idx]

        selected = select_k_best_indices(X_train.tolist(), y_train.tolist(), feature_select_k)
        X_train = X_train[:, selected]
        X_test = X_test[:, selected]

        model = _build_wrapped_estimator(model_name, seed=seed + fold_id, transformer=transformer, params=params)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            model.fit(X_train, y_train)
        pred = model.predict(X_test)
        oof[test_idx] = pred

        fold_metrics.append(
            {
                "fold": float(fold_id),
                "mae": float(mean_absolute_error(y_test, pred)),
                "rmse": float(mean_squared_error(y_test, pred) ** 0.5),
                "r2": float(r2_score(y_test, pred)),
            }
        )

    agg = {
        "mae_mean": sum(f["mae"] for f in fold_metrics) / len(fold_metrics),
        "rmse_mean": sum(f["rmse"] for f in fold_metrics) / len(fold_metrics),
        "r2_mean": sum(f["r2"] for f in fold_metrics) / len(fold_metrics),
        "mae_std": _std([f["mae"] for f in fold_metrics]),
        "rmse_std": _std([f["rmse"] for f in fold_metrics]),
        "r2_std": _std([f["r2"] for f in fold_metrics]),
    }
    return CVResult(metrics_by_fold=fold_metrics, aggregate=agg, oof_predictions=oof.tolist())


def gb_grid_candidates() -> List[Dict[str, float | int]]:
    coarse = [
        {
            "n_estimators": n,
            "learning_rate": lr,
            "max_depth": d,
            "min_samples_leaf": 1,
            "subsample": s,
        }
        for n, lr, d, s in product([50, 100, 200], [0.01, 0.05, 0.1], [2, 3], [0.8, 1.0])
    ]
    diversity = [
        {"n_estimators": 100, "learning_rate": 0.05, "max_depth": 4, "min_samples_leaf": 1, "subsample": 1.0},
        {"n_estimators": 100, "learning_rate": 0.05, "max_depth": 4, "min_samples_leaf": 2, "subsample": 1.0},
        {"n_estimators": 100, "learning_rate": 0.05, "max_depth": 3, "min_samples_leaf": 2, "subsample": 0.8},
        {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 2, "min_samples_leaf": 4, "subsample": 1.0},
    ]
    defaults = {"n_estimators": 120, "learning_rate": 0.05, "max_depth": 2, "min_samples_leaf": 1, "subsample": 1.0}
    candidates = [defaults] + coarse + diversity

    seen = set()
    unique: List[Dict[str, float | int]] = []
    for params in candidates:
        key = tuple(sorted(params.items()))
        if key in seen:
            continue
        seen.add(key)
        unique.append(params)
    return unique


def _rmse_scorer_original_units(model: Any, X: np.ndarray, y: np.ndarray) -> float:
    pred = model.predict(X)
    rmse = mean_squared_error(y, pred) ** 0.5
    return -float(rmse)


def _save_oof_parity_residual_plots(y_true: List[float], y_pred: List[float], out_dir: Path, metrics: Dict[str, float]) -> None:
    plt = _get_pyplot()
    out_dir.mkdir(parents=True, exist_ok=True)

    min_v = min(min(y_true), min(y_pred))
    max_v = max(max(y_true), max(y_pred))
    metrics_text = f"MAE={metrics['mean_mae']:.3e}\nRMSE={metrics['mean_rmse']:.3e}\nR²={metrics['mean_r2']:.3f}"

    fig, ax = plt.subplots(figsize=(5.8, 5.4))
    ax.scatter(y_true, y_pred, alpha=0.75, edgecolor="none", color="#1f77b4")
    ax.plot([min_v, max_v], [min_v, max_v], linestyle="--", color="black", linewidth=1)
    ax.set_xlabel("y_true (OOF)")
    ax.set_ylabel("y_pred (OOF)")
    ax.set_title("Parity plot: GradientBoostingRegressor (best config)")
    ax.text(0.03, 0.97, metrics_text, transform=ax.transAxes, va="top", ha="left", bbox={"facecolor": "white", "alpha": 0.8})
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "parity_best_model.png", dpi=170)
    plt.close(fig)

    residual = [a - b for a, b in zip(y_true, y_pred)]
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    ax.scatter(y_pred, residual, alpha=0.75, edgecolor="none", color="#d62728")
    ax.axhline(0.0, linestyle="--", color="black", linewidth=1)
    ax.set_xlabel("y_pred (OOF)")
    ax.set_ylabel("Residual (y_true - y_pred)")
    ax.set_title("Residuals: GradientBoostingRegressor (best config)")
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "residuals_best_model.png", dpi=170)
    plt.close(fig)


def _save_gb_leaderboard_plot(search_rows: List[Dict[str, object]], out_path: Path) -> None:
    plt = _get_pyplot()
    top = sorted(search_rows, key=lambda r: float(r["mean_rmse"]))[:10]
    labels = [f"#{i+1}" for i in range(len(top))]
    means = [float(r["mean_rmse"]) for r in top]
    stds = [float(r["std_rmse"]) for r in top]
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.bar(labels, means, yerr=stds, capsize=4, color="#1f77b4")
    ax.set_ylabel("Mean CV RMSE")
    ax.set_title("Top-10 GradientBoostingRegressor configs by RMSE")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def _save_fold_variance_best_plot(fold_rmse: List[float], out_path: Path) -> None:
    plt = _get_pyplot()
    fig, ax = plt.subplots(figsize=(5.6, 4.5))
    ax.boxplot(fold_rmse, vert=True, labels=["best_gb"], widths=0.4)
    ax.scatter([1] * len(fold_rmse), fold_rmse, color="#d62728", alpha=0.7)
    ax.set_ylabel("Fold RMSE")
    ax.set_title("Fold RMSE distribution for best GB config")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def _save_permutation_plot(rows: List[Dict[str, object]], out_path: Path) -> None:
    plt = _get_pyplot()
    top = rows[:20]
    labels = [str(r["feature_name"]) for r in top]
    vals = [float(r["mean_importance"]) for r in top]
    errs = [float(r["std_importance"]) for r in top]
    fig, ax = plt.subplots(figsize=(9.5, max(4.5, len(top) * 0.35)))
    y_pos = list(range(len(top)))
    ax.barh(y_pos, vals, xerr=errs, color="#55a868", ecolor="#2f4f2f", capsize=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Permutation importance (increase in RMSE)")
    ax.set_title("Permutation importance (OOF fold-test aggregated)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def _save_tree_importance_plot(rows: List[Dict[str, object]], out_path: Path) -> None:
    plt = _get_pyplot()
    top = rows[:20]
    labels = [str(r["feature_name"]) for r in top]
    vals = [float(r["importance"]) for r in top]
    fig, ax = plt.subplots(figsize=(9.5, max(4.5, len(top) * 0.35)))
    y_pos = list(range(len(top)))
    ax.barh(y_pos, vals, color="#4c72b0")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("Feature importance")
    ax.set_title("GradientBoostingRegressor tree importance (top 20)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def run_gradient_boosting_experiment(
    X: List[List[float]],
    y: List[float],
    feature_names: List[str],
    missing_stats: Dict[str, int],
    output_dir: str,
    config: Dict[str, object],
    seed: int,
    n_splits: int,
    feature_select_k: int | None = None,
    run_subdir: str | None = None,
    tune: bool = True,
) -> tuple[Path, Dict[str, object]]:
    run_id = run_subdir or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_path = Path(output_dir) / run_id
    run_path.mkdir(parents=True, exist_ok=True)
    plots_dir = run_path / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    selected = select_k_best_indices(X, y, feature_select_k)
    selected_names = [feature_names[i] for i in selected]
    X_selected = np.asarray(project_features(X, selected), dtype=float)
    y_np = np.asarray(y, dtype=float)

    target_spec = make_target_transformer(y=y)
    config["target_transform_used"] = target_spec.transform_name
    config["target_log_base"] = target_spec.log_base
    config["target_eps"] = target_spec.epsilon
    config["target_transform_note"] = target_spec.note
    config["model_mode"] = "gb"
    config["tune"] = tune

    candidates = gb_grid_candidates() if tune else [gb_grid_candidates()[0]]
    search_rows: List[Dict[str, object]] = []
    best_cv: CVResult | None = None
    best_params: Dict[str, float | int] = {}
    best_rmse = float("inf")

    for params in candidates:
        cv = cross_validate(
            X,
            y,
            model_name="GradientBoostingRegressor",
            seed=seed,
            n_splits=n_splits,
            transformer=target_spec.transformer,
            params=params,
            feature_select_k=feature_select_k,
        )
        row: Dict[str, object] = {
            "n_estimators": params["n_estimators"],
            "learning_rate": params["learning_rate"],
            "max_depth": params["max_depth"],
            "min_samples_leaf": params["min_samples_leaf"],
            "subsample": params["subsample"],
            "mean_rmse": cv.aggregate["rmse_mean"],
            "std_rmse": cv.aggregate["rmse_std"],
            "mean_mae": cv.aggregate["mae_mean"],
            "std_mae": cv.aggregate["mae_std"],
            "mean_r2": cv.aggregate["r2_mean"],
            "std_r2": cv.aggregate["r2_std"],
        }
        for fold_idx, fold in enumerate(cv.metrics_by_fold):
            row[f"fold{fold_idx}_rmse"] = fold["rmse"]
        search_rows.append(row)
        if cv.aggregate["rmse_mean"] < best_rmse:
            best_rmse = cv.aggregate["rmse_mean"]
            best_params = dict(params)
            best_cv = cv

    assert best_cv is not None

    with (run_path / "config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    search_fields = [
        "n_estimators", "learning_rate", "max_depth", "min_samples_leaf", "subsample",
        "mean_rmse", "std_rmse", "mean_mae", "std_mae", "mean_r2", "std_r2",
    ] + [f"fold{i}_rmse" for i in range(n_splits)]
    with (run_path / "gb_search_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=search_fields)
        writer.writeheader()
        for row in sorted(search_rows, key=lambda r: float(r["mean_rmse"])):
            writer.writerow(row)

    best_payload = {
        "best_params": best_params,
        "metrics": {
            "mean_rmse": best_cv.aggregate["rmse_mean"],
            "std_rmse": best_cv.aggregate["rmse_std"],
            "mean_mae": best_cv.aggregate["mae_mean"],
            "std_mae": best_cv.aggregate["mae_std"],
            "mean_r2": best_cv.aggregate["r2_mean"],
            "std_r2": best_cv.aggregate["r2_std"],
        },
    }
    with (run_path / "best_params.json").open("w", encoding="utf-8") as f:
        json.dump(best_payload, f, indent=2)

    oof_rows = []
    for i in range(len(y_np)):
        y_true = float(y_np[i])
        y_pred = float(best_cv.oof_predictions[i])
        oof_rows.append(
            {
                "row_id": i,
                "y_true": y_true,
                "y_pred": y_pred,
                "y_true_log": _safe_log10(y_true, target_spec.epsilon),
                "y_pred_log": _safe_log10(y_pred, target_spec.epsilon),
            }
        )
    with (run_path / "oof_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["row_id", "y_true", "y_pred", "y_true_log", "y_pred_log"])
        writer.writeheader()
        writer.writerows(oof_rows)

    final_model = _build_wrapped_estimator(
        "GradientBoostingRegressor", seed=seed, transformer=target_spec.transformer, params=best_params
    )
    final_model.fit(X_selected, y_np)
    with (run_path / "model_gradient_boosting.pkl").open("wb") as f:
        pickle.dump(
            {
                "model": final_model,
                "feature_names": feature_names,
                "selected_features": selected,
                "selected_feature_names": selected_names,
                "target_transform": target_spec.transform_name,
                "target_log_base": target_spec.log_base,
                "target_eps": target_spec.epsilon,
                "best_params": best_params,
            },
            f,
        )

    regressor = final_model.regressor_.named_steps["model"]
    tree_rows = []
    for name, imp in sorted(zip(selected_names, regressor.feature_importances_), key=lambda kv: kv[1], reverse=True):
        tree_rows.append({"feature_name": name, "importance": float(imp)})
    for rank, row in enumerate(tree_rows, start=1):
        row["rank"] = rank
    with (run_path / "feature_importance_tree.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["feature_name", "importance", "rank"])
        writer.writeheader()
        writer.writerows(tree_rows)

    _save_tree_importance_plot(tree_rows, plots_dir / "feature_importance_tree_top20.png")

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_importances = []
    for fold_id, (train_idx, test_idx) in enumerate(kf.split(X_selected)):
        fold_model = _build_wrapped_estimator(
            "GradientBoostingRegressor", seed=seed + fold_id, transformer=target_spec.transformer, params=best_params
        )
        fold_model.fit(X_selected[train_idx], y_np[train_idx])
        p = permutation_importance(
            fold_model,
            X_selected[test_idx],
            y_np[test_idx],
            n_repeats=20,
            random_state=seed + fold_id,
            scoring=_rmse_scorer_original_units,
        )
        fold_importances.append(-p.importances_mean)

    perm_array = np.asarray(fold_importances)
    perm_rows = []
    for idx, feature in enumerate(selected_names):
        perm_rows.append(
            {
                "feature_name": feature,
                "mean_importance": float(np.mean(perm_array[:, idx])),
                "std_importance": float(np.std(perm_array[:, idx])),
            }
        )
    perm_rows.sort(key=lambda r: float(r["mean_importance"]), reverse=True)
    for rank, row in enumerate(perm_rows, start=1):
        row["rank"] = rank
    with (run_path / "permutation_importance.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["feature_name", "mean_importance", "std_importance", "rank"])
        writer.writeheader()
        writer.writerows(perm_rows)
    _save_permutation_plot(perm_rows, plots_dir / "permutation_importance_top20.png")

    _save_gb_leaderboard_plot(search_rows, plots_dir / "leaderboard_gb_configs_rmse.png")
    _save_fold_variance_best_plot([f["rmse"] for f in best_cv.metrics_by_fold], plots_dir / "fold_variance_best.png")
    _save_oof_parity_residual_plots(y.tolist() if isinstance(y, np.ndarray) else list(y), best_cv.oof_predictions, plots_dir, best_payload["metrics"])

    feature_summary = {
        "feature_count": len(selected_names),
        "features": selected_names,
        "missing_count": missing_stats,
        "scaled": True,
    }
    with (run_path / "feature_summary.json").open("w", encoding="utf-8") as f:
        json.dump(feature_summary, f, indent=2)

    best_params_lines = [f"- `{k}`: `{v}`" for k, v in best_params.items()]
    report = [
        "# GradientBoosting-only Experiment Report",
        "",
        "## Run Summary",
        "",
        "- Mode: GradientBoostingRegressor-only + grid-search tuning.",
        f"- Source CSV: `{config['data_path']}`",
        f"- Target transform: `{target_spec.transform_name}` (eps={target_spec.epsilon:.4e}).",
        "- Metrics/plots are computed in original y units after inverse-transform.",
        "",
        "## Best Params",
        "",
        *best_params_lines,
        "",
        "## Best Config Metrics (mean ± std across folds)",
        "",
        f"- RMSE: {best_payload['metrics']['mean_rmse']:.4e} ± {best_payload['metrics']['std_rmse']:.4e}",
        f"- MAE: {best_payload['metrics']['mean_mae']:.4e} ± {best_payload['metrics']['std_mae']:.4e}",
        f"- R2: {best_payload['metrics']['mean_r2']:.4f} ± {best_payload['metrics']['std_r2']:.4f}",
        "",
        "## Search Results",
        "",
        "- Full table: [gb_search_results.csv](gb_search_results.csv)",
        "",
        "## Figures",
        "",
        "- ![leaderboard_gb_configs_rmse](plots/leaderboard_gb_configs_rmse.png)",
        "- ![fold_variance_best](plots/fold_variance_best.png)",
        "- ![parity_best_model](plots/parity_best_model.png)",
        "- ![residuals_best_model](plots/residuals_best_model.png)",
        "- ![feature_importance_tree_top20](plots/feature_importance_tree_top20.png)",
        "- ![permutation_importance_top20](plots/permutation_importance_top20.png)",
        "",
    ]
    (run_path / "report.md").write_text("\n".join(report), encoding="utf-8")

    return run_path, {
        "model": "GradientBoostingRegressor",
        "stage": "tuned" if tune else "baseline",
        "rmse": best_payload["metrics"]["mean_rmse"],
        "mae": best_payload["metrics"]["mean_mae"],
        "r2": best_payload["metrics"]["mean_r2"],
        "best_params": best_params,
    }


def _load_previous_best_metrics(output_dir: str, current_run_id: str) -> Dict[str, float] | None:
    run_root = Path(output_dir)
    if not run_root.exists():
        return None

    candidates = sorted([p for p in run_root.iterdir() if p.is_dir() and p.name != current_run_id])
    for run_dir in reversed(candidates):
        metrics_file = run_dir / "metrics.json"
        if not metrics_file.exists():
            continue
        try:
            metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
            all_rows = []
            for stage in ["baseline", "tuned"]:
                for model_name, record in metrics.get(stage, {}).items():
                    all_rows.append((record["aggregate"]["rmse_mean"], model_name, stage))
            if all_rows:
                best = min(all_rows, key=lambda x: x[0])
                return {"best_rmse": best[0], "model": best[1], "stage": best[2], "run_id": run_dir.name}
        except Exception:
            continue
    return None


def run_experiment(
    X: List[List[float]],
    y: List[float],
    feature_names: List[str],
    missing_stats: Dict[str, int],
    output_dir: str,
    config: Dict[str, object],
    seed: int,
    n_splits: int,
    feature_select_k: int | None = None,
    run_subdir: str | None = None,
    model_names: List[str] | None = None,
) -> tuple[Path, Dict[str, object]]:
    run_id = run_subdir or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_path = Path(output_dir) / run_id
    run_path.mkdir(parents=True, exist_ok=True)

    previous_best = _load_previous_best_metrics(output_dir, current_run_id=run_id)

    target_spec = make_target_transformer(y=y)
    transformer = target_spec.transformer

    config["target_transform_used"] = target_spec.transform_name
    config["target_log_base"] = target_spec.log_base
    config["target_eps"] = target_spec.epsilon
    config["target_transform_note"] = target_spec.note

    full_registry = get_model_registry(seed)
    registry_names = model_names or list(full_registry.keys())
    registry = {name: full_registry[name] for name in registry_names}
    metrics: Dict[str, object] = {"baseline": {}, "tuned": {}, "top2": []}
    oof_rows = []

    for model_name in registry:
        cv = cross_validate(
            X,
            y,
            model_name=model_name,
            seed=seed,
            n_splits=n_splits,
            transformer=transformer,
            feature_select_k=feature_select_k,
        )
        metrics["baseline"][model_name] = {
            "folds": cv.metrics_by_fold,
            "aggregate": cv.aggregate,
            "params": {},
        }
        for i in range(len(y)):
            y_true = y[i]
            y_pred = cv.oof_predictions[i]
            oof_rows.append(
                {
                    "row_id": i,
                    "y_true": y_true,
                    "y_pred": y_pred,
                    "y_true_log": _safe_log10(y_true, target_spec.epsilon),
                    "y_pred_log": _safe_log10(y_pred, target_spec.epsilon),
                    "stage": "baseline",
                    "model": model_name,
                }
            )

    blend_order = ["GradientBoostingRegressor", "RandomForestRegressor", "RidgeCV", "LassoCV"]
    if "WeightedBlendRegressor" in registry:
        blend_weights = _inverse_rmse_weights(metrics, blend_order)
        best_cv = cross_validate(
            X,
            y,
            model_name="WeightedBlendRegressor",
            seed=seed,
            n_splits=n_splits,
            transformer=transformer,
            params={"weights": blend_weights},
            feature_select_k=feature_select_k,
        )
        metrics["tuned"]["WeightedBlendRegressor"] = {
            "folds": best_cv.metrics_by_fold,
            "aggregate": best_cv.aggregate,
            "params": {"weights": blend_weights, "weight_order": blend_order},
        }
        for i in range(len(y)):
            y_true = y[i]
            y_pred = best_cv.oof_predictions[i]
            oof_rows.append(
                {
                    "row_id": i,
                    "y_true": y_true,
                    "y_pred": y_pred,
                    "y_true_log": _safe_log10(y_true, target_spec.epsilon),
                    "y_pred_log": _safe_log10(y_pred, target_spec.epsilon),
                    "stage": "tuned",
                    "model": "WeightedBlendRegressor",
                }
            )

    top2 = sorted(metrics["baseline"].items(), key=lambda kv: kv[1]["aggregate"]["rmse_mean"])[:2]
    metrics["top2"] = [name for name, _ in top2]

    for model_name in metrics["top2"]:
        if model_name not in {"RandomForestRegressor", "GradientBoostingRegressor"}:
            continue
        search = random_search_space(model_name)
        rnd = random.Random(seed)
        rnd.shuffle(search)
        search = search[:12]

        best_params = {}
        best_rmse = float("inf")
        for params in ([{}] + search):
            cv = cross_validate(
                X,
                y,
                model_name=model_name,
                seed=seed,
                n_splits=n_splits,
                transformer=transformer,
                params=params,
                feature_select_k=feature_select_k,
            )
            if cv.aggregate["rmse_mean"] < best_rmse:
                best_rmse = cv.aggregate["rmse_mean"]
                best_params = params

        best_cv = cross_validate(
            X,
            y,
            model_name=model_name,
            seed=seed,
            n_splits=n_splits,
            transformer=transformer,
            params=best_params,
            feature_select_k=feature_select_k,
        )
        metrics["tuned"][model_name] = {"folds": best_cv.metrics_by_fold, "aggregate": best_cv.aggregate, "params": best_params}
        for i in range(len(y)):
            y_true = y[i]
            y_pred = best_cv.oof_predictions[i]
            oof_rows.append(
                {
                    "row_id": i,
                    "y_true": y_true,
                    "y_pred": y_pred,
                    "y_true_log": _safe_log10(y_true, target_spec.epsilon),
                    "y_pred_log": _safe_log10(y_pred, target_spec.epsilon),
                    "stage": "tuned",
                    "model": model_name,
                }
            )

    models_dir = run_path / "models"
    models_dir.mkdir(exist_ok=True)
    selected = select_k_best_indices(X, y, feature_select_k)
    selected_names = [feature_names[i] for i in selected]
    X_selected = np.asarray(project_features(X, selected), dtype=float)
    y_np = np.asarray(y, dtype=float)

    trained_models: Dict[tuple[str, str], object] = {}
    for model_name in registry:
        tuned_params = metrics["tuned"][model_name]["params"] if model_name in metrics["tuned"] else {}

        base_model = _build_wrapped_estimator(model_name, seed=seed, transformer=transformer, params={})
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            base_model.fit(X_selected, y_np)
        trained_models[(model_name, "baseline")] = base_model

        model = _build_wrapped_estimator(model_name, seed=seed, transformer=transformer, params=tuned_params)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            model.fit(X_selected, y_np)
        trained_models[(model_name, "tuned")] = model

        with (models_dir / f"{model_name}.pkl").open("wb") as f:
            pickle.dump(
                {
                    "model": model,
                    "feature_names": feature_names,
                    "selected_features": selected,
                    "selected_feature_names": selected_names,
                    "target_transform": target_spec.transform_name,
                    "target_log_base": target_spec.log_base,
                    "target_eps": target_spec.epsilon,
                },
                f,
            )

    if "RidgeCV" in registry:
        final_ridge = _build_wrapped_estimator("RidgeCV", seed=seed, transformer=transformer, params={})
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=ConvergenceWarning)
            final_ridge.fit(X_selected, y_np)

        ridge_alpha = None
        ridge_regressor = getattr(final_ridge, "regressor_", None)
        if isinstance(ridge_regressor, Pipeline):
            ridge_model = ridge_regressor.named_steps.get("model")
            if ridge_model is not None and hasattr(ridge_model, "alpha_"):
                ridge_alpha = float(ridge_model.alpha_)

        with (run_path / "model_ridgecv.pkl").open("wb") as f:
            pickle.dump(
                {
                    "model": final_ridge,
                    "feature_names": feature_names,
                    "selected_features": selected,
                    "selected_feature_names": selected_names,
                    "feature_select_k": feature_select_k,
                    "target_transform": target_spec.transform_name,
                    "target_log_base": target_spec.log_base,
                    "target_eps": target_spec.epsilon,
                },
                f,
            )

        _, selection_note = _save_ridge_feature_importance(
            run_path=run_path,
            model=final_ridge,
            feature_names=selected_names,
            selected_indices=list(range(len(selected_names))),
            feature_select_k=feature_select_k,
        )
        config["ridge_feature_importance"] = {
            "method": "abs(standardized coefficient)",
            "source_model": "final RidgeCV fit on full dataset",
            "selection_note": selection_note,
            "best_alpha": ridge_alpha,
        }

    with (run_path / "config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    with (run_path / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    feature_summary = {
        "feature_count": len(selected_names),
        "features": selected_names,
        "missing_count": missing_stats,
        "scaled": True,
    }
    with (run_path / "feature_summary.json").open("w", encoding="utf-8") as f:
        json.dump(feature_summary, f, indent=2)

    with (run_path / "oof_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["row_id", "model", "stage", "y_true", "y_pred", "y_true_log", "y_pred_log"],
        )
        writer.writeheader()
        writer.writerows(oof_rows)

    plot_result = generate_run_plots(metrics=metrics, oof_rows=oof_rows, run_path=run_path)
    if (run_path / "plots" / "feature_importance_top20.png").exists():
        plot_result["generated"].append("feature_importance_top20.png")
    report_md = render_report(
        metrics,
        generated_plots=plot_result["generated"],
        plot_notes=plot_result["notes"],
        config=config,
        previous_best=previous_best,
    )
    (run_path / "report.md").write_text(report_md, encoding="utf-8")

    print(leaderboard_text(metrics))
    print(f"Latest report: {run_path / 'report.md'}")
    rows = []
    for stage in ["baseline", "tuned"]:
        for model_name, record in metrics.get(stage, {}).items():
            rows.append((record["aggregate"]["rmse_mean"], record["aggregate"]["mae_mean"], record["aggregate"]["r2_mean"], model_name, stage))
    best = min(rows, key=lambda x: x[0])
    return run_path, {
        "model": best[3],
        "stage": best[4],
        "rmse": best[0],
        "mae": best[1],
        "r2": best[2],
    }


def leaderboard_text(metrics: Dict[str, object]) -> str:
    rows = []
    for stage in ["baseline", "tuned"]:
        for model_name, record in metrics[stage].items():
            rows.append((stage, model_name, record["aggregate"]["rmse_mean"], record["aggregate"]["mae_mean"], record["aggregate"]["r2_mean"]))
    rows.sort(key=lambda x: x[2])
    lines = ["Leaderboard (lower RMSE is better):"]
    for stage, model, rmse_v, mae_v, r2_v in rows:
        lines.append(f"  {stage:8s} | {model:24s} RMSE={rmse_v:.4e} MAE={mae_v:.4e} R2={r2_v:.4f}")
    return "\n".join(lines)


def render_report(
    metrics: Dict[str, object],
    generated_plots: List[str],
    plot_notes: List[str],
    config: Dict[str, object],
    previous_best: Dict[str, float] | None,
) -> str:
    lines = ["# Regression Experiment Report", "", "## Target Transform", ""]
    lines.append(f"- Used: `{config['target_transform_used']}`")
    lines.append(f"- Log base: `{config['target_log_base']}`")
    lines.append(f"- Epsilon shift: `{config['target_eps']:.4e}`")
    lines.append("- Metrics/plots are computed in original e_y units via inverse-transform predictions.")
    if config.get("target_transform_note"):
        lines.append(f"- Note: {config['target_transform_note']}")

    lines.extend(["", "## Dataset", ""])
    lines.append(f"- Source CSV: `{config['data_path']}`")
    lines.append(f"- Feature set: {config['feature_set_description']}")

    lines.extend(["", "## Baseline", "", "| Model | RMSE | MAE | R2 | RMSE std |", "|---|---:|---:|---:|---:|"])
    for model_name, record in sorted(metrics["baseline"].items(), key=lambda kv: kv[1]["aggregate"]["rmse_mean"]):
        agg = record["aggregate"]
        lines.append(f"| {model_name} | {agg['rmse_mean']:.4e} | {agg['mae_mean']:.4e} | {agg['r2_mean']:.4f} | {agg['rmse_std']:.4e} |")

    lines.extend(["", "## Tuning (Top-2 by baseline RMSE)", "", "| Model | Params | RMSE (before) | RMSE (after) | Improvement |", "|---|---|---:|---:|---:|"])
    tuned_rows = 0
    for model_name in metrics["top2"]:
        if model_name not in metrics["tuned"]:
            continue
        before = metrics["baseline"][model_name]["aggregate"]["rmse_mean"]
        after = metrics["tuned"][model_name]["aggregate"]["rmse_mean"]
        improvement = before - after
        params = metrics["tuned"][model_name]["params"]
        lines.append(f"| {model_name} | `{params}` | {before:.4e} | {after:.4e} | {improvement:.4e} |")
        tuned_rows += 1
    if tuned_rows == 0:
        lines.append("| _No tuning candidates in this run mode_ | `{}` | - | - | - |")

    lines.extend(["", "## Before/After vs Previous Run", ""])
    current_rows = []
    for stage in ["baseline", "tuned"]:
        for model_name, record in metrics.get(stage, {}).items():
            current_rows.append((record["aggregate"]["rmse_mean"], model_name, stage))
    current_best = min(current_rows, key=lambda x: x[0]) if current_rows else None

    if previous_best and current_best:
        delta = previous_best["best_rmse"] - current_best[0]
        lines.append(
            f"- Previous best ({previous_best['run_id']}): {previous_best['model']} ({previous_best['stage']}), RMSE={previous_best['best_rmse']:.4e}"
        )
        lines.append(f"- Current best: {current_best[1]} ({current_best[2]}), RMSE={current_best[0]:.4e}")
        lines.append(f"- Delta (positive is better): {delta:.4e}")
    else:
        lines.append("- No previous run with metrics.json found for comparison.")

    lines.extend(["", "## Figures", ""])
    for fname in [
        "leaderboard_rmse.png",
        "fold_variance.png",
        "parity_best_model.png",
        "residuals_best_model.png",
        "feature_importance_top20.png",
    ]:
        if fname in set(generated_plots):
            lines.append(f"- ![{fname}](plots/{fname})")

    ridge_info = config.get("ridge_feature_importance")
    if ridge_info:
        lines.extend(["", "## RidgeCV Feature Importance", ""])
        lines.append(
            "Feature importance is derived from the final RidgeCV model fitted on all rows using "
            "log10(y + eps) target transformation. Coefficients are from standardized features "
            "(after median imputation and StandardScaler), and ranked by absolute coefficient magnitude."
        )
        if ridge_info.get("selection_note"):
            lines.append(f"- {ridge_info['selection_note']}")
        if ridge_info.get("best_alpha") is not None:
            lines.append(f"- Best alpha (RidgeCV): `{ridge_info['best_alpha']:.6g}`")
        if "feature_importance_top20.png" in set(generated_plots):
            lines.append("- ![feature_importance_top20](plots/feature_importance_top20.png)")

    if plot_notes:
        lines.extend(["", "### Plot generation notes"])
        for note in plot_notes:
            lines.append(f"- {note}")

    return "\n".join(lines) + "\n"
