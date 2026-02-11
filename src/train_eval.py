from __future__ import annotations

import csv
import json
import math
import pickle
import random
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

from src.features import feature_summary, fit_preprocessor
from src.models import build_model, get_model_registry, random_search_space
from src.viz import generate_run_plots


@dataclass
class CVResult:
    metrics_by_fold: List[Dict[str, float]]
    aggregate: Dict[str, float]
    oof_predictions: List[float]


def mae(y_true: List[float], y_pred: List[float]) -> float:
    return sum(abs(a - b) for a, b in zip(y_true, y_pred)) / len(y_true)


def rmse(y_true: List[float], y_pred: List[float]) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / len(y_true))


def r2(y_true: List[float], y_pred: List[float]) -> float:
    y_bar = sum(y_true) / len(y_true)
    ss_res = sum((a - b) ** 2 for a, b in zip(y_true, y_pred))
    ss_tot = sum((a - y_bar) ** 2 for a in y_true)
    return 1.0 - (ss_res / ss_tot if ss_tot != 0 else 0.0)


def kfold_indices(n_samples: int, n_splits: int, seed: int) -> List[Tuple[List[int], List[int]]]:
    idx = list(range(n_samples))
    rnd = random.Random(seed)
    rnd.shuffle(idx)
    fold_sizes = [n_samples // n_splits] * n_splits
    for i in range(n_samples % n_splits):
        fold_sizes[i] += 1

    folds = []
    start = 0
    for size in fold_sizes:
        test_idx = idx[start : start + size]
        train_idx = [i for i in idx if i not in test_idx]
        folds.append((train_idx, test_idx))
        start += size
    return folds


def _std(values: List[float]) -> float:
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))


def _corr(x: List[float], y: List[float]) -> float:
    mx = sum(x) / len(x)
    my = sum(y) / len(y)
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    den_x = math.sqrt(sum((a - mx) ** 2 for a in x))
    den_y = math.sqrt(sum((b - my) ** 2 for b in y))
    if den_x == 0.0 or den_y == 0.0:
        return 0.0
    return num / (den_x * den_y)


def select_k_best_indices(X: List[List[float]], y: List[float], k: int | None) -> List[int]:
    n_features = len(X[0])
    if k is None or k <= 0 or k >= n_features:
        return list(range(n_features))
    cols = [[row[j] for row in X] for j in range(n_features)]
    ranked = sorted(range(n_features), key=lambda j: abs(_corr(cols[j], y)), reverse=True)
    return ranked[:k]


def project_features(X: List[List[float]], selected: List[int]) -> List[List[float]]:
    return [[row[j] for j in selected] for row in X]


def cross_validate(
    X: List[List[float]],
    y: List[float],
    model_name: str,
    seed: int,
    n_splits: int,
    params: Dict[str, float | int] | None = None,
    feature_select_k: int | None = None,
) -> CVResult:
    folds = kfold_indices(len(X), n_splits=n_splits, seed=seed)
    oof = [0.0] * len(y)
    fold_metrics = []

    for fold_id, (train_idx, test_idx) in enumerate(folds):
        X_train = [X[i] for i in train_idx]
        y_train = [y[i] for i in train_idx]
        X_test = [X[i] for i in test_idx]
        y_test = [y[i] for i in test_idx]

        selected = select_k_best_indices(X_train, y_train, feature_select_k)
        X_train = project_features(X_train, selected)
        X_test = project_features(X_test, selected)

        pre = fit_preprocessor(X_train)
        X_train_p = pre.transform(X_train)
        X_test_p = pre.transform(X_test)

        model = build_model(model_name, seed=seed + fold_id, params=params)
        model.fit(X_train_p, y_train)
        pred = model.predict(X_test_p)

        for loc, sample_idx in enumerate(test_idx):
            oof[sample_idx] = pred[loc]

        fold_metrics.append(
            {
                "fold": fold_id,
                "mae": mae(y_test, pred),
                "rmse": rmse(y_test, pred),
                "r2": r2(y_test, pred),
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
    return CVResult(metrics_by_fold=fold_metrics, aggregate=agg, oof_predictions=oof)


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
) -> Path:
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_path = Path(output_dir) / run_id
    run_path.mkdir(parents=True, exist_ok=True)

    registry = get_model_registry(seed)
    metrics: Dict[str, object] = {"baseline": {}, "tuned": {}, "top2": []}
    oof_rows = []

    for model_name in registry:
        cv = cross_validate(X, y, model_name=model_name, seed=seed, n_splits=n_splits, feature_select_k=feature_select_k)
        metrics["baseline"][model_name] = {
            "folds": cv.metrics_by_fold,
            "aggregate": cv.aggregate,
            "params": {},
        }
        for i in range(len(y)):
            oof_rows.append({"row_id": i, "y_true": y[i], "y_pred": cv.oof_predictions[i], "stage": "baseline", "model": model_name})

    top2 = sorted(metrics["baseline"].items(), key=lambda kv: kv[1]["aggregate"]["rmse_mean"])[:2]
    metrics["top2"] = [name for name, _ in top2]

    for model_name in metrics["top2"]:
        search = random_search_space(model_name)
        rnd = random.Random(seed)
        rnd.shuffle(search)
        search = search[:12]

        best_params = {}
        best_rmse = float("inf")
        for params in search:
            cv = cross_validate(
                X,
                y,
                model_name=model_name,
                seed=seed,
                n_splits=n_splits,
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
            params=best_params,
            feature_select_k=feature_select_k,
        )
        metrics["tuned"][model_name] = {"folds": best_cv.metrics_by_fold, "aggregate": best_cv.aggregate, "params": best_params}
        for i in range(len(y)):
            oof_rows.append({"row_id": i, "y_true": y[i], "y_pred": best_cv.oof_predictions[i], "stage": "tuned", "model": model_name})

    models_dir = run_path / "models"
    models_dir.mkdir(exist_ok=True)
    selected = select_k_best_indices(X, y, feature_select_k)
    selected_names = [feature_names[i] for i in selected]
    X_selected = project_features(X, selected)
    pre = fit_preprocessor(X_selected)
    Xp = pre.transform(X_selected)

    trained_models: Dict[Tuple[str, str], object] = {}
    for model_name in registry:
        tuned_params = metrics["tuned"][model_name]["params"] if model_name in metrics["tuned"] else {}

        base_model = build_model(model_name, seed=seed, params={})
        base_model.fit(Xp, y)
        trained_models[(model_name, "baseline")] = base_model

        model = build_model(model_name, seed=seed, params=tuned_params)
        model.fit(Xp, y)
        trained_models[(model_name, "tuned")] = model

        with (models_dir / f"{model_name}.pkl").open("wb") as f:
            pickle.dump(
                {
                    "model": model,
                    "preprocessor": pre,
                    "feature_names": feature_names,
                    "selected_features": selected,
                    "selected_feature_names": selected_names,
                },
                f,
            )

    with (run_path / "config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    with (run_path / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    with (run_path / "feature_summary.json").open("w", encoding="utf-8") as f:
        summary = feature_summary(selected_names, X_selected, pre)
        summary["missing_count"] = missing_stats
        json.dump(summary, f, indent=2)

    with (run_path / "oof_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["row_id", "model", "stage", "y_true", "y_pred"])
        writer.writeheader()
        writer.writerows(oof_rows)

    plot_result = generate_run_plots(
        metrics=metrics,
        oof_rows=oof_rows,
        run_path=run_path,
        selected_feature_names=selected_names,
        trained_models=trained_models,
    )
    report_md = render_report(metrics, generated_plots=plot_result["generated"], plot_notes=plot_result["notes"])
    (run_path / "report.md").write_text(report_md, encoding="utf-8")

    print(leaderboard_text(metrics))
    return run_path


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


def render_report(metrics: Dict[str, object], generated_plots: List[str], plot_notes: List[str]) -> str:
    lines = ["# Regression Experiment Report", "", "## Baseline", "", "| Model | RMSE | MAE | R2 | RMSE std |", "|---|---:|---:|---:|---:|"]
    for model_name, record in sorted(metrics["baseline"].items(), key=lambda kv: kv[1]["aggregate"]["rmse_mean"]):
        agg = record["aggregate"]
        lines.append(f"| {model_name} | {agg['rmse_mean']:.4e} | {agg['mae_mean']:.4e} | {agg['r2_mean']:.4f} | {agg['rmse_std']:.4e} |")

    lines.extend(["", "## Tuning (Top-2 by baseline RMSE)", "", "| Model | Params | RMSE (before) | RMSE (after) | Improvement |", "|---|---|---:|---:|---:|"])
    for model_name in metrics["top2"]:
        before = metrics["baseline"][model_name]["aggregate"]["rmse_mean"]
        after = metrics["tuned"][model_name]["aggregate"]["rmse_mean"]
        improvement = before - after
        params = metrics["tuned"][model_name]["params"]
        lines.append(f"| {model_name} | `{params}` | {before:.4e} | {after:.4e} | {improvement:.4e} |")

    lines.extend(["", "## Stability Notes", ""])
    flagged = False
    for model_name, record in metrics["baseline"].items():
        rmse_std = record["aggregate"]["rmse_std"]
        rmse_mean = record["aggregate"]["rmse_mean"]
        ratio = rmse_std / rmse_mean if rmse_mean != 0 else 0.0
        if ratio > 0.5:
            flagged = True
            lines.append(f"- {model_name}: high fold variance detected (std/mean={ratio:.2f}); constrained tree depth/regularization used in defaults.")
    if not flagged:
        lines.append("- No major instability flags beyond expected small-sample variance.")

    lines.extend(["", "## Figures", ""])
    figure_order = [
        ("leaderboard_metrics.png", "Leaderboard"),
        ("fold_variance.png", "Fold variance"),
        ("parity_best_model.png", "Parity"),
        ("residuals_best_model.png", "Residuals"),
        ("feature_importance.png", "Feature importance"),
    ]
    generated_set = set(generated_plots)
    for fname, alt in figure_order:
        if fname in generated_set:
            lines.append(f"- ![{alt}](plots/{fname})")

    if plot_notes:
        lines.extend(["", "### Plot generation notes"])
        for note in plot_notes:
            lines.append(f"- {note}")

    return "\n".join(lines) + "\n"
