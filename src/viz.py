from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple


def _get_pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _collect_leaderboard_rows(metrics: Dict[str, object]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for stage in ["baseline", "tuned"]:
        for model_name, record in metrics.get(stage, {}).items():
            rows.append(
                {
                    "stage": stage,
                    "model": model_name,
                    "label": f"{model_name} ({stage})",
                    "rmse_mean": record["aggregate"]["rmse_mean"],
                    "mae_mean": record["aggregate"]["mae_mean"],
                    "r2_mean": record["aggregate"]["r2_mean"],
                    "fold_rmse": [f["rmse"] for f in record["folds"]],
                }
            )
    rows.sort(key=lambda x: x["rmse_mean"])
    return rows


def _save_leaderboard_metrics(rows: List[Dict[str, object]], out_path: Path) -> None:
    plt = _get_pyplot()
    labels = [r["label"] for r in rows]
    rmse_vals = [r["rmse_mean"] for r in rows]
    mae_vals = [r["mae_mean"] for r in rows]

    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.2), 4.8))
    x = list(range(len(labels)))
    width = 0.38
    ax.bar([i - width / 2 for i in x], rmse_vals, width=width, label="CV RMSE", color="#1f77b4")
    ax.bar([i + width / 2 for i in x], mae_vals, width=width, label="CV MAE", color="#ff7f0e")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel("Error")
    ax.set_title("Leaderboard metrics (mean across folds)")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _save_fold_variance(rows: List[Dict[str, object]], out_path: Path) -> None:
    plt = _get_pyplot()
    labels = [r["label"] for r in rows]
    rmse_by_fold = [r["fold_rmse"] for r in rows]

    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.2), 4.8))
    bp = ax.boxplot(rmse_by_fold, patch_artist=True, labels=labels)
    for patch in bp["boxes"]:
        patch.set(facecolor="#9ecae1", alpha=0.8)
    ax.set_ylabel("Fold RMSE")
    ax.set_title("Fold RMSE variance by model/stage")
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _get_best_row(rows: List[Dict[str, object]]) -> Dict[str, object]:
    if not rows:
        raise ValueError("No rows available to select best model.")
    return min(rows, key=lambda x: x["rmse_mean"])


def _find_oof_pair(oof_rows: List[Dict[str, object]], model_name: str, stage: str) -> Tuple[List[float], List[float]]:
    matched = [r for r in oof_rows if r["model"] == model_name and r["stage"] == stage]
    if not matched:
        raise ValueError(f"No OOF rows for model={model_name} stage={stage}.")
    matched.sort(key=lambda r: int(r["row_id"]))
    y_true = [float(r["y_true"]) for r in matched]
    y_pred = [float(r["y_pred"]) for r in matched]
    return y_true, y_pred


def _mae(y_true: List[float], y_pred: List[float]) -> float:
    return sum(abs(a - b) for a, b in zip(y_true, y_pred)) / len(y_true)


def _rmse(y_true: List[float], y_pred: List[float]) -> float:
    return (sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / len(y_true)) ** 0.5


def _r2(y_true: List[float], y_pred: List[float]) -> float:
    y_bar = sum(y_true) / len(y_true)
    ss_res = sum((a - b) ** 2 for a, b in zip(y_true, y_pred))
    ss_tot = sum((a - y_bar) ** 2 for a in y_true)
    return 1.0 - (ss_res / ss_tot if ss_tot != 0 else 0.0)


def _save_parity_plot(y_true: List[float], y_pred: List[float], out_path: Path, best_label: str) -> None:
    plt = _get_pyplot()
    min_v = min(min(y_true), min(y_pred))
    max_v = max(max(y_true), max(y_pred))
    mae_v = _mae(y_true, y_pred)
    rmse_v = _rmse(y_true, y_pred)
    r2_v = _r2(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(5.8, 5.4))
    ax.scatter(y_true, y_pred, alpha=0.75, edgecolor="none", color="#1f77b4")
    ax.plot([min_v, max_v], [min_v, max_v], linestyle="--", color="black", linewidth=1)
    ax.set_xlabel("y_true (OOF)")
    ax.set_ylabel("y_pred (OOF)")
    ax.set_title(f"Parity plot: {best_label}")
    text = f"MAE={mae_v:.3e}\nRMSE={rmse_v:.3e}\nR²={r2_v:.3f}"
    ax.text(0.03, 0.97, text, transform=ax.transAxes, va="top", ha="left", bbox={"facecolor": "white", "alpha": 0.8})
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def _save_residual_plot(y_true: List[float], y_pred: List[float], out_path: Path, best_label: str) -> None:
    plt = _get_pyplot()
    residual = [a - b for a, b in zip(y_true, y_pred)]
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    ax.scatter(y_pred, residual, alpha=0.75, edgecolor="none", color="#d62728")
    ax.axhline(0.0, linestyle="--", color="black", linewidth=1)
    ax.set_xlabel("y_pred (OOF)")
    ax.set_ylabel("Residual (y_true - y_pred)")
    ax.set_title(f"Residuals: {best_label}")
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def _save_feature_importance_plot(
    best_label: str,
    best_model_name: str,
    stage: str,
    trained_models: Dict[Tuple[str, str], object],
    selected_feature_names: List[str],
    out_path: Path,
) -> bool:
    model = trained_models.get((best_model_name, stage))
    if model is None:
        return False
    if not hasattr(model, "weights"):
        return False

    weights = list(getattr(model, "weights"))
    if len(weights) != len(selected_feature_names):
        return False

    pairs = [(name, abs(w), w) for name, w in zip(selected_feature_names, weights)]
    pairs.sort(key=lambda x: x[1], reverse=True)
    top = pairs[:10]
    if not top:
        return False

    plt = _get_pyplot()
    names = [p[0] for p in reversed(top)]
    vals = [p[2] for p in reversed(top)]
    colors = ["#2ca02c" if v >= 0 else "#9467bd" for v in vals]

    fig, ax = plt.subplots(figsize=(7.0, max(3.8, len(names) * 0.42)))
    ax.barh(names, vals, color=colors)
    ax.set_xlabel("Coefficient value")
    ax.set_title(f"Top feature coefficients: {best_label}")
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    return True


def generate_run_plots(
    metrics: Dict[str, object],
    oof_rows: List[Dict[str, object]],
    run_path: Path,
    selected_feature_names: List[str],
    trained_models: Dict[Tuple[str, str], object],
) -> Dict[str, object]:
    plots_dir = run_path / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    generated: List[str] = []
    notes: List[str] = []

    rows = _collect_leaderboard_rows(metrics)

    try:
        _save_leaderboard_metrics(rows, plots_dir / "leaderboard_metrics.png")
        generated.append("leaderboard_metrics.png")
    except Exception as exc:  # plotting should never crash run
        notes.append(f"Failed to render leaderboard metrics plot: {exc}")

    try:
        _save_fold_variance(rows, plots_dir / "fold_variance.png")
        generated.append("fold_variance.png")
    except Exception as exc:
        notes.append(f"Failed to render fold variance plot: {exc}")

    try:
        best = _get_best_row(rows)
        y_true, y_pred = _find_oof_pair(oof_rows, model_name=best["model"], stage=best["stage"])
        best_label = best["label"]

        _save_parity_plot(y_true, y_pred, plots_dir / "parity_best_model.png", best_label=best_label)
        generated.append("parity_best_model.png")

        _save_residual_plot(y_true, y_pred, plots_dir / "residuals_best_model.png", best_label=best_label)
        generated.append("residuals_best_model.png")

        feature_plot_ok = _save_feature_importance_plot(
            best_label=best_label,
            best_model_name=best["model"],
            stage=best["stage"],
            trained_models=trained_models,
            selected_feature_names=selected_feature_names,
            out_path=plots_dir / "feature_importance.png",
        )
        if feature_plot_ok:
            generated.append("feature_importance.png")
        else:
            notes.append("Skipped feature importance plot: best model does not expose compatible coefficients/importances.")
    except Exception as exc:
        notes.append(f"Failed to render best-model diagnostic plots: {exc}")

    return {"generated": generated, "notes": notes}
