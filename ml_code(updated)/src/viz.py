from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple


def _get_pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _collect_rows(metrics: Dict[str, object]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for stage in ["baseline", "tuned"]:
        for model_name, record in metrics.get(stage, {}).items():
            rows.append(
                {
                    "stage": stage,
                    "model": model_name,
                    "label": f"{model_name} ({stage})",
                    "rmse_mean": record["aggregate"]["rmse_mean"],
                    "rmse_std": record["aggregate"]["rmse_std"],
                    "mae_mean": record["aggregate"]["mae_mean"],
                    "r2_mean": record["aggregate"]["r2_mean"],
                    "fold_rmse": [f["rmse"] for f in record["folds"]],
                }
            )
    rows.sort(key=lambda x: x["rmse_mean"])
    return rows


def _find_oof_pair(oof_rows: List[Dict[str, object]], model_name: str, stage: str) -> Tuple[List[float], List[float]]:
    matched = [r for r in oof_rows if r["model"] == model_name and r["stage"] == stage]
    matched.sort(key=lambda r: int(r["row_id"]))
    return [float(r["y_true"]) for r in matched], [float(r["y_pred"]) for r in matched]


def _save_leaderboard_rmse(rows: List[Dict[str, object]], out_path: Path) -> None:
    plt = _get_pyplot()
    labels = [r["label"] for r in rows]
    rmse_vals = [r["rmse_mean"] for r in rows]

    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.9), 4.8))
    ax.bar(range(len(labels)), rmse_vals, color="#1f77b4")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel("Mean CV RMSE")
    ax.set_title("Leaderboard by mean CV RMSE")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _save_fold_variance(rows: List[Dict[str, object]], out_path: Path) -> None:
    plt = _get_pyplot()
    labels = [r["label"] for r in rows]
    means = [r["rmse_mean"] for r in rows]
    stds = [r["rmse_std"] for r in rows]

    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.9), 4.8))
    ax.errorbar(range(len(labels)), means, yerr=stds, fmt="o", capsize=4, color="#d62728")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=35, ha="right")
    ax.set_ylabel("CV RMSE (mean ± std)")
    ax.set_title("Fold variance by model")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _save_parity_plot(y_true: List[float], y_pred: List[float], out_path: Path, best_label: str, metrics_text: str) -> None:
    plt = _get_pyplot()
    min_v = min(min(y_true), min(y_pred))
    max_v = max(max(y_true), max(y_pred))

    fig, ax = plt.subplots(figsize=(5.8, 5.4))
    ax.scatter(y_true, y_pred, alpha=0.75, edgecolor="none", color="#1f77b4")
    ax.plot([min_v, max_v], [min_v, max_v], linestyle="--", color="black", linewidth=1)
    ax.set_xlabel("y_true (OOF)")
    ax.set_ylabel("y_pred (OOF)")
    ax.set_title(f"Parity plot: {best_label}")
    ax.text(0.03, 0.97, metrics_text, transform=ax.transAxes, va="top", ha="left", bbox={"facecolor": "white", "alpha": 0.8})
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


def save_feature_importance_plot(rows: List[Dict[str, object]], out_path: Path) -> None:
    plt = _get_pyplot()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows_sorted = sorted(rows, key=lambda r: float(r["abs_coefficient"]), reverse=True)
    labels = [str(r["feature_name"]) for r in rows_sorted]
    values = [float(r["abs_coefficient"]) for r in rows_sorted]

    fig, ax = plt.subplots(figsize=(9.5, max(4.5, len(labels) * 0.35)))
    y_pos = list(range(len(labels)))
    ax.barh(y_pos, values, color="#4c72b0")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("|Coefficient| (standardized feature scale)")
    ax.set_title("RidgeCV feature importance (top by |coefficient|)")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def generate_run_plots(metrics: Dict[str, object], oof_rows: List[Dict[str, object]], run_path: Path) -> Dict[str, object]:
    plots_dir = run_path / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    generated: List[str] = []
    notes: List[str] = []
    rows = _collect_rows(metrics)

    try:
        _save_leaderboard_rmse(rows, plots_dir / "leaderboard_rmse.png")
        generated.append("leaderboard_rmse.png")
    except Exception as exc:
        notes.append(f"Failed to render leaderboard RMSE plot: {exc}")

    try:
        _save_fold_variance(rows, plots_dir / "fold_variance.png")
        generated.append("fold_variance.png")
    except Exception as exc:
        notes.append(f"Failed to render fold variance plot: {exc}")

    try:
        best = min(rows, key=lambda x: x["rmse_mean"])
        y_true, y_pred = _find_oof_pair(oof_rows, model_name=best["model"], stage=best["stage"])
        metrics_text = f"MAE={best['mae_mean']:.3e}\nRMSE={best['rmse_mean']:.3e}\nR²={best['r2_mean']:.3f}"
        _save_parity_plot(y_true, y_pred, plots_dir / "parity_best_model.png", best_label=best["label"], metrics_text=metrics_text)
        generated.append("parity_best_model.png")

        _save_residual_plot(y_true, y_pred, plots_dir / "residuals_best_model.png", best_label=best["label"])
        generated.append("residuals_best_model.png")
    except Exception as exc:
        notes.append(f"Failed to render best-model diagnostic plots: {exc}")

    return {"generated": generated, "notes": notes}
