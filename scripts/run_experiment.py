from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import load_dataset
from src.train_eval import run_experiment, run_gradient_boosting_experiment

TARGET_COL_DEFAULT = "MISSE-2 erosion yield (cm^3/atom)"

DATASETS = {
    "baseline": {
        "data_path": "properties_database_STAR_MISSE2_Filtered_nonx.csv",
        "feature_set_description": "Molecular features + physical/chemical/etc. numeric properties from the baseline CSV.",
    },
    "x": {
        "data_path": "properties_database_STAR_MISSE2_Filtered_x.csv",
        "feature_set_description": "CSV already includes 'Molecular Parameter' replacing the molecular feature block; remaining numeric properties are used as-is.",
    }
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run tabular regression experiment loop")
    parser.add_argument("--target_col", default=TARGET_COL_DEFAULT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--output_dir", default="runs")
    parser.add_argument("--feature_select_k", type=int, default=None)
    parser.add_argument("--dataset", choices=["baseline", "x", "both"], default="both")
    parser.add_argument("--model", choices=["all", "ridge_only", "gb"], default="all")
    parser.add_argument("--tune", dest="tune", action="store_true", default=True)
    parser.add_argument("--no-tune", dest="tune", action="store_false")
    parser.add_argument("--data_path", default=None, help="Optional override for single-dataset mode.")
    return parser.parse_args()


def _dataset_order(choice: str) -> list[str]:
    if choice == "both":
        return ["baseline", "x"]
    return [choice]


def _render_comparison(summary_rows: list[dict[str, object]], run_root: Path) -> Path:
    baseline = next((r for r in summary_rows if r["dataset"] == "baseline"), None)
    x_row = next((r for r in summary_rows if r["dataset"] == "x"), None)

    lines = ["# Dataset Comparison Summary", ""]
    lines.append("## Runs")
    lines.append("")
    for row in summary_rows:
        lines.append(f"- **{row['dataset']}**: [{row['report']}]({row['dataset']}/report.md)")

    lines.extend(["", "## Comparison", ""])
    if baseline and x_row:
        winner = baseline if baseline["rmse"] <= x_row["rmse"] else x_row
        rmse_delta = abs(float(baseline["rmse"]) - float(x_row["rmse"]))
        lines.append(
            f"- Better RMSE: **{winner['dataset']}** ({winner['rmse']:.4e}); absolute RMSE gap={rmse_delta:.4e}."
        )
        lines.append(
            f"- Fold-variance proxy (RMSE std): baseline={baseline['rmse_std']:.4e}, x={x_row['rmse_std']:.4e}."
        )
    else:
        lines.append("- Comparison requires both datasets; only one dataset was executed.")

    lines.extend(["", "## Best Models", "", "| Dataset | Best model | Stage | RMSE | MAE | R2 |", "|---|---|---|---:|---:|---:|"])
    for row in summary_rows:
        lines.append(
            f"| {row['dataset']} | {row['model']} | {row['stage']} | {row['rmse']:.4e} | {row['mae']:.4e} | {row['r2']:.4f} |"
        )

    out_path = run_root / "comparison.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def main() -> None:
    args = parse_args()
    run_group_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_group_path = Path(args.output_dir) / run_group_id
    run_group_path.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, object]] = []
    for dataset_name in _dataset_order(args.dataset):
        ds_meta = DATASETS[dataset_name].copy()
        if args.data_path and args.dataset != "both":
            ds_meta["data_path"] = args.data_path

        ds = load_dataset(ds_meta["data_path"], args.target_col)
        config = {
            "dataset": dataset_name,
            "data_path": ds_meta["data_path"],
            "target_col": args.target_col,
            "seed": args.seed,
            "n_splits": args.n_splits,
            "output_dir": str(run_group_path),
            "n_rows": ds.n_rows,
            "n_features": len(ds.feature_names),
            "feature_select_k": args.feature_select_k,
            "feature_set_description": ds_meta["feature_set_description"],
            "model_mode": args.model,
        }

        if args.model == "gb":
            run_path, best = run_gradient_boosting_experiment(
                X=ds.X,
                y=ds.y,
                feature_names=ds.feature_names,
                missing_stats=ds.missing_by_feature,
                output_dir=str(run_group_path),
                config=config,
                seed=args.seed,
                n_splits=args.n_splits,
                feature_select_k=args.feature_select_k,
                run_subdir=dataset_name,
                tune=args.tune,
            )
        else:
            model_names = ["RidgeCV"] if args.model == "ridge_only" else None
            run_path, best = run_experiment(
                X=ds.X,
                y=ds.y,
                feature_names=ds.feature_names,
                missing_stats=ds.missing_by_feature,
                output_dir=str(run_group_path),
                config=config,
                seed=args.seed,
                n_splits=args.n_splits,
                feature_select_k=args.feature_select_k,
                run_subdir=dataset_name,
                model_names=model_names,
            )

        if args.model == "gb":
            best_payload = json.loads((run_path / "best_params.json").read_text(encoding="utf-8"))
            rmse_std = best_payload["metrics"]["std_rmse"]
        else:
            metrics = json.loads((run_path / "metrics.json").read_text(encoding="utf-8"))
            stage_bucket = metrics[best["stage"]][best["model"]]
            rmse_std = stage_bucket["aggregate"]["rmse_std"]
        summary_rows.append(
            {
                "dataset": dataset_name,
                "report": f"{dataset_name}/report.md",
                "model": best["model"],
                "stage": best["stage"],
                "rmse": best["rmse"],
                "mae": best["mae"],
                "r2": best["r2"],
                "rmse_std": rmse_std,
            }
        )

    comparison_path = _render_comparison(summary_rows, run_group_path)

    for row in summary_rows:
        print(
            f"Best {row['dataset']}: {row['model']} ({row['stage']}) | "
            f"RMSE={row['rmse']:.4e} MAE={row['mae']:.4e} R2={row['r2']:.4f}"
        )
    if args.model == "gb":
        for dataset_name in _dataset_order(args.dataset):
            bp = json.loads((run_group_path / dataset_name / "best_params.json").read_text(encoding="utf-8"))
            print(f"Best params [{dataset_name}]: {bp['best_params']}")
            print(
                f"Best mean CV metrics [{dataset_name}] => RMSE={bp['metrics']['mean_rmse']:.4e} "
                f"MAE={bp['metrics']['mean_mae']:.4e} R2={bp['metrics']['mean_r2']:.4f}"
            )
            print(f"Report [{dataset_name}]: {run_group_path / dataset_name / 'report.md'}")
    print(f"Reports root: {run_group_path}")
    print(f"Comparison report: {comparison_path}")


if __name__ == "__main__":
    main()
