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
from src.train_eval import run_experiment

TARGET_COL_DEFAULT = "MISSE-2 erosion yield (cm^3/atom)"
DATA_PATH_DEFAULT = "properties_database_STAR_MISSE2_Filtered_x.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RidgeCV-only experiment")
    parser.add_argument("--target_col", default=TARGET_COL_DEFAULT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--output_dir", default="runs")
    parser.add_argument("--feature_select_k", type=int, default=None)
    parser.add_argument("--data_path", default=DATA_PATH_DEFAULT)
    parser.add_argument("--run_id", default=None)
    parser.add_argument("--perm_importance", action="store_true", help="Reserved for future optional permutation importance.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ds = load_dataset(args.data_path, args.target_col)

    run_id = args.run_id or f"ridge_only_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    config = {
        "run_mode": "ridge_only",
        "data_path": args.data_path,
        "target_col": args.target_col,
        "seed": args.seed,
        "n_splits": args.n_splits,
        "output_dir": args.output_dir,
        "n_rows": ds.n_rows,
        "n_features": len(ds.feature_names),
        "feature_select_k": args.feature_select_k,
        "feature_set_description": "Ridge-only execution with baseline dataset conventions.",
        "perm_importance": bool(args.perm_importance),
    }

    run_path, best = run_experiment(
        X=ds.X,
        y=ds.y,
        feature_names=ds.feature_names,
        missing_stats=ds.missing_by_feature,
        output_dir=args.output_dir,
        config=config,
        seed=args.seed,
        n_splits=args.n_splits,
        feature_select_k=args.feature_select_k,
        run_subdir=run_id,
        model_names=["RidgeCV"],
    )

    metrics = json.loads((run_path / "metrics.json").read_text(encoding="utf-8"))
    agg = metrics[best["stage"]][best["model"]]["aggregate"]
    print(
        "OOF metrics (original y units): "
        f"MAE={agg['mae_mean']:.4e} RMSE={agg['rmse_mean']:.4e} R2={agg['r2_mean']:.4f}"
    )
    print(f"Latest report: {run_path / 'report.md'}")


if __name__ == "__main__":
    main()
