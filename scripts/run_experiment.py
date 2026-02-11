from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import load_dataset
from src.train_eval import run_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run tabular regression experiment loop")
    parser.add_argument("--data_path", default="properties_database_STAR_MISSE2_Filtered.csv")
    parser.add_argument("--target_col", default="MISSE-2 erosion yield (cm^3/atom)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--output_dir", default="runs")
    parser.add_argument("--feature_select_k", type=int, default=None)
    parser.add_argument("--target_transform", choices=["standardize", "scale", "log10"], default="standardize")
    parser.add_argument("--y_scale_factor", type=float, default=1e24)
    parser.add_argument("--y_log10_eps", type=float, default=1e-30)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ds = load_dataset(args.data_path, args.target_col)

    config = {
        "data_path": args.data_path,
        "target_col": args.target_col,
        "seed": args.seed,
        "n_splits": args.n_splits,
        "output_dir": args.output_dir,
        "n_rows": ds.n_rows,
        "n_features": len(ds.feature_names),
        "feature_select_k": args.feature_select_k,
        "target_transform": args.target_transform,
        "y_scale_factor": args.y_scale_factor,
        "y_log10_eps": args.y_log10_eps,
    }

    run_path = run_experiment(
        X=ds.X,
        y=ds.y,
        feature_names=ds.feature_names,
        missing_stats=ds.missing_by_feature,
        output_dir=args.output_dir,
        config=config,
        seed=args.seed,
        n_splits=args.n_splits,
        feature_select_k=args.feature_select_k,
        target_transform=args.target_transform,
        y_scale_factor=args.y_scale_factor,
        y_log10_eps=args.y_log10_eps,
    )

    print(f"\nRun complete. Artifacts: {run_path}")
    print(f"Report: {run_path / 'report.md'}")
    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
