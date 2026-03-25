from __future__ import annotations

import argparse
import csv
import pickle
from pathlib import Path
from typing import Any
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TARGET_COL_DEFAULT = "MISSE-2 erosion yield (cm^3/atom)"


def _to_float(value: str | None) -> float:
    text = (value or "").strip()
    if text == "":
        return float("nan")
    try:
        return float(text)
    except ValueError:
        return float("nan")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict AO erosion yield from a trained model pickle")
    parser.add_argument("--model_path", required=True, help="Path to a saved .pkl model artifact")
    parser.add_argument("--input_csv", default="test.csv", help="CSV with material properties")
    parser.add_argument("--output_csv", default="predictions/test_predictions.csv", help="Where to write combined predictions")
    parser.add_argument(
        "--individual_dir",
        default="predictions/individual",
        help="Directory where per-material prediction files are written",
    )
    parser.add_argument("--id_col", default="Abbrev", help="Identifier column for per-material files")
    parser.add_argument("--target_col", default=TARGET_COL_DEFAULT, help="Target column name to fill with predictions")
    parser.add_argument(
        "--skip_missing_target",
        action="store_true",
        default=False,
        help="If set, rows with blank/invalid target values are excluded from prediction output.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_path = Path(args.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    with model_path.open("rb") as f:
        payload: dict[str, Any] = pickle.load(f)

    model = payload["model"]
    feature_names: list[str] = payload["feature_names"]
    selected_features: list[int] = payload.get("selected_features", list(range(len(feature_names))))

    input_path = Path(args.input_csv)
    with input_path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames or []

    if not rows:
        raise ValueError(f"No rows found in input csv: {input_path}")

    if args.skip_missing_target:
        filtered_rows = [row for row in rows if not np.isnan(_to_float(row.get(args.target_col)))]
    else:
        filtered_rows = rows

    if not filtered_rows:
        raise ValueError("No rows available for prediction after applying skip_missing_target filter.")

    X_full = [[_to_float(row.get(col)) for col in feature_names] for row in filtered_rows]
    X_selected = np.asarray([[r[idx] for idx in selected_features] for r in X_full], dtype=float)

    preds = model.predict(X_selected)

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if args.target_col not in fieldnames:
        fieldnames = [*fieldnames, args.target_col]

    for row, pred in zip(filtered_rows, preds):
        row[args.target_col] = f"{float(pred):.10e}"

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(filtered_rows)

    individual_dir = Path(args.individual_dir)
    individual_dir.mkdir(parents=True, exist_ok=True)
    for idx, row in enumerate(filtered_rows):
        key = (row.get(args.id_col) or "").strip() or f"row_{idx:03d}"
        safe_key = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in key)
        out_file = individual_dir / f"{safe_key}.csv"
        with out_file.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow(row)

    print(f"Wrote combined predictions: {output_path}")
    print(f"Wrote individual predictions to: {individual_dir}")


if __name__ == "__main__":
    main()
