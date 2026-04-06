from __future__ import annotations

import argparse
import csv
import pickle
from pathlib import Path
from typing import Any
import sys

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TARGET_COL_DEFAULT = "MISSE-2 erosion yield (cm^3/atom)"


def _get_pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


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

    y_true = [_to_float(row.get(args.target_col)) for row in filtered_rows]
    y_pred = [float(pred) for pred in preds]
    valid_metric_idx = [i for i, val in enumerate(y_true) if not np.isnan(val)]

    for row, pred in zip(filtered_rows, y_pred):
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

    report_path = output_path.parent / "report.md"
    plot_path = output_path.parent / "parity_plot_test.png"
    report_lines = ["# Test Prediction Report", ""]
    report_lines.append(f"- Model path: `{model_path}`")
    report_lines.append(f"- Input CSV: `{input_path}`")
    report_lines.append(f"- Output CSV: `{output_path}`")
    report_lines.append(f"- Number of predicted rows: `{len(filtered_rows)}`")

    if valid_metric_idx:
        yt = [y_true[i] for i in valid_metric_idx]
        yp = [y_pred[i] for i in valid_metric_idx]
        rmse = float(mean_squared_error(yt, yp) ** 0.5)
        mae = float(mean_absolute_error(yt, yp))
        r2 = float(r2_score(yt, yp))
        report_lines.extend(
            [
                "",
                "## Test Metrics",
                "",
                f"- Test RMSE: `{rmse:.6e}`",
                f"- Test MAE: `{mae:.6e}`",
                f"- Test R2: `{r2:.6f}`",
            ]
        )

        plt = _get_pyplot()
        fig, ax = plt.subplots(figsize=(7.0, 6.2))
        ax.scatter(yt, yp, alpha=0.85, color="#1f77b4")
        min_v = min(min(yt), min(yp))
        max_v = max(max(yt), max(yp))
        ax.plot([min_v, max_v], [min_v, max_v], linestyle="--", color="black", linewidth=1)
        for i in valid_metric_idx:
            label = (filtered_rows[i].get(args.id_col) or "").strip()
            if label:
                ax.annotate(label, (y_true[i], y_pred[i]), fontsize=8, alpha=0.8, xytext=(4, 4), textcoords="offset points")
        ax.set_title("Parity Plot (Test)")
        ax.set_xlabel("True erosion yield")
        ax.set_ylabel("Predicted erosion yield")
        ax.grid(True, linestyle="--", alpha=0.3)
        metrics_text = f"RMSE={rmse:.3e}\nMAE={mae:.3e}\nR2={r2:.3f}"
        ax.text(0.03, 0.97, metrics_text, transform=ax.transAxes, va="top", ha="left", bbox={"facecolor": "white", "alpha": 0.85})
        fig.tight_layout()
        fig.savefig(plot_path, dpi=180)
        plt.close(fig)
        report_lines.extend(["", "## Parity Plot", "", f"- ![parity_plot_test](parity_plot_test.png)"])
    else:
        report_lines.extend(
            [
                "",
                "## Test Metrics",
                "",
                "- No valid target values were available in input rows, so RMSE/MAE/R2 were not computed.",
            ]
        )

    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(f"Wrote combined predictions: {output_path}")
    print(f"Wrote individual predictions to: {individual_dir}")
    print(f"Wrote test report: {report_path}")
    if valid_metric_idx:
        print(f"Wrote parity plot: {plot_path}")


if __name__ == "__main__":
    main()
