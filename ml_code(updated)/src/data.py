from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


@dataclass
class Dataset:
    feature_names: List[str]
    X: List[List[float]]
    y: List[float]
    missing_by_feature: Dict[str, int]
    n_rows: int


def _to_float(value: str) -> float | None:
    value = (value or "").strip()
    if value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def load_dataset(data_path: str, target_col: str) -> Dataset:
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")

    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        if target_col not in fieldnames:
            raise ValueError(
                f"Target column '{target_col}' not in CSV header. Available: {fieldnames}"
            )

        rows = list(reader)

    if len(rows) < 10:
        raise ValueError("Dataset is too small; expected at least 10 rows for CV.")

    numeric_candidate_cols: List[str] = []
    for col in fieldnames:
        if col == target_col:
            continue
        non_empty = [r.get(col, "").strip() for r in rows if (r.get(col, "").strip() != "")]
        if not non_empty:
            continue
        convertible = sum(1 for v in non_empty if _to_float(v) is not None)
        if convertible / len(non_empty) >= 0.9:
            numeric_candidate_cols.append(col)

    if not numeric_candidate_cols:
        raise ValueError("No numeric feature columns were detected.")

    X: List[List[float]] = []
    y: List[float] = []
    missing_by_feature = {c: 0 for c in numeric_candidate_cols}

    for row in rows:
        y_val = _to_float(row.get(target_col, ""))
        if y_val is None:
            continue

        feature_row: List[float] = []
        for col in numeric_candidate_cols:
            v = _to_float(row.get(col, ""))
            if v is None:
                missing_by_feature[col] += 1
                feature_row.append(float("nan"))
            else:
                feature_row.append(v)
        X.append(feature_row)
        y.append(y_val)

    if not X:
        raise ValueError("No valid rows after filtering missing target values.")

    return Dataset(
        feature_names=numeric_candidate_cols,
        X=X,
        y=y,
        missing_by_feature=missing_by_feature,
        n_rows=len(X),
    )
