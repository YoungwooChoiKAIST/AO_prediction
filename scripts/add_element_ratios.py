"""
Add element-ratio columns (relative to carbon) to a properties CSV.

Parses the ``Formula`` column of each row and appends five numeric columns:

    H/C ratio, O/C ratio, N/C ratio, F/C ratio, Other/C ratio

where "Other" is the sum of every element that is not C/H/O/N/F (e.g. S, Cl).
Ratios are counts divided by the carbon count. Example:

    PI (Kapton HN)  C22H10O5N2  ->  H/C=10/22, O/C=5/22, N/C=2/22, F/C=0, Other/C=0

Rows with an empty/absent formula (or with no carbon) get blank ratios, which the
training pipeline imputes with the training median.

Usage
-----
    python scripts/add_element_ratios.py                       # both default CSVs
    python scripts/add_element_ratios.py --files test.csv      # specific file(s)
    python scripts/add_element_ratios.py --files a.csv b.csv --formula_col Formula
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Dict, List, Optional

# One element token = an uppercase letter, an optional lowercase letter, then an
# optional integer count ("C", "Cl", "C22", "H10", ...).
_TOKEN = re.compile(r"([A-Z][a-z]?)(\d*)")

NEW_COLS: List[str] = ["H/C ratio", "O/C ratio", "N/C ratio", "F/C ratio", "Other/C ratio"]
DEFAULT_FILES = ["properties_database_STAR_MISSE2_Filtered_nonx.csv", "test.csv"]


def parse_formula(formula: Optional[str]) -> Optional[Dict[str, int]]:
    """Return an element -> count dict, or None if the formula is empty."""
    formula = (formula or "").strip()
    if not formula:
        return None
    counts: Dict[str, int] = {}
    matched_len = 0
    for m in _TOKEN.finditer(formula):
        el, num = m.group(1), m.group(2)
        counts[el] = counts.get(el, 0) + (int(num) if num else 1)
        matched_len += len(m.group(0))
    # Sanity check: the tokens should cover the whole (whitespace-free) formula.
    if matched_len != len(formula.replace(" ", "")):
        raise ValueError(f"Could not fully parse formula: {formula!r}")
    return counts


def element_ratios(counts: Dict[str, int]) -> Optional[List[float]]:
    """Ratios [H, O, N, F, Other] / C, or None if there is no carbon."""
    c = counts.get("C", 0)
    if c == 0:
        return None
    h = counts.get("H", 0)
    o = counts.get("O", 0)
    n = counts.get("N", 0)
    f = counts.get("F", 0)
    other = sum(v for k, v in counts.items() if k not in ("C", "H", "O", "N", "F"))
    return [h / c, o / c, n / c, f / c, other / c]


def process_file(path: Path, formula_col: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)
    if formula_col not in fieldnames:
        raise ValueError(f"'{formula_col}' column not found in {path} (have: {fieldnames})")

    # Insert the new columns right after the formula column (idempotent).
    insert_at = fieldnames.index(formula_col) + 1
    for col in NEW_COLS:
        if col in fieldnames:
            fieldnames.remove(col)
    for offset, col in enumerate(NEW_COLS):
        fieldnames.insert(insert_at + offset, col)

    n_filled, n_blank = 0, 0
    for row in rows:
        counts = parse_formula(row.get(formula_col))
        ratios = element_ratios(counts) if counts else None
        if ratios is None:
            for col in NEW_COLS:
                row[col] = ""
            n_blank += 1
        else:
            for col, val in zip(NEW_COLS, ratios):
                row[col] = f"{val:.6g}"
            n_filled += 1

    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[OK] {path.name}: added {NEW_COLS} "
          f"({n_filled} rows with ratios, {n_blank} blank/no-formula).")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--files", nargs="+", default=DEFAULT_FILES,
                   help=f"CSV file(s) to update (default: {DEFAULT_FILES}).")
    p.add_argument("--formula_col", default="Formula",
                   help="Name of the chemical-formula column (default: Formula).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    for f in args.files:
        process_file(Path(f), args.formula_col)


if __name__ == "__main__":
    main()
