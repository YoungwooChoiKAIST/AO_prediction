"""Compute and audit polymer repeat-unit volume features.

Two columns in the property database are derived quantities that can be
recomputed from the repeat-unit chemical formula, molar mass and density:

* ``Volume per repeat unit [cm3]`` (Vr) -- the actual volume occupied by one
  repeat unit: ``Vr = MW / (rho * N_A)``.
* ``Minimum volume of atoms in repeat unit [cm3]`` (V_sigma) -- the summed
  hard-sphere volume of every atom in the repeat unit, each atom sized by its
  covalent radius: ``V_sigma = sum_i (4/3) * pi * r_i**3``.

The covalent radii below were validated by reproducing the known-good rows of
``properties_database_STAR_MISSE2_Filtered_nonx.csv`` (PE, PMMA, PTFE, PSU,
PAN, ... all match to 3 significant figures).

Usage:
    python scripts/compute_repeat_unit_volumes.py --csv <file> [--write]

Without ``--write`` the script only reports discrepancies. With ``--write`` it
rewrites the two columns from the formula/MW/density (and fills a blank Formula
column from the built-in repeat-unit map when possible).
"""
from __future__ import annotations

import argparse
import math
import re
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

N_A = 6.02214076e23  # 1/mol

# Single-bond covalent radii in angstrom. Validated against the good rows of the
# training database (see module docstring).
COVALENT_RADII_A: Dict[str, float] = {
    "H": 0.37,
    "C": 0.77,
    "N": 0.75,
    "O": 0.73,
    "F": 0.71,
    "Cl": 0.99,
    "S": 1.02,
}

ATOMIC_MASS: Dict[str, float] = {
    "H": 1.008,
    "C": 12.011,
    "N": 14.007,
    "O": 15.999,
    "F": 18.998,
    "Cl": 35.45,
    "S": 32.06,
}

# Repeat-unit formulas for polymers whose Formula cell is blank. Each was
# validated so that the formula mass matches the stored "Atomic mass units
# [g/mole]" to <1%. Zenimid is left out: its stored MW (294.22) does not match
# a standard BPDA polyimide repeat unit, so its formula needs confirmation.
FORMULA_BY_ABBREV: Dict[str, str] = {
    "PPS": "C6H4S",
    "PEKK": "C19H12O3",
    "Parylene C": "C8H7Cl",
    "Parylene N": "C8H8",
    "Kapton XC": "C22H10N2O5",
    "PI (Kapton E)": "C22H10N2O5",
    "PMP": "C6H12",
    "PEN": "C14H10O4",
    "PI Vespel": "C22H10N2O5",
    "PVC": "C2H3Cl",
    "PVOH": "C2H4O",
}

COL_VR = "Volume per repeat unit [cm3]"
COL_VSIGMA = "Minimum volume of atoms in repeat unit [cm3]"
COL_MW = "Atomic mass units [g/mole]"
COL_RHO = "Density [g/cm3]"
COL_FORMULA = "Formula"
COL_ABBREV = "Abbrev"

FLAG_TOL = 0.25  # relative-error threshold for flagging a stored value


def parse_formula(formula: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for element, num in re.findall(r"([A-Z][a-z]?)(\d*)", formula or ""):
        if not element:
            continue
        counts[element] = counts.get(element, 0) + (int(num) if num else 1)
    return counts


def formula_mass(counts: Dict[str, int]) -> float:
    return sum(ATOMIC_MASS[el] * n for el, n in counts.items())


def v_sigma_cm3(counts: Dict[str, int]) -> float:
    total = 0.0
    for element, n in counts.items():
        r_cm = COVALENT_RADII_A[element] * 1e-8  # angstrom -> cm
        total += n * (4.0 / 3.0) * math.pi * r_cm ** 3
    return total


def v_r_cm3(mw_g_per_mol: float, density_g_per_cm3: float) -> float:
    return mw_g_per_mol / (density_g_per_cm3 * N_A)


def _num(value) -> Optional[float]:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def _rel_err(calc: Optional[float], stored: Optional[float]) -> Optional[float]:
    if calc is None or stored is None or stored == 0:
        return None
    return abs(calc - stored) / abs(stored)


def resolve_formula(row: pd.Series) -> str:
    raw = row.get(COL_FORMULA)
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    abbrev = str(row.get(COL_ABBREV, "")).strip().rstrip("®").strip()
    return FORMULA_BY_ABBREV.get(abbrev, "")


def audit(csv_path: Path, write: bool) -> None:
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    print(f"\n=== {csv_path.name} ({len(df)} rows) ===")
    header = f"{'Abbrev':16s} {'formula':14s} {'Vsig stored':>12s} {'Vsig calc':>12s} {'err':>7s}   {'Vr stored':>11s} {'Vr calc':>11s} {'err':>7s}"
    print(header)

    review: list[str] = []
    fixes: list[str] = []

    for i, row in df.iterrows():
        abbrev = str(row.get(COL_ABBREV, "")).strip()
        formula = resolve_formula(row)
        counts = parse_formula(formula)

        mw_formula = formula_mass(counts) if counts else None
        mw_stored = _num(row.get(COL_MW))
        rho = _num(row.get(COL_RHO))

        # Vr uses the material's tabulated molar mass (falls back to formula mass).
        mw_for_vr = mw_stored if mw_stored is not None else mw_formula
        vsig_calc = v_sigma_cm3(counts) if counts else None
        vr_calc = v_r_cm3(mw_for_vr, rho) if (mw_for_vr is not None and rho) else None

        vsig_stored = _num(row.get(COL_VSIGMA))
        vr_stored = _num(row.get(COL_VR))

        e_sig = _rel_err(vsig_calc, vsig_stored)
        e_vr = _rel_err(vr_calc, vr_stored)

        # Confidence gate: only trust the computed volumes when the formula mass
        # agrees with the tabulated molar mass (guards against a mistyped formula
        # such as AF's C190F352, whose mass is ~10x its stored MW).
        confident = (
            mw_formula is not None and mw_stored is not None
            and abs(mw_formula - mw_stored) / mw_stored < 0.01
        )

        def fmt(x):
            return f"{x:.3e}" if isinstance(x, float) else f"{'-':>9}"

        def fmt_err(e):
            if e is None:
                return f"{'-':>6}"
            mark = "!" if e > FLAG_TOL else " "
            return f"{e*100:5.1f}%{mark}"

        print(f"{abbrev[:16]:16s} {(formula or '-')[:14]:14s} "
              f"{fmt(vsig_stored):>12} {fmt(vsig_calc):>12} {fmt_err(e_sig)}   "
              f"{fmt(vr_stored):>11} {fmt(vr_calc):>11} {fmt_err(e_vr)}")

        # Track rows that look wrong but can't be auto-fixed with confidence.
        flagged = (e_sig is not None and e_sig > FLAG_TOL) or (e_vr is not None and e_vr > FLAG_TOL)
        if not confident:
            if counts and mw_stored is not None and mw_formula is not None \
                    and abs(mw_formula - mw_stored) / mw_stored >= 0.01:
                review.append(f"{abbrev}: formula mass {mw_formula:.1f} != stored MW {mw_stored:.1f} "
                              f"-- formula likely mistyped; stored volumes left untouched")
            elif not counts and vsig_stored is not None:
                review.append(f"{abbrev}: no repeat-unit formula -- VSigma cannot be verified/computed; "
                              f"please supply the formula" +
                              (f" (Vr also off {e_vr*100:.0f}% vs MW/density)" if flagged else ""))

        if write and confident:
            if formula and not (isinstance(row.get(COL_FORMULA), str) and row[COL_FORMULA].strip()):
                df.at[i, COL_FORMULA] = formula
            if vsig_calc is not None and (vsig_stored is None or (e_sig or 0) > FLAG_TOL):
                df.at[i, COL_VSIGMA] = f"{vsig_calc:.6e}"
                fixes.append(f"{abbrev}: VSigma {fmt(vsig_stored)} -> {vsig_calc:.3e}")
            if vr_calc is not None and (vr_stored is None or (e_vr or 0) > FLAG_TOL):
                df.at[i, COL_VR] = f"{vr_calc:.6e}"
                fixes.append(f"{abbrev}: Vr {fmt(vr_stored)} -> {vr_calc:.3e}")

    if review:
        print("\n-- NEEDS REVIEW (not auto-fixed) --")
        for msg in review:
            print(f"  * {msg}")

    if write:
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        print("\n-- APPLIED FIXES --")
        for msg in fixes:
            print(f"  * {msg}")
        print(f"[written] -> {csv_path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", required=True, help="CSV file to audit / fix.")
    p.add_argument("--write", action="store_true",
                   help="Rewrite Vr and V_sigma columns (and fill blank formulas).")
    args = p.parse_args()
    audit(Path(args.csv), write=args.write)


if __name__ == "__main__":
    main()
