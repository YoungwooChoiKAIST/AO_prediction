"""LOOCV experiment harness for AO erosion-yield regression.

Explores the performance-improvement ideas requested for the small AO dataset,
WITHOUT relying on chemical-formula-derived features (so the methodology
generalises to composition/chemistry-unknown materials):

  1. Merge train + test into one labelled pool (~46 polymers) and score with
     Leave-One-Out CV (more stable than 25-fold RepeatedKFold at n=46).
  2. Cut dimensionality: drop the 3 chemistry features (Atomic mass, Vr, VSigma)
     and the 3 algebraically-derived ones (Specific Strength = UTS/Density,
     Volumetric Heat Capacity = Density*cp, Thermal Diffusivity = k/(rho*cp)).
  3. Feature-selection sweep (SelectKBest inside the CV pipeline; no leakage).
  4. Add Gaussian Process and Kernel Ridge learners alongside the linear/tree
     baselines.
  5. Reconsider the blend on OOF/LOOCV rather than the 7-point test set.

Target is modelled as log10(y). R^2 is reported both in log space (the modelling
space, the primary metric) and in linear space.

Usage:  python scripts/experiment_loocv.py
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import ElasticNetCV, LassoCV, RidgeCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, LeaveOneOut, cross_val_predict
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]
TARGET = "MISSE-2 erosion yield (cm^3/atom)"
ID = "Abbrev"
SEED = 42

# Volume Resistivity spans 1e6..1e18 -> log-compress before scaling.
LOG_FEATURES = {"Volume Resistivity [ohm-cm]"}

CHEM_FEATURES = [
    "Atomic mass units [g/mole]",
    "Volume per repeat unit [cm3]",
    "Minimum volume of atoms in repeat unit [cm3]",
]
DERIVED_FEATURES = [  # algebraically redundant with base measurable properties
    "Specific Strength [kN-m/kg]",       # = UTS / Density
    "Volumetric Heat Capacity [MJ/m3-K]",  # = Density * Specific Heat
    "Thermal Diffusivity [mm2/s]",       # = k / (Density * Specific Heat)
]
LEAN_FEATURES = [
    "Density [g/cm3]",
    "Mass fraction of polymer that is ash",
    "Tensile Modulus [GPa]",
    "Dielectric Constant",
    "Thermal Conductivity [W/m-K]",
    "Refractive Index",
    "Volume Resistivity [ohm-cm]",
    "Oxygen Index [%]",
    "Glass Transition Temp, Tg [°C]",
    "Outgassing - Total Mass Loss [%]",
    "CTE, linear [µm/m-°C]",
    "Ultimate Tensile Strength [MPa]",
    "Specific Heat Capacity [J/kg-K]",
]
ALL19 = LEAN_FEATURES + DERIVED_FEATURES + CHEM_FEATURES  # original full set
NOCHEM16 = LEAN_FEATURES + DERIVED_FEATURES


def load_merged() -> pd.DataFrame:
    train = pd.read_csv(ROOT / "properties_database_STAR_MISSE2_Filtered_nonx.csv",
                        encoding="utf-8-sig")
    test = pd.read_csv(ROOT / "test.csv", encoding="utf-8-sig")
    df = pd.concat([train, test], ignore_index=True)
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df[df[TARGET].notna()].reset_index(drop=True)
    return df


def build_xy(df: pd.DataFrame, features: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    X = df[features].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    # log-compress heavy-tailed columns
    for i, f in enumerate(features):
        if f in LOG_FEATURES:
            col = X[:, i]
            col = np.where(col > 0, np.log10(col), np.nan)
            X[:, i] = col
    y = np.log10(df[TARGET].to_numpy(dtype=float))  # model in log10 space
    return X, y


def make_models(k: int) -> Dict[str, object]:
    """Return estimators (operate on already-selected/scaled features)."""
    inner = KFold(n_splits=5, shuffle=True, random_state=SEED)
    kernel = (ConstantKernel(1.0, (1e-3, 1e3))
              * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e3))
              + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 1e1)))
    krr = GridSearchCV(
        KernelRidge(kernel="rbf"),
        {"alpha": np.logspace(-4, 1, 6), "gamma": np.logspace(-3, 1, 9)},
        cv=inner, scoring="neg_root_mean_squared_error",
    )
    svr = GridSearchCV(
        SVR(kernel="rbf"),
        {"C": np.logspace(-1, 3, 5), "gamma": np.logspace(-3, 0, 4),
         "epsilon": [0.01, 0.05, 0.1]},
        cv=inner, scoring="neg_root_mean_squared_error",
    )
    return {
        "RidgeCV": RidgeCV(alphas=np.logspace(-6, 6, 61)),
        "LassoCV": LassoCV(alphas=np.logspace(-6, 2, 61), cv=inner, max_iter=100000,
                           random_state=SEED),
        "ElasticNetCV": ElasticNetCV(l1_ratio=[0.2, 0.5, 0.8, 0.95], cv=inner,
                                     max_iter=100000, random_state=SEED),
        "KernelRidge(RBF)": krr,
        "SVR(RBF)": svr,
        "GPR": GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                        n_restarts_optimizer=3, alpha=1e-6,
                                        random_state=SEED),
        "KNN": KNeighborsRegressor(n_neighbors=5, weights="distance"),
        "RandomForest": RandomForestRegressor(n_estimators=300, random_state=SEED),
        "GradBoost": GradientBoostingRegressor(n_estimators=200, learning_rate=0.05,
                                               max_depth=2, random_state=SEED),
    }


def make_pipeline(estimator: object, k: int, n_features: int) -> Pipeline:
    steps = [("imputer", SimpleImputer(strategy="median")),
             ("scaler", StandardScaler())]
    if k < n_features:
        steps.append(("select", SelectKBest(f_regression, k=k)))
    steps.append(("model", estimator))
    return Pipeline(steps)


def loocv_scores(X: np.ndarray, y: np.ndarray, estimator: object, k: int) -> Dict[str, float]:
    pipe = make_pipeline(clone(estimator), k, X.shape[1])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        warnings.filterwarnings("ignore", category=UserWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        pred_log = cross_val_predict(pipe, X, y, cv=LeaveOneOut(), n_jobs=-1)
    r2_log = r2_score(y, pred_log)
    rmse_log = float(np.sqrt(mean_squared_error(y, pred_log)))
    y_lin = np.power(10.0, y)
    pred_lin = np.power(10.0, pred_log)
    r2_lin = r2_score(y_lin, pred_lin)
    return {"r2_log": r2_log, "rmse_log": rmse_log, "r2_lin": r2_lin,
            "pred_log": pred_log}


def run_table(df: pd.DataFrame, features: List[str], ks: List[int], label: str,
              models_subset: List[str] | None = None) -> pd.DataFrame:
    X, y = build_xy(df, features)
    rows = []
    print(f"\n{'='*88}\n[{label}]  n={len(y)} rows, {X.shape[1]} candidate features")
    print(f"{'model':18s} " + " ".join(f"k={k:<2d} R2log" for k in ks))
    for mname in (models_subset or list(make_models(max(ks)).keys())):
        cells = []
        for k in ks:
            est = make_models(k)[mname]
            s = loocv_scores(X, y, est, k)
            cells.append(s["r2_log"])
            rows.append({"set": label, "model": mname, "k": k,
                         "r2_log": s["r2_log"], "rmse_log": s["rmse_log"],
                         "r2_lin": s["r2_lin"]})
        print(f"{mname:18s} " + " ".join(f"{c:8.3f}" for c in cells))
    return pd.DataFrame(rows)


def loocv_pred_log(df: pd.DataFrame, features: List[str], estimator: object, k: int) -> np.ndarray:
    X, y = build_xy(df, features)
    return loocv_scores(X, y, estimator, k)["pred_log"]


def main() -> None:
    df = load_merged()
    print(f"Merged labelled polymers: {len(df)}  "
          f"(target range {df[TARGET].min():.2e} .. {df[TARGET].max():.2e})")

    # 1) Dimensionality: full 19 vs no-chem 16 vs lean 13, at full k.
    frames = []
    frames.append(run_table(df, ALL19, [len(ALL19)], "ALL-19 (incl. chem+derived)"))
    frames.append(run_table(df, NOCHEM16, [len(NOCHEM16)], "NO-CHEM-16 (drop 3 chem)"))
    # 2+3+4) Lean set with feature-selection sweep + all learners.
    frames.append(run_table(df, LEAN_FEATURES, [6, 7, 8, 10, 13], "LEAN-13 (drop chem+derived)"))

    results = pd.concat(frames, ignore_index=True)

    # ---- Best single models on the lean set
    lean = results[results["set"].str.startswith("LEAN")]
    best = lean.sort_values("r2_log", ascending=False).head(8)
    print(f"\n{'='*88}\nTop LOOCV configs on LEAN-13 (by log-space R^2):")
    print(f"{'model':18s} {'k':>3s} {'R2_log':>8s} {'RMSE_log':>9s} {'R2_lin':>8s}")
    for _, r in best.iterrows():
        print(f"{r['model']:18s} {int(r['k']):3d} {r['r2_log']:8.3f} "
              f"{r['rmse_log']:9.3f} {r['r2_lin']:8.3f}")

    # 5) Reconsider the blend: average log-preds of the strongest complementary
    #    learners, evaluated by LOOCV (each base is itself LOOCV-predicted).
    print(f"\n{'='*88}\nBlend study (LOOCV log-space R^2), LEAN-13:")
    X, y = build_xy(df, LEAN_FEATURES)
    base_choices = {
        "GPR@k=8": ("GPR", 8),
        "KRR@k=8": ("KernelRidge(RBF)", 8),
        "Ridge@k=8": ("RidgeCV", 8),
        "SVR@k=8": ("SVR(RBF)", 8),
    }
    base_preds: Dict[str, np.ndarray] = {}
    for tag, (mname, k) in base_choices.items():
        base_preds[tag] = loocv_scores(X, y, make_models(k)[mname], k)["pred_log"]
        print(f"  base {tag:12s} R2_log={r2_score(y, base_preds[tag]):.3f}")

    combos = [
        ["GPR@k=8", "Ridge@k=8"],
        ["GPR@k=8", "KRR@k=8"],
        ["GPR@k=8", "KRR@k=8", "Ridge@k=8"],
        ["GPR@k=8", "KRR@k=8", "Ridge@k=8", "SVR@k=8"],
    ]
    for combo in combos:
        blend = np.mean([base_preds[t] for t in combo], axis=0)
        r2l = r2_score(y, blend)
        r2lin = r2_score(np.power(10.0, y), np.power(10.0, blend))
        print(f"  blend {'+'.join(t.split('@')[0] for t in combo):28s} "
              f"R2_log={r2l:.3f}  R2_lin={r2lin:.3f}")

    results.to_csv(ROOT / "runs" / "loocv_experiment_results.csv", index=False)
    print(f"\nSaved: runs/loocv_experiment_results.csv")


if __name__ == "__main__":
    main()
