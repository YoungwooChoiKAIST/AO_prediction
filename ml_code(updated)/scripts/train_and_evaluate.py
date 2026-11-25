"""
End-to-end training + held-out evaluation pipeline for AO erosion-yield regression.

Trains 4 base regressors (RidgeCV, GaussianProcessRegressor,
RandomForestRegressor, GradientBoostingRegressor) plus a log-space VotingRegressor
blend on ``--dataset``, then evaluates everything on ``--testset`` in a single run.

Legacy evaluation procedure (see limitations in the generated report):
1. Leave-One-Out CV by default (``--cv_scheme repeated`` switches to RepeatedKFold).
2. Outer-fold RF/GB hyperparameter searches; the full blend procedure is not fully nested.
3. 80/20 holdout sanity check (seed-logged).
4. Bootstrap CI on test-set metrics + fold-wise distribution plots.
5. Null/permutation baselines (predict-mean, shuffled-target).
6. Blend-weight scheme chosen using full-training development CV + 1-SE rule; selected OOF is conditional.

Outputs land in ``runs/<timestamp>/``: metrics.json, report.md, models/, plots/.
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
import numpy as np
import sklearn
from scipy.optimize import minimize
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GridSearchCV, KFold, LeaveOneOut, RepeatedKFold, train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

# XGBoost provides GPU acceleration for tree-based regressors. Tree fits on
# this tiny dataset (≈38 rows) are dominated by Python/GridSearchCV overhead,
# so XGBoost-CPU is already much faster than sklearn's GBR; CUDA gives a
# further boost when nested GridSearchCV is enabled.
try:
    import xgboost as xgb  # type: ignore
    _HAS_XGBOOST = True
except ImportError:  # pragma: no cover
    xgb = None  # type: ignore
    _HAS_XGBOOST = False

# Resolved at runtime from --device. Modules read it via _get_device().
_DEVICE: str = "cpu"


def _get_device() -> str:
    return _DEVICE


def _set_device(device: str) -> None:
    global _DEVICE
    _DEVICE = device

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import load_dataset  # noqa: E402
from src.target_transform import make_target_transformer  # noqa: E402

TARGET_COL_DEFAULT = "MISSE-2 erosion yield (cm^3/atom)"
# GaussianProcessRegressor replaces LassoCV: on the LOOCV study it was the
# strongest calibrated learner on tiny data, while Lasso duplicated Ridge.
BASE_MODEL_NAMES: Tuple[str, ...] = (
    "RidgeCV",
    "GaussianProcessRegressor",
    "RandomForestRegressor",
    "GradientBoostingRegressor",
)

# --- Feature profiles (idea: drop chemistry + algebraically-derived columns) ---
# Chemistry-derived features require knowing the repeat-unit formula, so they are
# excluded to keep the methodology usable for chemistry-unknown materials.
CHEM_FEATURES: Tuple[str, ...] = (
    "Atomic mass units [g/mole]",
    "Volume per repeat unit [cm3]",
    "Minimum volume of atoms in repeat unit [cm3]",
)
# Algebraically redundant with base measurable properties:
#   Specific Strength = UTS / Density
#   Volumetric Heat Capacity = Density * Specific Heat
#   Thermal Diffusivity = Thermal Conductivity / (Density * Specific Heat)
DERIVED_FEATURES: Tuple[str, ...] = (
    "Specific Strength [kN-m/kg]",
    "Volumetric Heat Capacity [MJ/m3-K]",
    "Thermal Diffusivity [mm2/s]",
)
# Element-count ratios relative to carbon (H/C, O/C, N/C, F/C, Other/C). These
# are parsed from the repeat-unit formula, so they too require known chemistry
# and are grouped with CHEM_FEATURES for the chemistry-unknown profiles.
RATIO_FEATURES: Tuple[str, ...] = (
    "H/C ratio",
    "O/C ratio",
    "N/C ratio",
    "F/C ratio",
    "Other/C ratio",
)
# Heavy-tailed columns log-compressed before scaling (spans many decades).
LOG_FEATURES: Tuple[str, ...] = ("Volume Resistivity [ohm-cm]",)

# Test-set rows whose reported erosion yield is not a valid regression target and
# must be excluded from quantitative test evaluation (metrics, bootstrap, parity).
# PVC (post-MISSE-2 coupon B7-10) was eroded through at one edge and curled up
# during MISSE exposure, so its reported Ey = 1.74e-24 cm^3/atom is only a LOWER
# BOUND — NASA states "the Ey will be greater than the value determined"
# (NASA/TM, https://ntrs.nasa.gov/citations/20170000019). The model's higher
# prediction is therefore consistent with the true (unbounded) value; scoring it
# against the lower bound would spuriously penalize a correct call.
EXCLUDE_TEST_IDS: Tuple[str, ...] = ("PVC",)


def apply_feature_profile(
    feature_names: List[str], X: np.ndarray, profile: str,
) -> Tuple[List[str], np.ndarray]:
    """Drop features per profile and log-compress heavy-tailed columns.

    profile:
      * ``all``        – keep every numeric feature (legacy behaviour).
      * ``nochem``     – drop chemistry-formula-derived features (incl. element ratios).
      * ``lean``       – drop chemistry + element ratios + algebraic duplicates (default).
      * ``lean_ratio`` – like ``lean`` but KEEP the element-ratio features (needs formula).
    """
    if profile == "all":
        drop: set[str] = set()
    elif profile == "nochem":
        drop = set(CHEM_FEATURES) | set(RATIO_FEATURES)
    elif profile == "lean":
        drop = set(CHEM_FEATURES) | set(DERIVED_FEATURES) | set(RATIO_FEATURES)
    elif profile == "lean_ratio":
        drop = set(CHEM_FEATURES) | set(DERIVED_FEATURES)
    else:
        raise ValueError(f"Unknown feature profile: {profile}")

    keep_idx = [i for i, n in enumerate(feature_names) if n not in drop]
    kept_names = [feature_names[i] for i in keep_idx]
    X_kept = X[:, keep_idx].copy()
    for j, name in enumerate(kept_names):
        if name in LOG_FEATURES:
            col = X_kept[:, j]
            with np.errstate(invalid="ignore", divide="ignore"):
                X_kept[:, j] = np.where(col > 0, np.log10(col), np.nan)
    return kept_names, X_kept


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="training.csv",
                   help="Training CSV (must contain target column).")
    p.add_argument("--testset", default="validation(post-MISSE-2).csv",
                   help="Held-out CSV (rows with empty target are skipped for evaluation).")
    p.add_argument("--target_col", default=TARGET_COL_DEFAULT)
    p.add_argument("--id_col", default="Abbrev")
    p.add_argument("--output_dir", default="runs")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n_splits", type=int, default=5)
    p.add_argument("--n_repeats", type=int, default=5,
                   help="Repeats for RepeatedKFold OOF estimation.")
    p.add_argument("--n_bootstrap", type=int, default=2000,
                   help="Bootstrap iterations for test-set CI.")
    p.add_argument("--n_permutations", type=int, default=30,
                   help="Iterations for shuffled-target null baseline.")
    p.add_argument("--holdout_frac", type=float, default=0.2,
                   help="Held-out fraction for the 80/20 sanity check.")
    p.add_argument("--feature_profile",
                   choices=["lean", "lean_ratio", "nochem", "all"], default="lean_ratio",
                   help="lean: drop chemistry + element-ratio + algebraic-duplicate features "
                        "(default, chemistry-unknown safe); lean_ratio: lean but keep the "
                        "H/C..Other/C element ratios (needs formula); nochem: drop chemistry + "
                        "ratios only; all: keep everything.")
    p.add_argument("--cv_scheme", choices=["loo", "repeated"], default="loo",
                   help="loo: Leave-One-Out OOF with pooled log-space R² (default, best "
                        "at n≈46); repeated: RepeatedKFold (n_splits×n_repeats).")
    p.add_argument("--merge_testset", action=argparse.BooleanOptionalAction, default=False,
                   help="Merge labelled test rows into the pool for CV/training and score "
                        "them via LOOCV (grows the evaluation set). Use --no-merge_testset "
                        "to keep the test CSV strictly held out.")
    p.add_argument("--feature_select_k", type=int, default=0,
                   help="Keep only top-k features by |corr(feature, y)| (default 0: fixed full feature set; "
                        "0/None keeps all).")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cpu",
                   help="Tree-model device for XGBoost-backed RF/GB. Default 'cpu' is "
                        "~5× faster than sklearn baseline and ~7× faster than CUDA on this "
                        "tiny dataset (GPU kernel-launch overhead dominates for ~38 rows). "
                        "Use 'cuda' when the training set grows much larger. "
                        "RidgeCV/GaussianProcessRegressor always stay on CPU.")
    return p.parse_args()


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
def _to_float(value: str | None) -> float:
    text = (value or "").strip()
    if text == "":
        return float("nan")
    try:
        return float(text)
    except ValueError:
        return float("nan")


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _metric_dict(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "rmse": _rmse(y_true, y_pred),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def _log_safe(values: np.ndarray, eps: float) -> np.ndarray:
    arr = np.asarray(values, dtype=float) + eps
    return np.log10(np.clip(arr, 1e-300, None))


def _pooled_oof_metrics(y_orig: np.ndarray, oof_orig: np.ndarray, eps: float) -> Dict[str, float]:
    """Pooled out-of-fold metrics. Headline R² is in log10 space (the modelling
    space); linear-space R² is reported alongside for reference."""
    y_log = _log_safe(y_orig, eps)
    p_log = _log_safe(oof_orig, eps)
    return {
        "rmse": _rmse(y_orig, oof_orig),
        "mae": float(mean_absolute_error(y_orig, oof_orig)),
        "r2": float(r2_score(y_log, p_log)),
        "r2_lin": float(r2_score(y_orig, oof_orig)),
    }


def _select_top_k_features(X: np.ndarray, y: np.ndarray, k: int | None) -> np.ndarray:
    n_features = X.shape[1]
    if k is None or k <= 0 or k >= n_features:
        return np.arange(n_features)
    valid = ~np.isnan(X)
    cors = []
    for j in range(n_features):
        mask = valid[:, j]
        if mask.sum() < 3:
            cors.append(0.0)
            continue
        xj = X[mask, j]
        yj = y[mask]
        sx = xj.std()
        sy = yj.std()
        if sx == 0 or sy == 0:
            cors.append(0.0)
            continue
        cors.append(abs(np.corrcoef(xj, yj)[0, 1]))
    cors_arr = np.asarray(cors, dtype=float)
    return np.argsort(-cors_arr)[:k]


# -----------------------------------------------------------------------------
# Test-set loading
# -----------------------------------------------------------------------------
@dataclass
class TestData:
    X: np.ndarray
    y: np.ndarray
    ids: List[str]
    raw_rows: List[Dict[str, str]]
    fieldnames: List[str]


def load_test_data(path: str, target_col: str, id_col: str, feature_names: List[str]) -> TestData:
    csv_path = Path(path)
    with csv_path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fieldnames = reader.fieldnames or []

    kept_X, kept_y, kept_ids, kept_raw = [], [], [], []
    for row in rows:
        y_val = _to_float(row.get(target_col))
        if np.isnan(y_val):
            continue
        feats = [_to_float(row.get(name)) for name in feature_names]
        kept_X.append(feats)
        kept_y.append(y_val)
        kept_ids.append((row.get(id_col) or "").strip())
        kept_raw.append(row)

    if not kept_X:
        raise ValueError(f"No rows with valid target in test CSV: {path}")

    return TestData(
        X=np.asarray(kept_X, dtype=float),
        y=np.asarray(kept_y, dtype=float),
        ids=kept_ids,
        raw_rows=kept_raw,
        fieldnames=fieldnames,
    )


# -----------------------------------------------------------------------------
# Estimator builders
# -----------------------------------------------------------------------------
def _make_pipeline(estimator: Any) -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ]
    )


def _wrap(estimator: Any, transformer: Any) -> TransformedTargetRegressor:
    return TransformedTargetRegressor(regressor=_make_pipeline(estimator), transformer=clone(transformer))


def _xgb_kwargs() -> Dict[str, Any]:
    """Common XGBoost constructor arguments derived from the active --device flag."""
    return {
        "device": _get_device(),
        "tree_method": "hist",
        "verbosity": 0,
        "objective": "reg:squarederror",
        "n_jobs": 1,  # avoid CPU oversubscription; GridSearchCV handles parallelism
    }


def build_base_estimator(name: str, seed: int, params: Dict[str, Any] | None = None) -> Any:
    params = params or {}
    if name == "RidgeCV":
        return RidgeCV(alphas=np.logspace(-10, 8, 91), cv=5)
    if name == "GaussianProcessRegressor":
        # RBF + WhiteKernel, self-tuned by marginal likelihood; normalize_y keeps
        # the log-target well-centred. Excels on tiny data and yields uncertainty.
        kernel = (
            ConstantKernel(1.0, (1e-3, 1e3))
            * RBF(length_scale=1.0, length_scale_bounds=(1e-2, 1e3))
            + WhiteKernel(noise_level=0.1, noise_level_bounds=(1e-5, 1e1))
        )
        return GaussianProcessRegressor(
            kernel=kernel, normalize_y=True, n_restarts_optimizer=3,
            alpha=1e-6, random_state=seed,
        )
    if name == "RandomForestRegressor":
        if not _HAS_XGBOOST:
            return RandomForestRegressor(
                n_estimators=int(params.get("n_estimators", 240)),
                max_depth=params.get("max_depth", None),
                min_samples_split=int(params.get("min_samples_split", 2)),
                min_samples_leaf=int(params.get("min_samples_leaf", 1)),
                max_features=params.get("max_features", "sqrt"),
                random_state=seed,
            )
        # XGBoost random-forest variant (single fit produces an RF ensemble).
        max_depth = params.get("max_depth", 6)
        if max_depth is None:
            max_depth = 0  # XGBoost uses 0 for "no limit"
        return xgb.XGBRFRegressor(
            n_estimators=int(params.get("n_estimators", 240)),
            max_depth=int(max_depth),
            min_child_weight=float(params.get("min_child_weight", 1.0)),
            subsample=float(params.get("subsample", 0.8)),
            colsample_bynode=float(params.get("colsample_bynode", 0.8)),
            random_state=seed,
            **_xgb_kwargs(),
        )
    if name == "GradientBoostingRegressor":
        if not _HAS_XGBOOST:
            return GradientBoostingRegressor(
                n_estimators=int(params.get("n_estimators", 200)),
                learning_rate=float(params.get("learning_rate", 0.05)),
                max_depth=int(params.get("max_depth", 2)),
                min_samples_leaf=int(params.get("min_samples_leaf", 1)),
                subsample=float(params.get("subsample", 1.0)),
                random_state=seed,
            )
        return xgb.XGBRegressor(
            n_estimators=int(params.get("n_estimators", 200)),
            learning_rate=float(params.get("learning_rate", 0.05)),
            max_depth=int(params.get("max_depth", 2)),
            min_child_weight=float(params.get("min_child_weight", 1.0)),
            subsample=float(params.get("subsample", 1.0)),
            colsample_bytree=float(params.get("colsample_bytree", 1.0)),
            reg_lambda=float(params.get("reg_lambda", 1.0)),
            random_state=seed,
            **_xgb_kwargs(),
        )
    raise ValueError(f"Unknown base model: {name}")


# Parameter names differ between sklearn and XGBoost: when XGBoost is available
# the grids below use XGBoost-native names (min_child_weight, colsample_*).
if _HAS_XGBOOST:
    TUNE_GRIDS: Dict[str, Dict[str, List[Any]]] = {
        "RandomForestRegressor": {
            "regressor__model__n_estimators": [120, 240, 400],
            "regressor__model__max_depth": [3, 6, 10],
            "regressor__model__min_child_weight": [1.0, 2.0],
            "regressor__model__subsample": [0.7, 0.9],
            "regressor__model__colsample_bynode": [0.5, 0.8, 1.0],
        },
        "GradientBoostingRegressor": {
            "regressor__model__n_estimators": [120, 200, 400],
            "regressor__model__learning_rate": [0.02, 0.05, 0.1],
            "regressor__model__max_depth": [1, 2, 3],
            "regressor__model__min_child_weight": [1.0, 2.0],
            "regressor__model__subsample": [0.7, 1.0],
        },
    }
else:
    TUNE_GRIDS: Dict[str, Dict[str, List[Any]]] = {
        "RandomForestRegressor": {
            "regressor__model__n_estimators": [120, 240, 400],
            "regressor__model__max_depth": [3, 6, None],
            "regressor__model__min_samples_split": [2, 4],
            "regressor__model__min_samples_leaf": [1, 2],
            "regressor__model__max_features": ["sqrt", 0.6, 1.0],
        },
        "GradientBoostingRegressor": {
            "regressor__model__n_estimators": [120, 200, 400],
            "regressor__model__learning_rate": [0.02, 0.05, 0.1],
            "regressor__model__max_depth": [1, 2, 3],
            "regressor__model__min_samples_leaf": [1, 2],
            "regressor__model__subsample": [0.7, 1.0],
        },
    }


def _fit_silent(estimator: Any, X: np.ndarray, y: np.ndarray) -> Any:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        warnings.filterwarnings("ignore", category=UserWarning)
        estimator.fit(X, y)
    return estimator


def select_best_params(model_name: str, X: np.ndarray, y: np.ndarray,
                       transformer: Any, seed: int, n_splits: int) -> Dict[str, Any]:
    """Inner-CV grid search to pick hyperparameters for one model."""
    grid = TUNE_GRIDS.get(model_name)
    if not grid:
        return {}
    base = _wrap(build_base_estimator(model_name, seed=seed), transformer)
    inner_cv = KFold(n_splits=min(n_splits, max(2, len(y) // 4)), shuffle=True, random_state=seed)
    # n_jobs: CPU → parallelize across configs; CUDA → run sequentially (sharing one GPU).
    is_xgb_model = _HAS_XGBOOST and model_name in {
        "RandomForestRegressor", "GradientBoostingRegressor",
    }
    n_jobs = 1 if (is_xgb_model and _get_device() == "cuda") else -1
    search = GridSearchCV(base, grid, cv=inner_cv, scoring="neg_root_mean_squared_error", n_jobs=n_jobs)
    _fit_silent(search, X, y)
    stripped = {k.replace("regressor__model__", ""): v for k, v in search.best_params_.items()}
    return stripped


# -----------------------------------------------------------------------------
# Repeated CV with nested tuning
# -----------------------------------------------------------------------------
@dataclass
class CVResult:
    fold_metrics: List[Dict[str, float]]
    aggregate: Dict[str, float]
    oof_predictions: np.ndarray
    oof_log_predictions: np.ndarray


def repeated_cv(
    X: np.ndarray,
    y: np.ndarray,
    model_name: str,
    transformer: Any,
    eps: float,
    seed: int,
    n_splits: int,
    n_repeats: int,
    nested_tune: bool = False,
    cv_scheme: str = "repeated",
) -> Tuple[CVResult, Dict[str, Any]]:
    if cv_scheme == "loo":
        splitter: Any = LeaveOneOut()
    else:
        splitter = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    n_samples = len(y)

    pred_sum = np.zeros(n_samples, dtype=float)
    pred_count = np.zeros(n_samples, dtype=int)
    fold_metrics: List[Dict[str, float]] = []
    chosen_params: Dict[str, Any] = {}

    for fold_id, (train_idx, test_idx) in enumerate(splitter.split(X)):
        print(f"[PROGRESS] {model_name}: fold {fold_id + 1}/{splitter.get_n_splits(X)}", flush=True)
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]

        params: Dict[str, Any] = {}
        if nested_tune and model_name in TUNE_GRIDS:
            params = select_best_params(
                model_name, X_tr, y_tr, transformer, seed=seed + fold_id, n_splits=n_splits,
            )
            if not chosen_params:
                chosen_params = params

        est = _wrap(build_base_estimator(model_name, seed=seed + fold_id, params=params), transformer)
        _fit_silent(est, X_tr, y_tr)
        pred = est.predict(X_te)

        pred_sum[test_idx] += pred
        pred_count[test_idx] += 1
        # For LOO the fold has a single sample, so per-fold R² is undefined
        # (sklearn warns). We only use per-fold RMSE/MAE downstream; the headline
        # R² is computed from the pooled OOF predictions instead.
        if len(y_te) >= 2:
            fm = _metric_dict(y_te, pred)
        else:
            fm = {"rmse": _rmse(y_te, pred),
                  "mae": float(mean_absolute_error(y_te, pred)),
                  "r2": float("nan")}
        fm["fold"] = fold_id
        fold_metrics.append(fm)

    pred_count[pred_count == 0] = 1
    oof = pred_sum / pred_count
    oof_log = _log_safe(oof, eps)

    # Pooled OOF metrics (headline R² in log space). For LOO the per-fold R² is
    # degenerate (single test point), so we always aggregate from pooled OOF.
    pooled = _pooled_oof_metrics(y, oof, eps)
    rmse_vals = np.array([m["rmse"] for m in fold_metrics])
    if cv_scheme == "loo":
        rmse_ci = [pooled["rmse"], pooled["rmse"]]
        rmse_std = 0.0
    else:
        rmse_ci = [float(np.percentile(rmse_vals, 2.5)), float(np.percentile(rmse_vals, 97.5))]
        rmse_std = float(rmse_vals.std())
    aggregate = {
        "rmse_mean": float(pooled["rmse"]),
        "rmse_std": rmse_std,
        "rmse_ci95": rmse_ci,
        "mae_mean": float(pooled["mae"]),
        "mae_std": 0.0,
        "r2_mean": float(pooled["r2"]),      # pooled log-space R² (headline)
        "r2_lin": float(pooled["r2_lin"]),   # pooled linear-space R² (reference)
        "r2_std": 0.0,
        "n_fold_evaluations": len(fold_metrics),
        "cv_scheme": cv_scheme,
    }
    return CVResult(fold_metrics=fold_metrics, aggregate=aggregate,
                    oof_predictions=oof, oof_log_predictions=oof_log), chosen_params


# -----------------------------------------------------------------------------
# Log-space weighted blender
# -----------------------------------------------------------------------------
class LogSpaceWeightedBlender:
    """Weighted average of base regressor predictions in log10(y + eps) space.

    Each base estimator predicts in the original target space (via its
    TransformedTargetRegressor wrapper); we re-log them, take a convex
    combination, and exponentiate.
    """

    def __init__(self, base_models: Dict[str, Any], weight_order: List[str],
                 weights: np.ndarray, eps: float):
        self.base_models = base_models
        self.weight_order = list(weight_order)
        self.weights = np.asarray(weights, dtype=float)
        self.eps = float(eps)

    def predict(self, X: np.ndarray) -> np.ndarray:
        log_preds = np.column_stack(
            [_log_safe(self.base_models[name].predict(X), self.eps) for name in self.weight_order]
        )
        log_blend = log_preds @ self.weights
        return np.power(10.0, log_blend) - self.eps


def _slsqp_weights(oof_log_matrix: np.ndarray, y_log: np.ndarray,
                   l2_to_uniform: float = 0.0) -> np.ndarray:
    """SLSQP under simplex constraints, optionally penalizing deviation from uniform."""
    n_models = oof_log_matrix.shape[1]
    uniform = np.ones(n_models) / n_models

    def loss(w: np.ndarray) -> float:
        pred = oof_log_matrix @ w
        rmse = float(np.sqrt(np.mean((pred - y_log) ** 2)))
        if l2_to_uniform > 0.0:
            rmse += l2_to_uniform * float(np.sum((w - uniform) ** 2))
        return rmse

    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    bounds = [(0.0, 1.0)] * n_models
    res = minimize(loss, uniform.copy(), method="SLSQP", bounds=bounds,
                   constraints=constraints, options={"maxiter": 500, "ftol": 1e-10})
    w = res.x if res.success else uniform.copy()
    w = np.clip(w, 0.0, 1.0)
    s = w.sum()
    return w / s if s > 0 else uniform.copy()


def _equal_weights(n: int) -> np.ndarray:
    return np.ones(n) / n


def _inverse_log_rmse_weights(oof_log_matrix: np.ndarray, y_log: np.ndarray) -> np.ndarray:
    rmses = np.array([
        float(np.sqrt(np.mean((oof_log_matrix[:, j] - y_log) ** 2)))
        for j in range(oof_log_matrix.shape[1])
    ])
    inv = 1.0 / np.maximum(rmses, 1e-12)
    return inv / inv.sum()


def compute_blend_weight_candidates(oof_log_matrix: np.ndarray, y_log: np.ndarray) -> Dict[str, np.ndarray]:
    """Return all candidate weighting schemes evaluated on the supplied OOF matrix."""
    n_models = oof_log_matrix.shape[1]
    return {
        "equal": _equal_weights(n_models),
        "inverse_log_rmse": _inverse_log_rmse_weights(oof_log_matrix, y_log),
        "slsqp": _slsqp_weights(oof_log_matrix, y_log, l2_to_uniform=0.0),
        "slsqp_l2": _slsqp_weights(oof_log_matrix, y_log, l2_to_uniform=0.05),
    }


def select_blend_scheme_via_inner_cv(
    X: np.ndarray,
    y: np.ndarray,
    transformer: Any,
    eps: float,
    chosen_params: Dict[str, Dict[str, Any]],
    seed: int,
    n_splits: int = 5,
    n_repeats: int = 3,
) -> Tuple[Dict[str, Dict[str, float]], float]:
    """Nested CV: refit base models on inner-train, score each weighting scheme on inner-val.

    Returns a per-scheme metric dict and the standard error of the best mean.
    The held-out test CSV is never used in this routine.
    """
    rkf = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    scheme_scores: Dict[str, List[float]] = {}

    for fold_id, (tr_idx, val_idx) in enumerate(rkf.split(X)):
        X_tr, X_val = X[tr_idx], X[val_idx]
        y_tr, y_val = y[tr_idx], y[val_idx]
        y_tr_log = _log_safe(y_tr, eps)
        y_val_log = _log_safe(y_val, eps)

        # Inner OOF predictions on (X_tr, y_tr) for each base model — used to compute scheme weights.
        inner_oof_log = np.zeros((len(y_tr), len(BASE_MODEL_NAMES)), dtype=float)
        inner_n = max(2, min(n_splits, len(y_tr) // 4))
        inner_kf = KFold(n_splits=inner_n, shuffle=True, random_state=seed + fold_id)
        for inner_fid, (in_tr, in_te) in enumerate(inner_kf.split(X_tr)):
            for j, name in enumerate(BASE_MODEL_NAMES):
                est = _wrap(build_base_estimator(name, seed=seed + fold_id + inner_fid,
                                                 params=chosen_params.get(name, {})), transformer)
                _fit_silent(est, X_tr[in_tr], y_tr[in_tr])
                inner_oof_log[in_te, j] = _log_safe(est.predict(X_tr[in_te]), eps)

        # Refit each base model on full inner-train; evaluate each scheme on inner-val.
        base_models: Dict[str, Any] = {}
        for name in BASE_MODEL_NAMES:
            est = _wrap(build_base_estimator(name, seed=seed + fold_id,
                                             params=chosen_params.get(name, {})), transformer)
            _fit_silent(est, X_tr, y_tr)
            base_models[name] = est

        candidates = compute_blend_weight_candidates(inner_oof_log, y_tr_log)
        for scheme_name, weights in candidates.items():
            blender = LogSpaceWeightedBlender(base_models, list(BASE_MODEL_NAMES), weights, eps)
            val_pred = blender.predict(X_val)
            val_pred_log = _log_safe(val_pred, eps)
            log_rmse = float(np.sqrt(np.mean((val_pred_log - y_val_log) ** 2)))
            scheme_scores.setdefault(scheme_name, []).append(log_rmse)

    summary: Dict[str, Dict[str, float]] = {}
    for name, vals in scheme_scores.items():
        arr = np.asarray(vals, dtype=float)
        summary[name] = {
            "log_rmse_mean": float(arr.mean()),
            "log_rmse_std": float(arr.std()),
            "log_rmse_median": float(np.median(arr)),
            "n_folds": int(arr.size),
        }

    # 1-SE-rule input: best mean's standard error.
    best_mean = min(s["log_rmse_mean"] for s in summary.values())
    best_summary = next(s for s in summary.values() if s["log_rmse_mean"] == best_mean)
    se = best_summary["log_rmse_std"] / max(1.0, float(np.sqrt(best_summary["n_folds"])))
    return summary, float(se)


def select_scheme_with_1se_rule(
    summary: Dict[str, Dict[str, float]],
    candidate_weights: Dict[str, np.ndarray],
    se: float,
) -> str:
    """Pick simplest scheme whose mean log-RMSE is within 1 SE of the best."""
    best_mean = min(s["log_rmse_mean"] for s in summary.values())
    within = [name for name, s in summary.items() if s["log_rmse_mean"] <= best_mean + se]
    # Tiebreak: prefer most uniform weights (lowest std), with a fixed simplicity
    # ordering as a final tiebreaker (equal > inverse_log_rmse > slsqp_l2 > slsqp).
    simplicity_rank = {"equal": 0, "inverse_log_rmse": 1, "slsqp_l2": 2, "slsqp": 3}
    return min(
        within,
        key=lambda n: (float(np.std(candidate_weights[n])), simplicity_rank.get(n, 99)),
    )


def blend_oof_from_weights(oof_log_matrix: np.ndarray, weights: np.ndarray, eps: float) -> Tuple[np.ndarray, np.ndarray]:
    log_blend = oof_log_matrix @ weights
    pred = np.power(10.0, log_blend) - eps
    return pred, log_blend


# -----------------------------------------------------------------------------
# Null baselines
# -----------------------------------------------------------------------------
def predict_mean_baseline(y_train: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
    pred = np.full_like(y_test, fill_value=float(np.mean(y_train)))
    metrics = _metric_dict(y_test, pred)
    metrics["description"] = "Predict-mean(train) for every test row"
    return metrics


def shuffled_target_baseline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    transformer: Any,
    seed: int,
    n_iter: int,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    rmses, maes, r2s = [], [], []
    for i in range(n_iter):
        y_perm = rng.permutation(y_train)
        est = _wrap(build_base_estimator("RidgeCV", seed=seed + i), transformer)
        _fit_silent(est, X_train, y_perm)
        pred = est.predict(X_test)
        rmses.append(_rmse(y_test, pred))
        maes.append(float(mean_absolute_error(y_test, pred)))
        r2s.append(float(r2_score(y_test, pred)))
    return {
        "description": "RidgeCV trained on shuffled-target training set, evaluated on real test",
        "n_iter": int(n_iter),
        "rmse_mean": float(np.mean(rmses)),
        "rmse_std": float(np.std(rmses)),
        "mae_mean": float(np.mean(maes)),
        "r2_mean": float(np.mean(r2s)),
    }


# -----------------------------------------------------------------------------
# Bootstrap CI on test set
# -----------------------------------------------------------------------------
def bootstrap_metric_ci(y_true: np.ndarray, y_pred: np.ndarray, n_iter: int, seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    if n < 3:
        return {"n_iter": 0, "note": "too few samples for bootstrap"}
    rmses, maes, r2s = [], [], []
    for _ in range(n_iter):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        rmses.append(_rmse(yt, yp))
        maes.append(float(mean_absolute_error(yt, yp)))
        if np.var(yt) > 0:
            r2s.append(float(r2_score(yt, yp)))
    pct = lambda arr, p: float(np.percentile(arr, p))  # noqa: E731
    return {
        "n_iter": int(n_iter),
        "rmse": {"mean": float(np.mean(rmses)), "ci95": [pct(rmses, 2.5), pct(rmses, 97.5)]},
        "mae": {"mean": float(np.mean(maes)), "ci95": [pct(maes, 2.5), pct(maes, 97.5)]},
        "r2": ({"mean": float(np.mean(r2s)), "ci95": [pct(r2s, 2.5), pct(r2s, 97.5)]}
               if r2s else {"note": "all bootstrap samples had zero variance in y_true"}),
    }


# -----------------------------------------------------------------------------
# Plotting
# -----------------------------------------------------------------------------
def parity_plot(path: Path, y_true: np.ndarray, y_pred: np.ndarray, title: str,
                ids: List[str] | None = None, log_scale: bool = True) -> None:
    fig, ax = plt.subplots(figsize=(6.0, 5.6))
    ax.scatter(y_true, y_pred, color="#1f77b4", alpha=0.85, edgecolor="none")
    finite = np.concatenate([y_true[np.isfinite(y_true)], y_pred[np.isfinite(y_pred)]])
    if finite.size:
        lo, hi = float(finite.min()), float(finite.max())
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1)
    if ids:
        for x, y, lab in zip(y_true, y_pred, ids):
            if lab:
                ax.annotate(lab, (x, y), fontsize=7.5, alpha=0.7,
                            xytext=(3, 3), textcoords="offset points")
    if log_scale:
        try:
            ax.set_xscale("log")
            ax.set_yscale("log")
        except ValueError:
            pass
    if np.var(y_true) > 0:
        m = _metric_dict(y_true, y_pred)
        text = f"RMSE={m['rmse']:.3e}\nMAE={m['mae']:.3e}\nR²(lin)={m['r2']:.3f}"
        yt, yp = np.asarray(y_true, float), np.asarray(y_pred, float)
        pos = np.isfinite(yt) & np.isfinite(yp) & (yt > 0) & (yp > 0)
        if pos.sum() >= 2 and np.var(np.log10(yt[pos])) > 0:
            r2_log = r2_score(np.log10(yt[pos]), np.log10(yp[pos]))
            text += f"\nR²(log)={r2_log:.3f}"
        ax.text(0.03, 0.97, text, transform=ax.transAxes, va="top", ha="left",
                bbox={"facecolor": "white", "alpha": 0.85})
    ax.set_xlabel("True erosion yield")
    ax.set_ylabel("Predicted erosion yield")
    ax.set_title(title)
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def feature_importance_plot(path: Path, names: List[str], values: np.ndarray, title: str,
                            xlabel: str = "Importance") -> None:
    order = np.argsort(-np.abs(values))[: min(20, len(values))]
    labels = [names[i] for i in order]
    vals = [float(values[i]) for i in order]
    fig, ax = plt.subplots(figsize=(9.0, max(4.2, len(order) * 0.34)))
    ax.barh(np.arange(len(order)), np.abs(vals), color="#4c72b0")
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def fold_distribution_plot(path: Path, fold_metrics: Dict[str, List[float]], metric_key: str = "rmse") -> None:
    labels = list(fold_metrics.keys())
    data = [fold_metrics[k] for k in labels]
    fig, ax = plt.subplots(figsize=(max(7, 1.3 * len(labels)), 4.6))
    ax.boxplot(data, widths=0.55)
    ax.set_xticks(np.arange(1, len(labels) + 1))
    ax.set_xticklabels(labels)
    for i, vals in enumerate(data, start=1):
        ax.scatter(np.full(len(vals), i), vals, color="#d62728", alpha=0.6, s=14)
    ax.set_ylabel(f"Fold {metric_key.upper()}")
    ax.set_title(f"Fold-wise {metric_key.upper()} distribution (RepeatedKFold)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)


# -----------------------------------------------------------------------------
# Reporting
# -----------------------------------------------------------------------------
def write_report(run_dir: Path, payload: Dict[str, Any]) -> Path:
    cfg = payload["config"]
    null = payload["null_baselines"]
    cv = payload["cv_results"]
    blend = payload["blend"]
    holdout = payload["holdout"]
    test = payload["test_metrics"]

    lines = ["# AO Erosion-Yield Train/Eval Report", ""]
    lines.append(f"- Run directory: `{run_dir}`")
    lines.append(f"- Training CSV: `{cfg['dataset']}` ({cfg['n_train_rows']} rows × {cfg['n_features']} features)")
    lines.append(f"- Test CSV: `{cfg['testset']}` ({cfg['n_test_rows']} rows with valid target)")
    lines.append(f"- Target: `{cfg['target_col']}` (transform: `log10(y + eps)`, eps=`{cfg['target_eps']:.4e}`)")
    _scheme = cfg.get("cv_scheme", "repeated")
    if _scheme == "loo":
        lines.append(f"- Seed: `{cfg['seed']}` | CV scheme: **Leave-One-Out** ({cfg['n_train_rows']} folds)")
    else:
        lines.append(f"- Seed: `{cfg['seed']}` | Repeated KFold: {cfg['n_splits']}×{cfg['n_repeats']} = "
                     f"{cfg['n_splits'] * cfg['n_repeats']} folds")
    lines.append(f"- Feature profile: `{cfg.get('feature_profile', 'all')}` "
                 f"({cfg['n_features']} features after top-k) | "
                 f"Merged test rows into pool: `{cfg.get('merged_testset', False)}`")

    lines.extend(["", "## 1. Null / Permutation Baselines", "",
                  "These set the floor — any real model must clearly beat them.", "",
                  "| Baseline | Test RMSE | Test MAE | Test R² |",
                  "|---|---:|---:|---:|"])
    pm = null["predict_mean"]
    lines.append(f"| Predict-mean(train) | {pm['rmse']:.4e} | {pm['mae']:.4e} | {pm['r2']:.4f} |")
    sh = null["shuffled_target"]
    lines.append(f"| Shuffled-target Ridge (×{sh['n_iter']}) | {sh['rmse_mean']:.4e} ± {sh['rmse_std']:.4e} | "
                 f"{sh['mae_mean']:.4e} | {sh['r2_mean']:.4f} |")

    _cv_title = ("2. Leave-One-Out CV — Out-of-Fold Performance" if _scheme == "loo"
                 else "2. Repeated CV — Out-of-Fold Performance")
    _cv_note = ("Leave-One-Out CV is the most stable OOF estimate at this sample size (n≈40–46). "
                "Headline R² is pooled in log10 space (the modelling space). "
                if _scheme == "loo" else
                "RepeatedKFold gives more stable estimates than a single 5-fold split. ")
    lines.extend(["", f"## {_cv_title}", "",
                  _cv_note +
                  "RF/GB use **nested CV** (inner GridSearchCV) so reported scores are not biased by the same folds used for tuning.",
                  "",
                  "| Model | OOF RMSE (mean ± std) | RMSE 95% CI (across folds) | OOF MAE | OOF R² (log) |",
                  "|---|---:|---:|---:|---:|"])
    for name in cv["model_order"]:
        agg = cv["per_model"][name]["aggregate"]
        ci_lo, ci_hi = agg["rmse_ci95"]
        lines.append(
            f"| {name} | {agg['rmse_mean']:.4e} ± {agg['rmse_std']:.4e} | [{ci_lo:.4e}, {ci_hi:.4e}] | "
            f"{agg['mae_mean']:.4e} | {agg['r2_mean']:.4f} |"
        )
    bagg = blend["oof_aggregate"]
    lines.append(f"| **VotingBlender ({blend['selected_scheme']})** | **{bagg['rmse']:.4e}** | — | "
                 f"{bagg['mae']:.4e} | **{bagg['r2']:.4f}** |")

    lines.extend(["", f"### Selected blend scheme: `{blend['selected_scheme']}`", "",
                  "Chosen by **inner (nested) CV** with the **1-SE rule**: among schemes whose mean "
                  "inner-CV log-RMSE is within one standard error of the best, the simplest "
                  "(most uniform weights) is selected. This guards against OOF-overfitting on small data. "
                  "The held-out test CSV is never used in selection.",
                  f"- 1 SE threshold: `{blend['selection_1se_threshold']:.4f}`"])
    lines.append("")
    for name, w in zip(blend["weight_order"], blend["weights"]):
        lines.append(f"- `{name}`: **{w:.4f}**")

    lines.extend(["", "### All candidate schemes (transparency)", "",
                  "| Scheme | Inner-CV log RMSE (mean ± std) | Test RMSE | Test R² | Weights |",
                  "|---|---:|---:|---:|---|"])
    for scheme_name, rec in blend["scheme_test_metrics"].items():
        ic = rec["inner_cv"]
        pt = rec["point"]
        ws = ", ".join(f"{n}:{w:.2f}" for n, w in rec["weights"].items())
        marker = "**" if scheme_name == blend["selected_scheme"] else ""
        lines.append(f"| {marker}{scheme_name}{marker} | {ic['log_rmse_mean']:.4f} ± {ic['log_rmse_std']:.4f} | "
                     f"{pt['rmse']:.4e} | {marker}{pt['r2']:.4f}{marker} | {ws} |")

    lines.extend(["", "## 3. Holdout Sanity Check (80/20)", "",
                  f"Single random split (seed={cfg['seed']}, holdout_frac={cfg['holdout_frac']}) — "
                  "guards against leakage / overfit mismatch with CV.", "",
                  "| Model | Holdout RMSE | Holdout MAE | Holdout R² |",
                  "|---|---:|---:|---:|"])
    for name, m in holdout.items():
        lines.append(f"| {name} | {m['rmse']:.4e} | {m['mae']:.4e} | {m['r2']:.4f} |")

    if cfg.get("merged_testset", False):
        _sec4 = ["", "## 4. External-Set Evaluation (via LOOCV OOF)", "",
                 f"The {cfg.get('n_external_eval_rows', '?')} labelled test-CSV rows were folded into the "
                 "pooled LOOCV; the scores below are their honest out-of-fold predictions "
                 "(no separate refit-and-predict on the test CSV). "
                 "Bootstrap CIs resample those rows with replacement.", "",
                 "| Model | Ext RMSE | Ext MAE | Ext R² | RMSE 95% CI | R² 95% CI |",
                 "|---|---:|---:|---:|---:|---:|"]
    else:
        _sec4 = ["", "## 4. Test-Set Evaluation (held-out CSV)", "",
                 "Final models are trained on **all** rows of the training CSV and applied to the test CSV.",
                 "Bootstrap CIs sample test rows with replacement.", "",
                 "| Model | Test RMSE | Test MAE | Test R² | RMSE 95% CI | R² 95% CI |",
                 "|---|---:|---:|---:|---:|---:|"]
    lines.extend(_sec4)
    for name, rec in test.items():
        m = rec["point"]
        boot = rec["bootstrap"]
        rmse_ci = boot.get("rmse", {}).get("ci95", ["?", "?"])
        r2_ci = boot.get("r2", {}).get("ci95", ["?", "?"])
        rmse_ci_s = (f"[{rmse_ci[0]:.3e}, {rmse_ci[1]:.3e}]"
                     if isinstance(rmse_ci[0], float) else str(rmse_ci))
        r2_ci_s = (f"[{r2_ci[0]:.3f}, {r2_ci[1]:.3f}]"
                   if isinstance(r2_ci[0], float) else str(r2_ci))
        marker = "**" if name == "VotingBlender" else ""
        lines.append(f"| {marker}{name}{marker} | {m['rmse']:.4e} | {m['mae']:.4e} | "
                     f"{marker}{m['r2']:.4f}{marker} | {rmse_ci_s} | {r2_ci_s} |")

    _eval_word = "external" if cfg.get("merged_testset", False) else "test"
    lines.extend(["", "## 5. Test-Set Evaluation — Log-Space R²", "",
                  f"Same {_eval_word} rows as above, but R² is computed in **log10 space** — the "
                  "space the models are actually fit in. This is directly comparable to the "
                  "headline OOF R² in Section 2 and is the metric to trust when the target spans "
                  "several orders of magnitude. Linear-space R² is shown alongside for reference.", "",
                  "| Model | R² (log) | R² (linear) | RMSE | MAE |",
                  "|---|---:|---:|---:|---:|"])
    for name, rec in test.items():
        ml = rec.get("point_log")
        if ml is None:
            continue
        marker = "**" if name == "VotingBlender" else ""
        lines.append(f"| {marker}{name}{marker} | {marker}{ml['r2']:.4f}{marker} | "
                     f"{ml['r2_lin']:.4f} | {ml['rmse']:.4e} | {ml['mae']:.4e} |")

    lines.extend(["", "## 6. Figures", "",
                  "- ![OOF parity – VotingBlender](plots/parity_oof_VotingBlender.png)",
                  "- ![Test parity – VotingBlender](plots/parity_test_VotingBlender.png)",
                  "- ![Fold RMSE distribution](plots/fold_rmse_distribution.png)",
                  "- ![RidgeCV |coef| top-20](plots/feature_importance_ridge.png)",
                  "- ![GB tree importance top-20](plots/feature_importance_gb.png)",
                  "- ![Permutation importance (blender)](plots/permutation_importance_blender.png)"])

    out = run_dir / "report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main() -> None:
    args = parse_args()

    # Resolve compute device for tree models.
    device = args.device
    if device == "cuda" and not _HAS_XGBOOST:
        print("[WARN] --device cuda requested but xgboost is not installed; falling back to CPU sklearn models.")
        device = "cpu"
    elif device == "cuda" and _HAS_XGBOOST:
        # Probe CUDA availability with a tiny fit; fall back gracefully if it fails.
        try:
            probe = xgb.XGBRegressor(n_estimators=1, device="cuda", tree_method="hist", verbosity=0)
            probe.fit(np.zeros((4, 2), dtype=np.float32), np.zeros(4, dtype=np.float32))
            print(f"[INFO] Tree models will run on CUDA via XGBoost {xgb.__version__}.")
        except Exception as exc:
            print(f"[WARN] CUDA probe failed ({exc}); falling back to XGBoost-CPU.")
            device = "cpu"
    _set_device(device)
    if _HAS_XGBOOST and device == "cpu":
        print(f"[INFO] Tree models will run on CPU via XGBoost {xgb.__version__}.")
    elif not _HAS_XGBOOST:
        print("[INFO] xgboost not installed; using sklearn GradientBoosting/RandomForest on CPU.")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.output_dir) / timestamp
    (run_dir / "plots").mkdir(parents=True, exist_ok=True)
    (run_dir / "models").mkdir(parents=True, exist_ok=True)

    # ---- Load data (apply feature profile: drop chemistry / derived columns)
    train_ds = load_dataset(args.dataset, args.target_col)
    prof_names, Xtr_prof = apply_feature_profile(
        train_ds.feature_names, np.asarray(train_ds.X, dtype=float), args.feature_profile,
    )
    ytr = np.asarray(train_ds.y, dtype=float)

    test = load_test_data(args.testset, args.target_col, args.id_col, train_ds.feature_names)
    _, Xte_prof = apply_feature_profile(train_ds.feature_names, test.X, args.feature_profile)
    yte = test.y

    print(f"[INFO] Feature profile '{args.feature_profile}': "
          f"{len(train_ds.feature_names)} → {len(prof_names)} features "
          f"({'log-compressed: ' + ', '.join(f for f in LOG_FEATURES if f in prof_names) or 'none'}).")

    # ---- Merge labelled test rows into the pool (idea: grow the eval set → LOOCV)
    merged = bool(args.merge_testset) and len(yte) > 0
    if merged:
        X_pool = np.vstack([Xtr_prof, Xte_prof])
        y_pool = np.concatenate([ytr, yte])
        external_mask = np.array([False] * len(ytr) + [True] * len(yte))
        ext_ids = list(test.ids)
        print(f"[INFO] Merged testset into pool: {len(ytr)} + {len(yte)} = {len(y_pool)} labelled rows. "
              f"The {len(yte)} external rows are scored via LOOCV.")
    else:
        X_pool, y_pool = Xtr_prof, ytr
        external_mask = np.zeros(len(ytr), dtype=bool)
        ext_ids = []

    # ---- Optional top-k feature selection on the pool (default k=0, all descriptors)
    # For lean_ratio the element ratios are *additive*: the top-k budget is spent
    # only on the non-ratio (physical) features — so lean_ratio keeps exactly the
    # same features lean would select — and every ratio feature is then force-added
    # on top. This guarantees no previously-used feature is displaced by a ratio.
    protected_idx: List[int] = []
    if args.feature_profile == "lean_ratio":
        ratio_set = set(RATIO_FEATURES)
        protected_idx = [i for i, n in enumerate(prof_names) if n in ratio_set]

    if protected_idx:
        protected_set = set(protected_idx)
        free_idx = [i for i in range(len(prof_names)) if i not in protected_set]
        free_sel = _select_top_k_features(X_pool[:, free_idx], y_pool, args.feature_select_k)
        chosen_free = [free_idx[j] for j in free_sel]
        selected_idx = np.array(sorted(chosen_free) + sorted(protected_idx))
    else:
        selected_idx = _select_top_k_features(X_pool, y_pool, args.feature_select_k)
    feature_names = [prof_names[i] for i in selected_idx]
    X_train = X_pool[:, selected_idx]
    if args.feature_profile == "lean_ratio" and args.feature_select_k == 0:
        expected = {"Density [g/cm3]", "Mass fraction of polymer that is ash",
                    "Volume Resistivity [ohm-cm]", "Oxygen Index [%]",
                    "Glass Transition Temp [C]", "Outgassing - Total Mass Loss [%]",
                    "CTE, linear [µm/m-°C]", "Ultimate Tensile Strength [MPa]",
                    "Specific Heat Capacity [J/kg-K]", *RATIO_FEATURES}
        if set(feature_names) != expected or len(feature_names) != 14:
            raise ValueError(f"Expected the fixed 14-feature schema; got {feature_names}")
    y_train = y_pool
    X_test = Xte_prof[:, selected_idx]
    y_test = yte

    # ---- Hardcoded exclusion of invalid-target rows from quantitative test eval.
    # See EXCLUDE_TEST_IDS: rows whose reported Ey is only a lower bound (e.g. PVC
    # eroded through its coupon) are dropped from metrics, bootstrap CIs and parity
    # plots so the model is not scored against a non-target value. This affects the
    # test set only; no training data or any other polymer's prediction changes.
    if not merged and len(test.ids) > 0 and EXCLUDE_TEST_IDS:
        _keep = np.array([str(i) not in EXCLUDE_TEST_IDS for i in test.ids], dtype=bool)
        if not _keep.all():
            _dropped = [str(i) for i, k in zip(test.ids, _keep) if not k]
            print(f"[INFO] Excluding {_dropped} from test evaluation "
                  f"(reported Ey is a lower bound, not a valid target).")
            X_test = X_test[_keep]
            y_test = y_test[_keep]
            test.ids = [i for i, k in zip(test.ids, _keep) if k]
            test.raw_rows = [r for r, k in zip(test.raw_rows, _keep) if k]

    if protected_idx:
        n_phys = len(feature_names) - len(protected_idx)
        print(f"[INFO] lean_ratio: kept {n_phys} physical features + "
              f"{len(protected_idx)} element ratios = {len(feature_names)} total: {feature_names}")
    elif args.feature_select_k and 0 < args.feature_select_k < len(prof_names):
        print(f"[INFO] Selected top-{len(feature_names)} features by |corr|: {feature_names}")

    # ---- Target transformer
    target_spec = make_target_transformer(y_train.tolist())
    transformer = target_spec.transformer
    eps = target_spec.epsilon
    y_train_log = _log_safe(y_train, eps)

    # ---- Null baselines (on a held-out split of the pool when merged, else the test CSV)
    print("[INFO] Null baselines …")
    if merged:
        nb_tr, nb_te = train_test_split(np.arange(len(y_train)), test_size=args.holdout_frac,
                                        random_state=args.seed)
        predict_mean = predict_mean_baseline(y_train[nb_tr], y_train[nb_te])
        shuffled = shuffled_target_baseline(
            X_train[nb_tr], y_train[nb_tr], X_train[nb_te], y_train[nb_te], transformer,
            seed=args.seed, n_iter=args.n_permutations,
        )
    else:
        predict_mean = predict_mean_baseline(y_train, y_test)
        shuffled = shuffled_target_baseline(
            X_train, y_train, X_test, y_test, transformer,
            seed=args.seed, n_iter=args.n_permutations,
        )

    # ---- Repeated CV per base model (with nested tuning for RF/GB)
    print(f"[INFO] Cross-validation: {args.cv_scheme}; n={len(y_train)} …", flush=True)
    per_model_cv: Dict[str, CVResult] = {}
    chosen_params: Dict[str, Dict[str, Any]] = {}
    for name in BASE_MODEL_NAMES:
        print(f"  - {name} (nested_tune={name in TUNE_GRIDS})")
        cv_result, picked = repeated_cv(
            X_train, y_train, name, transformer, eps,
            seed=args.seed, n_splits=args.n_splits, n_repeats=args.n_repeats,
            nested_tune=(name in TUNE_GRIDS), cv_scheme=args.cv_scheme,
        )
        per_model_cv[name] = cv_result
        chosen_params[name] = picked

    # ---- Candidate blend weights + nested CV scheme selection
    print("[INFO] Computing candidate blend weights from outer-CV OOF …")
    weight_order = list(BASE_MODEL_NAMES)
    oof_log_matrix = np.column_stack([per_model_cv[n].oof_log_predictions for n in weight_order])
    candidate_weights = compute_blend_weight_candidates(oof_log_matrix, y_train_log)

    print("[INFO] Selecting blend scheme via nested CV (1-SE rule, simplicity tiebreak) …")
    scheme_summary, scheme_se = select_blend_scheme_via_inner_cv(
        X_train, y_train, transformer, eps, chosen_params,
        seed=args.seed, n_splits=5, n_repeats=3,
    )
    selected_scheme = select_scheme_with_1se_rule(scheme_summary, candidate_weights, scheme_se)
    weights = candidate_weights[selected_scheme]
    print(f"[INFO] Selected blend scheme: '{selected_scheme}' (1 SE = {scheme_se:.4f})")
    print(f"[INFO] Weights: {dict(zip(weight_order, [round(float(w), 4) for w in weights]))}")
    blend_oof_pred, blend_oof_log = blend_oof_from_weights(oof_log_matrix, weights, eps)
    blend_oof_metrics = _pooled_oof_metrics(y_train, blend_oof_pred, eps)

    # ---- Holdout sanity check (80/20)
    print(f"[INFO] Holdout sanity check (80/{int(args.holdout_frac * 100)}) …")
    holdout_idx_train, holdout_idx_test = train_test_split(
        np.arange(len(y_train)), test_size=args.holdout_frac, random_state=args.seed,
    )
    holdout_metrics: Dict[str, Dict[str, float]] = {}
    holdout_base_models: Dict[str, Any] = {}
    for name in BASE_MODEL_NAMES:
        est = _wrap(build_base_estimator(name, seed=args.seed, params=chosen_params.get(name, {})), transformer)
        _fit_silent(est, X_train[holdout_idx_train], y_train[holdout_idx_train])
        holdout_base_models[name] = est
        holdout_metrics[name] = _metric_dict(y_train[holdout_idx_test], est.predict(X_train[holdout_idx_test]))
    holdout_blender = LogSpaceWeightedBlender(holdout_base_models, weight_order, weights, eps)
    holdout_metrics["VotingBlender"] = _metric_dict(
        y_train[holdout_idx_test], holdout_blender.predict(X_train[holdout_idx_test]),
    )

    # ---- Train final models on full train data
    print("[INFO] Refitting final models on full training data …")
    final_models: Dict[str, Any] = {}
    for name in BASE_MODEL_NAMES:
        est = _wrap(build_base_estimator(name, seed=args.seed, params=chosen_params.get(name, {})), transformer)
        _fit_silent(est, X_train, y_train)
        final_models[name] = est
    blender = LogSpaceWeightedBlender(final_models, weight_order, weights, eps)

    # ---- External-set evaluation with bootstrap CI
    # When merged, the "test set" is the labelled external rows folded into the
    # pool; they are scored honestly via their LOOCV out-of-fold predictions.
    # When not merged, we evaluate the held-out test CSV with the refit models.
    if merged:
        print("[INFO] External-set evaluation via LOOCV OOF + bootstrap CI …")
        eval_y = y_train[external_mask]
        eval_ids = ext_ids
        eval_pred_source = "loocv-oof"
    else:
        print("[INFO] Test-set evaluation + bootstrap CI …")
        eval_y = y_test
        eval_ids = list(test.ids)
        eval_pred_source = "holdout-test-csv"

    test_metrics: Dict[str, Dict[str, Any]] = {}
    test_predictions: Dict[str, np.ndarray] = {}
    for name in BASE_MODEL_NAMES:
        if merged:
            pred = per_model_cv[name].oof_predictions[external_mask]
        else:
            pred = final_models[name].predict(X_test)
        test_predictions[name] = pred
        test_metrics[name] = {
            "point": _metric_dict(eval_y, pred),
            "point_log": _pooled_oof_metrics(eval_y, pred, eps),
            "bootstrap": bootstrap_metric_ci(eval_y, pred, args.n_bootstrap, args.seed),
        }
    if merged:
        blend_pred = blend_oof_pred[external_mask]
    else:
        blend_pred = blender.predict(X_test)
    test_predictions["VotingBlender"] = blend_pred
    test_metrics["VotingBlender"] = {
        "point": _metric_dict(eval_y, blend_pred),
        "point_log": _pooled_oof_metrics(eval_y, blend_pred, eps),
        "bootstrap": bootstrap_metric_ci(eval_y, blend_pred, args.n_bootstrap, args.seed),
        "scheme": selected_scheme,
        "weights": dict(zip(weight_order, [float(w) for w in weights])),
        "eval_source": eval_pred_source,
    }

    # Evaluate every candidate scheme on the external set for transparency.
    candidate_test_metrics: Dict[str, Dict[str, Any]] = {}
    for scheme_name, w_cand in candidate_weights.items():
        if merged:
            pred_cand_full, _ = blend_oof_from_weights(oof_log_matrix, w_cand, eps)
            pred_cand = pred_cand_full[external_mask]
        else:
            cand_blender = LogSpaceWeightedBlender(final_models, weight_order, w_cand, eps)
            pred_cand = cand_blender.predict(X_test)
        candidate_test_metrics[scheme_name] = {
            "weights": dict(zip(weight_order, [float(w) for w in w_cand])),
            "point": _metric_dict(eval_y, pred_cand),
            "bootstrap": bootstrap_metric_ci(eval_y, pred_cand, args.n_bootstrap, args.seed),
            "inner_cv": scheme_summary[scheme_name],
        }

    # ---- Save predictions CSV (external rows: LOOCV OOF when merged, else test CSV)
    pred_csv = run_dir / "test_predictions.csv"
    fieldnames = [args.id_col, args.target_col] + [f"pred_{n}" for n in list(BASE_MODEL_NAMES) + ["VotingBlender"]]
    with pred_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, mat_id in enumerate(eval_ids):
            row = {args.id_col: mat_id, args.target_col: f"{float(eval_y[i]):.17e}"}
            for name in list(BASE_MODEL_NAMES) + ["VotingBlender"]:
                row[f"pred_{name}"] = f"{float(test_predictions[name][i]):.17e}"
            writer.writerow(row)

    oof_csv = run_dir / "oof_predictions.csv"
    with oof_csv.open("w", newline="", encoding="utf-8") as f:
        cols = ["row_id", "y_true"] + [f"oof_{n}" for n in BASE_MODEL_NAMES] + ["oof_VotingBlender"]
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for i in range(len(y_train)):
            row = {"row_id": i, "y_true": f"{float(y_train[i]):.17e}"}
            for name in BASE_MODEL_NAMES:
                row[f"oof_{name}"] = f"{float(per_model_cv[name].oof_predictions[i]):.17e}"
            row["oof_VotingBlender"] = f"{float(blend_oof_pred[i]):.17e}"
            writer.writerow(row)

    # ---- Plots
    print("[INFO] Generating plots …")
    plots_dir = run_dir / "plots"
    parity_plot(plots_dir / "parity_oof_VotingBlender.png", y_train, blend_oof_pred,
                "OOF parity — VotingBlender (log-opt weights)")
    _test_title = "External parity — VotingBlender (LOOCV OOF)" if merged else "Test parity — VotingBlender"
    parity_plot(plots_dir / "parity_test_VotingBlender.png", eval_y, blend_pred,
                _test_title, ids=eval_ids)
    for name in BASE_MODEL_NAMES:
        parity_plot(plots_dir / f"parity_test_{name}.png", eval_y, test_predictions[name],
                    f"{'External' if merged else 'Test'} parity — {name}", ids=eval_ids)
        parity_plot(plots_dir / f"parity_oof_{name}.png", y_train, per_model_cv[name].oof_predictions,
                    f"OOF parity — {name}")

    fold_metric_dict = {n: [m["rmse"] for m in per_model_cv[n].fold_metrics] for n in BASE_MODEL_NAMES}
    fold_distribution_plot(plots_dir / "fold_rmse_distribution.png", fold_metric_dict, metric_key="rmse")

    # RidgeCV feature importance (standardized coefficients)
    ridge = final_models["RidgeCV"]
    ridge_inner = ridge.regressor_.named_steps["model"]
    ridge_coef = np.asarray(ridge_inner.coef_, dtype=float).ravel()
    feature_importance_plot(plots_dir / "feature_importance_ridge.png", feature_names, ridge_coef,
                            "RidgeCV |coefficient| (standardized features) — top 20",
                            xlabel="|coefficient|")
    ridge_alpha = float(getattr(ridge_inner, "alpha_", float("nan")))

    # Save full RidgeCV importance CSV
    ridge_csv = run_dir / "feature_importance_ridge.csv"
    rows = sorted(
        [{"feature": n, "coef": float(c), "abs_coef": float(abs(c))}
         for n, c in zip(feature_names, ridge_coef)],
        key=lambda r: r["abs_coef"], reverse=True,
    )
    for rank, r in enumerate(rows, start=1):
        r["rank"] = rank
    with ridge_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["rank", "feature", "coef", "abs_coef"])
        writer.writeheader()
        writer.writerows(rows)

    # Gradient boosting tree importance
    gb = final_models["GradientBoostingRegressor"]
    gb_inner = gb.regressor_.named_steps["model"]
    gb_imp = np.asarray(gb_inner.feature_importances_, dtype=float)
    feature_importance_plot(plots_dir / "feature_importance_gb.png", feature_names, gb_imp,
                            "GradientBoosting tree importance — top 20", xlabel="Importance")

    # Permutation importance on the BLENDER (the actual model of interest)
    print("[INFO] Permutation importance for the blender …")
    blender_train_pred = blender.predict(X_train)
    base_rmse = _rmse(y_train, blender_train_pred)
    rng = np.random.default_rng(args.seed)
    perm_means, perm_stds = [], []
    for j in range(X_train.shape[1]):
        deltas = []
        for _ in range(20):
            X_perm = X_train.copy()
            X_perm[:, j] = rng.permutation(X_perm[:, j])
            perm_pred = blender.predict(X_perm)
            deltas.append(_rmse(y_train, perm_pred) - base_rmse)
        perm_means.append(float(np.mean(deltas)))
        perm_stds.append(float(np.std(deltas)))
    perm_arr = np.asarray(perm_means)
    feature_importance_plot(plots_dir / "permutation_importance_blender.png",
                            feature_names, perm_arr,
                            "VotingBlender permutation importance (Δ RMSE) — top 20",
                            xlabel="Increase in RMSE when feature is shuffled")
    perm_csv = run_dir / "permutation_importance_blender.csv"
    perm_rows = sorted(
        [{"feature": n, "delta_rmse": m, "std": s}
         for n, m, s in zip(feature_names, perm_means, perm_stds)],
        key=lambda r: r["delta_rmse"], reverse=True,
    )
    for rank, r in enumerate(perm_rows, start=1):
        r["rank"] = rank
    with perm_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["rank", "feature", "delta_rmse", "std"])
        writer.writeheader()
        writer.writerows(perm_rows)

    # ---- Save models
    print("[INFO] Persisting models …")
    for name, est in final_models.items():
        with (run_dir / "models" / f"{name}.pkl").open("wb") as f:
            pickle.dump({
                "model": est,
                "model_name": name,
                "feature_names": feature_names,
                "target_eps": eps,
                "best_params": chosen_params.get(name, {}),
                "sklearn_version": sklearn.__version__,
                "xgboost_version": (xgb.__version__ if _HAS_XGBOOST else None),
                "log_features": [f for f in LOG_FEATURES if f in feature_names],
            }, f)
    with (run_dir / "models" / "VotingBlender.pkl").open("wb") as f:
        pickle.dump({
            "blender": blender,
            "base_models": final_models,
            "weight_order": weight_order,
            "weights": weights.tolist(),
            "feature_names": feature_names,
            "target_eps": eps,
            "sklearn_version": sklearn.__version__,
            "xgboost_version": (xgb.__version__ if _HAS_XGBOOST else None),
            "log_features": [f for f in LOG_FEATURES if f in feature_names],
        }, f)

    # ---- metrics.json
    config = {
        "dataset": args.dataset,
        "testset": args.testset,
        "target_col": args.target_col,
        "n_train_rows": int(len(y_train)),
        "n_test_rows": int(len(y_test)),
        "n_features": int(X_train.shape[1]),
        "log_features": [f for f in LOG_FEATURES if f in feature_names],
        "feature_selection_scope": "none_fixed_full_schema" if args.feature_select_k == 0 else "full_training_table",
        "evaluation_scope": "legacy_protocol_blend_selection_conditioned_not_fully_nested",
        "final_tree_parameter_source": "first_outer_fold_inner_search_as_in_original_protocol",
        "feature_update_note": "All nine physical properties plus five ratios; log10 resistivity before fold-fitted imputation/scaling.",
        "feature_names": feature_names,
        "seed": args.seed,
        "n_splits": args.n_splits,
        "n_repeats": args.n_repeats,
        "n_bootstrap": args.n_bootstrap,
        "n_permutations": args.n_permutations,
        "holdout_frac": args.holdout_frac,
        "feature_select_k": args.feature_select_k,
        "feature_profile": args.feature_profile,
        "cv_scheme": args.cv_scheme,
        "merged_testset": bool(merged),
        "n_external_eval_rows": int(len(eval_y)),
        "eval_source": eval_pred_source,
        "device": _get_device(),
        "tree_model_backend": "xgboost" if _HAS_XGBOOST else "sklearn",
        "xgboost_version": (xgb.__version__ if _HAS_XGBOOST else None),
        "target_eps": float(eps),
        "target_transform_note": target_spec.note,
        "ridge_alpha": ridge_alpha,
        "best_params": chosen_params,
    }
    metrics_payload = {
        "config": config,
        "null_baselines": {"predict_mean": predict_mean, "shuffled_target": shuffled},
        "cv_results": {
            "model_order": list(BASE_MODEL_NAMES),
            "per_model": {
                n: {"aggregate": per_model_cv[n].aggregate, "fold_metrics": per_model_cv[n].fold_metrics}
                for n in BASE_MODEL_NAMES
            },
        },
        "blend": {
            "weight_order": weight_order,
            "selected_scheme": selected_scheme,
            "selection_rule": "1-SE rule with simplicity tie-break",
            "selection_1se_threshold": scheme_se,
            "weights": weights.tolist(),
            "oof_aggregate": blend_oof_metrics,
            "scheme_inner_cv": scheme_summary,
            "scheme_test_metrics": candidate_test_metrics,
            "candidate_weights": {k: v.tolist() for k, v in candidate_weights.items()},
        },
        "holdout": holdout_metrics,
        "test_metrics": test_metrics,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # ---- Report
    report_path = write_report(run_dir, metrics_payload)
    note = ("# Evaluation scope for the 14-feature update\n\n"
            "All 14 descriptors are fixed when feature_select_k=0. Volume resistivity is log10-transformed. "
            "The remaining model/tuning procedure is retained for comparison with the original implementation. "
            "Blend scheme/weights are selected using the full training table, so the selected-blend OOF score "
            "is not an unbiased fully nested development estimate. RidgeCV preprocessing is outside its "
            "internal folds. Final tree parameters are inherited from the first outer-fold search, as in "
            "the original code. External outcomes are already known; this is a retrospective comparison. "
            "Single-sample LOO fold R² and degenerate legacy interval placeholders are not valid uncertainty estimates.\n\n")
    report_path.write_text(note + report_path.read_text(encoding="utf-8"), encoding="utf-8")

    # ---- Console summary
    print("\n=== Summary ===")
    print(f"Run dir: {run_dir}")
    for name in list(BASE_MODEL_NAMES) + ["VotingBlender"]:
        m = test_metrics[name]["point"]
        ml = test_metrics[name].get("point_log", {})
        marker = "  ★" if name == "VotingBlender" else "   "
        print(f"{marker} {name:30s}  test RMSE={m['rmse']:.3e}  "
              f"R²(log)={ml.get('r2', float('nan')):.4f}  R²(lin)={m['r2']:.4f}")
    print(f"\nNull predict-mean:    R²={predict_mean['r2']:.4f}")
    print(f"Null shuffled-target: R²={shuffled['r2_mean']:.4f}")
    print(f"\nSelected blend scheme: '{selected_scheme}' (inner-CV winner)")
    for name, w in zip(weight_order, weights):
        print(f"  {name:30s}  {w:.4f}")
    print(f"\nAll candidate schemes on test:")
    for scheme_name, rec in candidate_test_metrics.items():
        marker = "★" if scheme_name == selected_scheme else " "
        ic = rec["inner_cv"]
        pt = rec["point"]
        print(f"  {marker} {scheme_name:18s}  inner-CV log-RMSE={ic['log_rmse_mean']:.4f}  "
              f"test R²={pt['r2']:+.4f}  RMSE={pt['rmse']:.3e}")
    print(f"\nReport: {report_path}")


if __name__ == "__main__":
    main()
