from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.linear_model import ElasticNetCV, LassoCV, RidgeCV


def get_model_registry(seed: int) -> Dict[str, Any]:
    return {
        "RidgeCV": build_model("RidgeCV", seed=seed),
        "LassoCV": build_model("LassoCV", seed=seed),
        "RandomForestRegressor": build_model("RandomForestRegressor", seed=seed),
        "GradientBoostingRegressor": build_model("GradientBoostingRegressor", seed=seed),
        "WeightedBlendRegressor": build_model("WeightedBlendRegressor", seed=seed),
    }


def random_search_space(model_name: str) -> List[Dict[str, float | int]]:
    if model_name == "RandomForestRegressor":
        return [
            {
                "n_estimators": n,
                "max_depth": d,
                "min_samples_split": m,
                "max_features": f,
            }
            for n in [80, 120, 180]
            for d in [3, 5, 7]
            for m in [2, 4, 6]
            for f in ["sqrt", 0.5, 1.0]
        ]
    if model_name == "GradientBoostingRegressor":
        return [
            {"n_estimators": n, "learning_rate": lr, "max_depth": d, "subsample": s}
            for n in [80, 120, 180]
            for lr in [0.02, 0.05, 0.1]
            for d in [1, 2, 3]
            for s in [0.8, 1.0]
        ]
    return []


def build_model(model_name: str, seed: int, params: Dict[str, float | int] | None = None) -> Any:
    params = params or {}

    if model_name == "RidgeCV":
        alphas = np.logspace(-10, 8, 91)
        return RidgeCV(alphas=alphas, cv=5)

    if model_name == "LassoCV":
        alphas = np.logspace(-12, 4, 121)
        return LassoCV(alphas=alphas, cv=5, max_iter=20000, random_state=seed)

    if model_name == "RandomForestRegressor":
        return RandomForestRegressor(
            n_estimators=int(params.get("n_estimators", 120)),
            max_depth=int(params.get("max_depth", 5)),
            min_samples_split=int(params.get("min_samples_split", 4)),
            max_features=params.get("max_features", "sqrt"),
            random_state=seed,
        )

    if model_name == "GradientBoostingRegressor":
        return GradientBoostingRegressor(
            n_estimators=int(params.get("n_estimators", 120)),
            learning_rate=float(params.get("learning_rate", 0.05)),
            max_depth=int(params.get("max_depth", 2)),
            min_samples_leaf=int(params.get("min_samples_leaf", 1)),
            subsample=float(params.get("subsample", 1.0)),
            random_state=seed,
        )

    if model_name == "WeightedBlendRegressor":
        weights = params.get("weights")
        if not isinstance(weights, list) or len(weights) != 4:
            # Order: GBR, RF, Ridge, Lasso
            weights = [0.40, 0.15, 0.20, 0.25]
        return VotingRegressor(
            estimators=[
                ("gbr", build_model("GradientBoostingRegressor", seed=seed, params={})),
                ("rf", build_model("RandomForestRegressor", seed=seed, params={})),
                ("ridge", build_model("RidgeCV", seed=seed, params={})),
                ("lasso", build_model("LassoCV", seed=seed, params={})),
            ],
            weights=[float(w) for w in weights],
        )

    raise ValueError(f"Unknown model: {model_name}")
