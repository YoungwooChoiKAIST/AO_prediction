from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List


@dataclass
class Preprocessor:
    means: List[float]
    stds: List[float]

    def transform(self, X: List[List[float]]) -> List[List[float]]:
        out: List[List[float]] = []
        for row in X:
            new_row: List[float] = []
            for j, value in enumerate(row):
                v = self.means[j] if math.isnan(value) else value
                denom = self.stds[j] if self.stds[j] > 0 else 1.0
                new_row.append((v - self.means[j]) / denom)
            out.append(new_row)
        return out


def fit_preprocessor(X: List[List[float]]) -> Preprocessor:
    n_features = len(X[0])
    means: List[float] = []
    stds: List[float] = []

    for j in range(n_features):
        vals = [row[j] for row in X if not math.isnan(row[j])]
        mean = sum(vals) / len(vals) if vals else 0.0
        var = sum((v - mean) ** 2 for v in vals) / len(vals) if vals else 0.0
        std = math.sqrt(var)
        means.append(mean)
        stds.append(std)

    return Preprocessor(means=means, stds=stds)


def feature_summary(feature_names: List[str], X: List[List[float]], pre: Preprocessor) -> Dict[str, object]:
    missing = {}
    for j, name in enumerate(feature_names):
        m = sum(1 for row in X if math.isnan(row[j]))
        missing[name] = m

    return {
        "feature_count": len(feature_names),
        "features": feature_names,
        "missing_count": missing,
        "scaled": True,
    }
