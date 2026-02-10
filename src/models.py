from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple


class Regressor:
    def fit(self, X: List[List[float]], y: List[float]) -> None:
        raise NotImplementedError

    def predict(self, X: List[List[float]]) -> List[float]:
        raise NotImplementedError


class LinearRegression(Regressor):
    def __init__(self, l2_alpha: float = 1e-8):
        self.l2_alpha = l2_alpha
        self.weights: List[float] = []
        self.bias = 0.0

    def fit(self, X: List[List[float]], y: List[float]) -> None:
        # simple gradient descent for portability
        n = len(X)
        m = len(X[0])
        self.weights = [0.0] * m
        self.bias = 0.0
        lr = 0.03
        for _ in range(5000):
            grad_w = [0.0] * m
            grad_b = 0.0
            for i in range(n):
                pred = sum(self.weights[j] * X[i][j] for j in range(m)) + self.bias
                err = pred - y[i]
                for j in range(m):
                    grad_w[j] += err * X[i][j]
                grad_b += err
            for j in range(m):
                grad_w[j] = grad_w[j] / n + self.l2_alpha * self.weights[j]
                self.weights[j] -= lr * grad_w[j]
            self.bias -= lr * (grad_b / n)

    def predict(self, X: List[List[float]]) -> List[float]:
        return [sum(self.weights[j] * row[j] for j in range(len(self.weights))) + self.bias for row in X]


class RidgeRegression(LinearRegression):
    def __init__(self, alpha: float = 1.0):
        super().__init__(l2_alpha=alpha)


class LassoRegression(Regressor):
    def __init__(self, alpha: float = 0.01):
        self.alpha = alpha
        self.weights: List[float] = []
        self.bias = 0.0

    def fit(self, X: List[List[float]], y: List[float]) -> None:
        n = len(X)
        m = len(X[0])
        self.weights = [0.0] * m
        self.bias = sum(y) / n
        lr = 0.01
        for _ in range(4000):
            grad_w = [0.0] * m
            grad_b = 0.0
            for i in range(n):
                pred = sum(self.weights[j] * X[i][j] for j in range(m)) + self.bias
                err = pred - y[i]
                for j in range(m):
                    grad_w[j] += err * X[i][j]
                grad_b += err
            for j in range(m):
                g = grad_w[j] / n
                # proximal step for L1
                w = self.weights[j] - lr * g
                if w > lr * self.alpha:
                    self.weights[j] = w - lr * self.alpha
                elif w < -lr * self.alpha:
                    self.weights[j] = w + lr * self.alpha
                else:
                    self.weights[j] = 0.0
            self.bias -= lr * (grad_b / n)

    def predict(self, X: List[List[float]]) -> List[float]:
        return [sum(self.weights[j] * row[j] for j in range(len(self.weights))) + self.bias for row in X]


class ElasticNetRegression(Regressor):
    def __init__(self, alpha: float = 0.05, l1_ratio: float = 0.5):
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.weights: List[float] = []
        self.bias = 0.0

    def fit(self, X: List[List[float]], y: List[float]) -> None:
        n = len(X)
        m = len(X[0])
        self.weights = [0.0] * m
        self.bias = sum(y) / n
        lr = 0.01
        l1 = self.alpha * self.l1_ratio
        l2 = self.alpha * (1 - self.l1_ratio)
        for _ in range(4000):
            grad_w = [0.0] * m
            grad_b = 0.0
            for i in range(n):
                pred = sum(self.weights[j] * X[i][j] for j in range(m)) + self.bias
                err = pred - y[i]
                for j in range(m):
                    grad_w[j] += err * X[i][j]
                grad_b += err
            for j in range(m):
                g = grad_w[j] / n + l2 * self.weights[j]
                w = self.weights[j] - lr * g
                if w > lr * l1:
                    self.weights[j] = w - lr * l1
                elif w < -lr * l1:
                    self.weights[j] = w + lr * l1
                else:
                    self.weights[j] = 0.0
            self.bias -= lr * (grad_b / n)

    def predict(self, X: List[List[float]]) -> List[float]:
        return [sum(self.weights[j] * row[j] for j in range(len(self.weights))) + self.bias for row in X]


@dataclass
class TreeNode:
    feature_idx: int = -1
    threshold: float = 0.0
    value: float = 0.0
    left: "TreeNode | None" = None
    right: "TreeNode | None" = None


class DecisionTreeRegressor(Regressor):
    def __init__(self, max_depth: int = 3, min_samples_split: int = 4, max_features: int | None = None, random_state: int = 42):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random = random.Random(random_state)
        self.root: TreeNode | None = None

    @staticmethod
    def _mse(values: List[float]) -> float:
        if not values:
            return 0.0
        mu = sum(values) / len(values)
        return sum((v - mu) ** 2 for v in values) / len(values)

    def _best_split(self, X: List[List[float]], y: List[float]) -> Tuple[int, float, float]:
        n_features = len(X[0])
        feature_candidates = list(range(n_features))
        if self.max_features is not None and self.max_features < n_features:
            self.random.shuffle(feature_candidates)
            feature_candidates = feature_candidates[: self.max_features]

        best_gain = -1.0
        best_feature = -1
        best_thresh = 0.0
        parent_mse = self._mse(y)

        for j in feature_candidates:
            values = sorted(set(row[j] for row in X))
            if len(values) < 2:
                continue
            thresholds = [(values[k] + values[k + 1]) / 2 for k in range(len(values) - 1)]
            for t in thresholds:
                left_idx = [i for i, row in enumerate(X) if row[j] <= t]
                right_idx = [i for i, row in enumerate(X) if row[j] > t]
                if len(left_idx) < 2 or len(right_idx) < 2:
                    continue
                left_y = [y[i] for i in left_idx]
                right_y = [y[i] for i in right_idx]
                weighted = (len(left_y) / len(y)) * self._mse(left_y) + (len(right_y) / len(y)) * self._mse(right_y)
                gain = parent_mse - weighted
                if gain > best_gain:
                    best_gain = gain
                    best_feature = j
                    best_thresh = t
        return best_feature, best_thresh, best_gain

    def _build(self, X: List[List[float]], y: List[float], depth: int) -> TreeNode:
        node = TreeNode(value=sum(y) / len(y))
        if depth >= self.max_depth or len(y) < self.min_samples_split:
            return node
        feature, thresh, gain = self._best_split(X, y)
        if feature == -1 or gain <= 1e-12:
            return node

        left_X, left_y, right_X, right_y = [], [], [], []
        for i, row in enumerate(X):
            if row[feature] <= thresh:
                left_X.append(row)
                left_y.append(y[i])
            else:
                right_X.append(row)
                right_y.append(y[i])

        if len(left_y) < 2 or len(right_y) < 2:
            return node

        node.feature_idx = feature
        node.threshold = thresh
        node.left = self._build(left_X, left_y, depth + 1)
        node.right = self._build(right_X, right_y, depth + 1)
        return node

    def fit(self, X: List[List[float]], y: List[float]) -> None:
        self.root = self._build(X, y, depth=0)

    def _predict_row(self, row: List[float], node: TreeNode) -> float:
        if node.left is None or node.right is None:
            return node.value
        if row[node.feature_idx] <= node.threshold:
            return self._predict_row(row, node.left)
        return self._predict_row(row, node.right)

    def predict(self, X: List[List[float]]) -> List[float]:
        if self.root is None:
            raise RuntimeError("Tree is not fitted.")
        return [self._predict_row(row, self.root) for row in X]


class RandomForestRegressor(Regressor):
    def __init__(
        self,
        n_estimators: int = 50,
        max_depth: int = 4,
        min_samples_split: int = 3,
        max_features_ratio: float = 0.5,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features_ratio = max_features_ratio
        self.random_state = random_state
        self.trees: List[DecisionTreeRegressor] = []

    def fit(self, X: List[List[float]], y: List[float]) -> None:
        rnd = random.Random(self.random_state)
        n = len(X)
        n_features = len(X[0])
        max_features = max(1, int(n_features * self.max_features_ratio))
        self.trees = []
        for i in range(self.n_estimators):
            idxs = [rnd.randrange(n) for _ in range(n)]
            Xb = [X[k] for k in idxs]
            yb = [y[k] for k in idxs]
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=max_features,
                random_state=self.random_state + i,
            )
            tree.fit(Xb, yb)
            self.trees.append(tree)

    def predict(self, X: List[List[float]]) -> List[float]:
        preds = [tree.predict(X) for tree in self.trees]
        return [sum(p[i] for p in preds) / len(preds) for i in range(len(X))]


class GradientBoostingRegressor(Regressor):
    def __init__(self, n_estimators: int = 80, learning_rate: float = 0.05, max_depth: int = 2, random_state: int = 42):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state
        self.base_value = 0.0
        self.trees: List[DecisionTreeRegressor] = []

    def fit(self, X: List[List[float]], y: List[float]) -> None:
        self.base_value = sum(y) / len(y)
        current = [self.base_value for _ in y]
        self.trees = []
        for i in range(self.n_estimators):
            residuals = [y[k] - current[k] for k in range(len(y))]
            tree = DecisionTreeRegressor(max_depth=self.max_depth, min_samples_split=3, random_state=self.random_state + i)
            tree.fit(X, residuals)
            update = tree.predict(X)
            current = [current[k] + self.learning_rate * update[k] for k in range(len(y))]
            self.trees.append(tree)

    def predict(self, X: List[List[float]]) -> List[float]:
        pred = [self.base_value for _ in X]
        for tree in self.trees:
            update = tree.predict(X)
            pred = [pred[i] + self.learning_rate * update[i] for i in range(len(X))]
        return pred


def get_model_registry(seed: int) -> Dict[str, Regressor]:
    return {
        "LinearRegression": LinearRegression(),
        "Ridge": RidgeRegression(alpha=0.2),
        "Lasso": LassoRegression(alpha=0.01),
        "ElasticNet": ElasticNetRegression(alpha=0.02, l1_ratio=0.4),
        "RandomForestRegressor": RandomForestRegressor(n_estimators=60, max_depth=4, min_samples_split=3, random_state=seed),
        "GradientBoostingRegressor": GradientBoostingRegressor(n_estimators=100, learning_rate=0.05, max_depth=2, random_state=seed),
    }


def random_search_space(model_name: str) -> List[Dict[str, float | int]]:
    if model_name == "RandomForestRegressor":
        return [
            {
                "n_estimators": n,
                "max_depth": d,
                "min_samples_split": m,
                "max_features_ratio": f,
            }
            for n in [30, 50, 80, 120]
            for d in [2, 3, 4, 5]
            for m in [2, 3, 4]
            for f in [0.4, 0.6, 0.8]
        ]
    if model_name == "GradientBoostingRegressor":
        return [
            {"n_estimators": n, "learning_rate": lr, "max_depth": d}
            for n in [40, 80, 120, 160]
            for lr in [0.03, 0.05, 0.08, 0.1]
            for d in [1, 2, 3]
        ]
    if model_name == "Ridge":
        return [{"alpha": a} for a in [0.01, 0.05, 0.1, 0.2, 0.5, 1.0]]
    if model_name == "Lasso":
        return [{"alpha": a} for a in [0.001, 0.003, 0.005, 0.01, 0.02, 0.05]]
    if model_name == "ElasticNet":
        return [{"alpha": a, "l1_ratio": r} for a in [0.005, 0.01, 0.02, 0.05] for r in [0.2, 0.4, 0.6, 0.8]]
    return []


def build_model(model_name: str, seed: int, params: Dict[str, float | int] | None = None) -> Regressor:
    params = params or {}
    if model_name == "LinearRegression":
        return LinearRegression()
    if model_name == "Ridge":
        return RidgeRegression(alpha=float(params.get("alpha", 0.2)))
    if model_name == "Lasso":
        return LassoRegression(alpha=float(params.get("alpha", 0.01)))
    if model_name == "ElasticNet":
        return ElasticNetRegression(alpha=float(params.get("alpha", 0.02)), l1_ratio=float(params.get("l1_ratio", 0.4)))
    if model_name == "RandomForestRegressor":
        return RandomForestRegressor(
            n_estimators=int(params.get("n_estimators", 60)),
            max_depth=int(params.get("max_depth", 4)),
            min_samples_split=int(params.get("min_samples_split", 3)),
            max_features_ratio=float(params.get("max_features_ratio", 0.5)),
            random_state=seed,
        )
    if model_name == "GradientBoostingRegressor":
        return GradientBoostingRegressor(
            n_estimators=int(params.get("n_estimators", 100)),
            learning_rate=float(params.get("learning_rate", 0.05)),
            max_depth=int(params.get("max_depth", 2)),
            random_state=seed,
        )
    raise ValueError(f"Unknown model: {model_name}")
