"""CART decision tree classifier."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .base import Estimator, check_X, check_X_y


@dataclass
class Node:
    value: np.ndarray  # class counts at this node
    feature: int = -1
    threshold: float = 0.0
    left: Node | None = None
    right: Node | None = None

    @property
    def is_leaf(self) -> bool:
        return self.left is None


def _impurity(counts: np.ndarray, criterion: str) -> np.ndarray:
    """Gini or entropy for each row of class counts. Works on a 2-D batch of candidate splits."""
    total = counts.sum(-1, keepdims=True)
    p = np.divide(counts, total, out=np.zeros_like(counts, dtype=float), where=total > 0)
    if criterion == "gini":
        return 1.0 - (p**2).sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = np.where(p > 0, np.log2(p), 0.0)
    return -(p * logs).sum(-1)


class DecisionTreeClassifier(Estimator):
    """Greedy binary tree that picks the split with the largest impurity decrease.

    For each feature the samples are sorted once and every boundary between distinct
    values is scored in one vectorized pass using cumulative class counts, so finding
    the best split at a node costs O(n_features * n log n).
    """

    def __init__(
        self,
        criterion: str = "gini",
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | None = None,
        random_state: int | None = None,
    ):
        if criterion not in ("gini", "entropy"):
            raise ValueError("criterion must be 'gini' or 'entropy'")
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, X, y) -> DecisionTreeClassifier:
        X, y = check_X_y(X, y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        self.n_features_in_ = X.shape[1]
        self._rng = np.random.default_rng(self.random_state)
        self._importance = np.zeros(self.n_features_in_)
        self._n = len(X)
        self.root_ = self._grow(X, y_idx, depth=0)
        total = self._importance.sum()
        self.feature_importances_ = self._importance / total if total > 0 else self._importance
        return self

    def _counts(self, y_idx: np.ndarray) -> np.ndarray:
        return np.bincount(y_idx, minlength=len(self.classes_)).astype(float)

    def _grow(self, X: np.ndarray, y_idx: np.ndarray, depth: int) -> Node:
        counts = self._counts(y_idx)
        node = Node(value=counts)
        pure = np.count_nonzero(counts) == 1
        too_deep = self.max_depth is not None and depth >= self.max_depth
        if pure or too_deep or len(y_idx) < self.min_samples_split:
            return node

        split = self._best_split(X, y_idx, counts)
        if split is None:
            return node
        feature, threshold, gain = split
        mask = X[:, feature] <= threshold
        self._importance[feature] += gain * len(y_idx) / self._n
        node.feature, node.threshold = feature, threshold
        node.left = self._grow(X[mask], y_idx[mask], depth + 1)
        node.right = self._grow(X[~mask], y_idx[~mask], depth + 1)
        return node

    def _best_split(self, X, y_idx, counts):
        n, n_features = X.shape
        parent = _impurity(counts[None, :], self.criterion)[0]
        features = np.arange(n_features)
        if self.max_features is not None and self.max_features < n_features:
            features = self._rng.choice(n_features, self.max_features, replace=False)

        best = None
        best_gain = 1e-12
        onehot = np.eye(len(self.classes_))[y_idx]
        leaf = self.min_samples_leaf
        for f in features:
            order = np.argsort(X[:, f], kind="mergesort")
            xs = X[order, f]
            left = np.cumsum(onehot[order], axis=0)[:-1]  # counts left of each boundary
            right = counts - left
            n_left = np.arange(1, n)
            valid = (xs[1:] > xs[:-1]) & (n_left >= leaf) & (n - n_left >= leaf)
            if not valid.any():
                continue
            child = (n_left * _impurity(left, self.criterion) + (n - n_left) * _impurity(right, self.criterion)) / n
            gain = np.where(valid, parent - child, -np.inf)
            i = int(np.argmax(gain))
            if gain[i] > best_gain:
                best_gain = gain[i]
                best = (int(f), float((xs[i] + xs[i + 1]) / 2), float(gain[i]))
        return best

    def predict_proba(self, X) -> np.ndarray:
        self._check_fitted()
        X = check_X(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X.shape[1]}")
        out = np.empty((len(X), len(self.classes_)))
        for i, row in enumerate(X):
            node = self.root_
            while not node.is_leaf:
                node = node.left if row[node.feature] <= node.threshold else node.right
            out[i] = node.value / node.value.sum()
        return out

    def predict(self, X) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]

    def get_depth(self) -> int:
        self._check_fitted()

        def depth(node: Node) -> int:
            return 0 if node.is_leaf else 1 + max(depth(node.left), depth(node.right))

        return depth(self.root_)

    def get_n_leaves(self) -> int:
        self._check_fitted()

        def leaves(node: Node) -> int:
            return 1 if node.is_leaf else leaves(node.left) + leaves(node.right)

        return leaves(self.root_)
