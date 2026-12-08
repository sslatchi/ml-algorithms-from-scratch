"""k-nearest neighbors classifier."""

from __future__ import annotations

import numpy as np

from .base import Estimator, check_X, check_X_y


def pairwise_distances(A: np.ndarray, B: np.ndarray, metric: str = "euclidean") -> np.ndarray:
    """Distance from every row of A to every row of B, fully vectorized."""
    if metric == "euclidean":
        # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b ; clip tiny negatives from rounding
        sq = (A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2 * A @ B.T
        return np.sqrt(np.clip(sq, 0, None))
    if metric == "manhattan":
        return np.abs(A[:, None, :] - B[None, :, :]).sum(-1)
    raise ValueError(f"Unknown metric '{metric}'. Use 'euclidean' or 'manhattan'.")


class KNeighborsClassifier(Estimator):
    """Predicts the majority label among the k closest training points.

    weights="distance" gives closer neighbors more say (1 / distance); an exact match wins outright.
    """

    def __init__(self, n_neighbors: int = 5, weights: str = "uniform", metric: str = "euclidean"):
        if n_neighbors < 1:
            raise ValueError("n_neighbors must be at least 1")
        if weights not in ("uniform", "distance"):
            raise ValueError("weights must be 'uniform' or 'distance'")
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.metric = metric

    def fit(self, X, y) -> KNeighborsClassifier:
        X, y = check_X_y(X, y)
        if self.n_neighbors > len(X):
            raise ValueError(f"n_neighbors={self.n_neighbors} is larger than the {len(X)} training samples")
        self.classes_, self._y_idx = np.unique(y, return_inverse=True)
        self._X = X
        return self

    def predict_proba(self, X) -> np.ndarray:
        self._check_fitted()
        X = check_X(X)
        d = pairwise_distances(X, self._X, self.metric)
        k = self.n_neighbors
        # argpartition finds the k smallest in O(n) per row instead of a full sort
        idx = np.argpartition(d, k - 1, axis=1)[:, :k]
        dist = np.take_along_axis(d, idx, axis=1)
        labels = self._y_idx[idx]

        if self.weights == "uniform":
            w = np.ones_like(dist)
        else:
            with np.errstate(divide="ignore"):
                w = 1.0 / dist
            exact = np.isinf(w)
            rows = exact.any(1)
            w[rows] = exact[rows].astype(float)  # exact matches take all the weight

        proba = np.zeros((len(X), len(self.classes_)))
        np.add.at(proba, (np.arange(len(X))[:, None], labels), w)
        return proba / proba.sum(1, keepdims=True)

    def predict(self, X) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
