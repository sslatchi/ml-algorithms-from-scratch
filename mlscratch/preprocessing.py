"""Data splitting and scaling."""

from __future__ import annotations

import numpy as np

from .base import check_X


def train_test_split(X, y, test_size: float = 0.25, stratify: bool = True, random_state: int | None = None):
    """Shuffle and split. With stratify=True each class keeps its share in both parts."""
    X, y = np.asarray(X), np.asarray(y)
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    rng = np.random.default_rng(random_state)
    if stratify:
        test_idx = []
        for c in np.unique(y):
            idx = rng.permutation(np.flatnonzero(y == c))
            test_idx.extend(idx[: max(1, round(len(idx) * test_size))])
        test_mask = np.zeros(len(y), bool)
        test_mask[test_idx] = True
    else:
        perm = rng.permutation(len(y))
        test_mask = np.zeros(len(y), bool)
        test_mask[perm[: round(len(y) * test_size)]] = True
    return X[~test_mask], X[test_mask], y[~test_mask], y[test_mask]


class StandardScaler:
    """Rescales each feature to mean 0 and standard deviation 1. Constant features are left at 0."""

    def fit(self, X) -> StandardScaler:
        X = check_X(X)
        self.mean_ = X.mean(0)
        std = X.std(0)
        self.scale_ = np.where(std > 0, std, 1.0)
        return self

    def transform(self, X) -> np.ndarray:
        return (check_X(X) - self.mean_) / self.scale_

    def fit_transform(self, X) -> np.ndarray:
        return self.fit(X).transform(X)

    def inverse_transform(self, X) -> np.ndarray:
        return np.asarray(X) * self.scale_ + self.mean_
