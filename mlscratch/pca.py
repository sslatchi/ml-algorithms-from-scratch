"""Principal component analysis via singular value decomposition."""

from __future__ import annotations

import numpy as np

from .base import check_X


class PCA:
    """Projects data onto the directions of greatest variance.

    Centers X, takes its SVD (X = U S V^T), and keeps the top rows of V^T as components.
    Signs are fixed so the largest-magnitude entry of each component is positive, which
    makes results deterministic and comparable across libraries.
    """

    def __init__(self, n_components: int | float | None = None, whiten: bool = False):
        self.n_components = n_components
        self.whiten = whiten

    def fit(self, X) -> PCA:
        X = check_X(X)
        n, d = X.shape
        self.mean_ = X.mean(0)
        U, S, Vt = np.linalg.svd(X - self.mean_, full_matrices=False)

        # deterministic signs
        signs = np.sign(Vt[np.arange(len(Vt)), np.argmax(np.abs(Vt), axis=1)])
        signs[signs == 0] = 1
        Vt *= signs[:, None]

        var = S**2 / max(n - 1, 1)
        ratio = var / var.sum() if var.sum() > 0 else var
        k = self._resolve_k(ratio, min(n, d))

        self.components_ = Vt[:k]
        self.explained_variance_ = var[:k]
        self.explained_variance_ratio_ = ratio[:k]
        self.singular_values_ = S[:k]
        self.n_components_ = k
        return self

    def _resolve_k(self, ratio: np.ndarray, max_k: int) -> int:
        nc = self.n_components
        if nc is None:
            return max_k
        if isinstance(nc, float) and 0 < nc < 1:
            # smallest k whose components explain at least this share of the variance
            return int(np.searchsorted(np.cumsum(ratio), nc) + 1)
        if isinstance(nc, (int, np.integer)) and 1 <= nc <= max_k:
            return int(nc)
        raise ValueError(f"n_components must be an int in [1, {max_k}] or a float in (0, 1)")

    def transform(self, X) -> np.ndarray:
        if not hasattr(self, "components_"):
            raise RuntimeError("PCA is not fitted yet")
        Z = (check_X(X) - self.mean_) @ self.components_.T
        if self.whiten:
            Z /= np.sqrt(self.explained_variance_)
        return Z

    def fit_transform(self, X) -> np.ndarray:
        return self.fit(X).transform(X)

    def inverse_transform(self, Z) -> np.ndarray:
        Z = np.asarray(Z, dtype=float)
        if self.whiten:
            Z = Z * np.sqrt(self.explained_variance_)
        return Z @ self.components_ + self.mean_
