"""Linear models: softmax logistic regression (gradient descent) and a linear SVM (dual coordinate descent)."""

from __future__ import annotations

import numpy as np

from .base import Estimator, check_X, check_X_y


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)  # stability: exp never overflows
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


class LogisticRegression(Estimator):
    """Multinomial logistic regression with L2 regularization, trained by full-batch gradient descent.

    Loss = mean cross-entropy + (alpha / 2) * ||W||^2. Stops when the loss improves by less than tol.
    """

    def __init__(self, alpha: float = 1e-3, lr: float = 0.5, max_iter: int = 2000, tol: float = 1e-7):
        self.alpha = alpha
        self.lr = lr
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y) -> LogisticRegression:
        X, y = check_X_y(X, y)
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        n, d = X.shape
        k = len(self.classes_)
        Y = np.eye(k)[y_idx]
        W = np.zeros((d, k))
        b = np.zeros(k)
        prev = np.inf
        self.loss_history_ = []
        for _ in range(self.max_iter):
            P = _softmax(X @ W + b)
            loss = -np.mean(np.log(P[np.arange(n), y_idx] + 1e-15)) + 0.5 * self.alpha * np.sum(W**2)
            self.loss_history_.append(float(loss))
            if prev - loss < self.tol:
                break
            prev = loss
            G = (P - Y) / n
            W -= self.lr * (X.T @ G + self.alpha * W)
            b -= self.lr * G.sum(0)
        self.coef_, self.intercept_ = W.T, b
        self.n_iter_ = len(self.loss_history_)
        return self

    def predict_proba(self, X) -> np.ndarray:
        self._check_fitted()
        return _softmax(check_X(X) @ self.coef_.T + self.intercept_)

    def predict(self, X) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


class LinearSVC(Estimator):
    """Soft-margin linear SVM (hinge loss), one-vs-rest for more than two classes.

    Solves the dual problem with coordinate descent (Hsieh et al., 2008, the method behind
    LIBLINEAR): min 1/2 a^T Q a - sum(a) subject to 0 <= a_i <= C, where Q_ij = y_i y_j x_i.x_j.
    Each step updates one a_i in closed form and keeps w = sum(a_i y_i x_i) in sync, so a
    pass over the data costs O(n * d). The bias is learned as an extra constant feature.
    Training stops when the largest KKT violation falls below tol (0.1, LIBLINEAR's default).
    """

    def __init__(self, C: float = 1.0, max_iter: int = 1000, tol: float = 0.1, random_state: int | None = 0):
        if C <= 0:
            raise ValueError("C must be positive")
        self.C = C
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state

    def _fit_binary(self, X: np.ndarray, y: np.ndarray, rng) -> tuple[np.ndarray, float]:
        n, d = X.shape
        Xb = np.c_[X, np.ones(n)]  # constant feature for the bias
        Z = y[:, None] * Xb  # rows y_i * x_i, so the gradient is one dot product
        q = np.einsum("ij,ij->i", Xb, Xb)
        alpha = np.zeros(n)
        w = np.zeros(d + 1)
        C = self.C
        for _ in range(self.max_iter):
            pg_max, pg_min = -np.inf, np.inf
            for i in rng.permutation(n):
                zi = Z[i]
                g = zi @ w - 1.0
                a = alpha[i]
                pg = min(g, 0.0) if a == 0 else max(g, 0.0) if a == C else g  # projected gradient
                pg_max, pg_min = max(pg_max, pg), min(pg_min, pg)
                if pg != 0.0:
                    new = min(max(a - g / q[i], 0.0), C)
                    w += (new - a) * zi
                    alpha[i] = new
            if pg_max - pg_min < self.tol:  # KKT conditions met within tolerance
                break
        self.n_support_ += int(np.count_nonzero(alpha))
        return w[:-1], float(w[-1])

    def fit(self, X, y) -> LinearSVC:
        X, y = check_X_y(X, y)
        self.classes_ = np.unique(y)
        if len(self.classes_) < 2:
            raise ValueError("LinearSVC needs at least two classes")
        rng = np.random.default_rng(self.random_state)
        self.n_support_ = 0
        targets = self.classes_[1:] if len(self.classes_) == 2 else self.classes_
        ws, bs = [], []
        for c in targets:
            w, b = self._fit_binary(X, np.where(y == c, 1.0, -1.0), rng)
            ws.append(w)
            bs.append(b)
        self.coef_, self.intercept_ = np.array(ws), np.array(bs)
        return self

    def decision_function(self, X) -> np.ndarray:
        self._check_fitted()
        scores = check_X(X) @ self.coef_.T + self.intercept_
        return scores[:, 0] if len(self.classes_) == 2 else scores

    def predict(self, X) -> np.ndarray:
        s = self.decision_function(X)
        if len(self.classes_) == 2:
            return self.classes_[(s > 0).astype(int)]
        return self.classes_[np.argmax(s, axis=1)]
