import numpy as np
import pytest
from sklearn.metrics import confusion_matrix as sk_cm
from sklearn.metrics import precision_recall_fscore_support

from mlscratch import StandardScaler, accuracy_score, confusion_matrix, precision_recall_f1, train_test_split
from mlscratch.base import check_X_y


def test_metrics_match_sklearn(rng):
    y_true = rng.integers(0, 4, 300)
    y_pred = np.where(rng.random(300) < 0.7, y_true, rng.integers(0, 4, 300))
    assert accuracy_score(y_true, y_pred) == np.mean(y_true == y_pred)
    assert (confusion_matrix(y_true, y_pred) == sk_cm(y_true, y_pred)).all()
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average=avg)
        assert np.allclose(precision_recall_f1(y_true, y_pred, average=avg), (p, r, f))


def test_stratified_split_keeps_class_balance(rng):
    y = np.r_[np.zeros(80), np.ones(20)]
    X = rng.normal(size=(100, 3))
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=1)
    assert len(Xtr) + len(Xte) == 100
    assert np.isclose(yte.mean(), 0.2)
    assert np.isclose(ytr.mean(), 0.2)


def test_split_is_reproducible(rng):
    X, y = rng.normal(size=(40, 2)), rng.integers(0, 2, 40)
    a = train_test_split(X, y, random_state=7)
    b = train_test_split(X, y, random_state=7)
    assert all((p == q).all() for p, q in zip(a, b, strict=True))


def test_scaler_handles_constant_columns(rng):
    X = np.c_[rng.normal(5, 2, 100), np.full(100, 3.0)]
    Z = StandardScaler().fit_transform(X)
    assert np.allclose(Z[:, 0].mean(), 0) and np.allclose(Z[:, 0].std(), 1)
    assert np.allclose(Z[:, 1], 0)


@pytest.mark.parametrize(
    ("X", "y"),
    [([1, 2, 3], [0, 1, 0]), ([[1], [2]], [0, 1, 0]), ([[np.nan]], [0]), (np.zeros((0, 2)), [])],
)
def test_input_validation(X, y):
    with pytest.raises(ValueError):
        check_X_y(X, y)
