import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_iris, load_wine

from mlscratch import StandardScaler, train_test_split


def _split(loader):
    X, y = loader(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
    scaler = StandardScaler().fit(Xtr)
    return scaler.transform(Xtr), scaler.transform(Xte), ytr, yte


@pytest.fixture(scope="session")
def iris():
    return _split(load_iris)


@pytest.fixture(scope="session")
def wine():
    return _split(load_wine)


@pytest.fixture(scope="session")
def cancer():
    return _split(load_breast_cancer)


@pytest.fixture()
def rng():
    return np.random.default_rng(42)
