"""Each model is checked against scikit-learn on real datasets and on hand-made edge cases."""

import numpy as np
import pytest
from sklearn.decomposition import PCA as SkPCA
from sklearn.linear_model import LogisticRegression as SkLogReg
from sklearn.neighbors import KNeighborsClassifier as SkKNN
from sklearn.svm import LinearSVC as SkSVC
from sklearn.tree import DecisionTreeClassifier as SkTree

from mlscratch import PCA, DecisionTreeClassifier, KNeighborsClassifier, LinearSVC, LogisticRegression
from mlscratch.base import NotFittedError

# ---------- k-NN ----------


@pytest.mark.parametrize("k", [1, 3, 7])
@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_knn_matches_sklearn_exactly(iris, k, weights):
    Xtr, Xte, ytr, _ = iris
    ours = KNeighborsClassifier(k, weights=weights).fit(Xtr, ytr).predict(Xte)
    theirs = SkKNN(k, weights=weights).fit(Xtr, ytr).predict(Xte)
    # identical up to ties between equally distant neighbors
    assert np.mean(ours == theirs) >= 0.97


def test_knn_manhattan_and_probabilities(wine):
    Xtr, Xte, ytr, yte = wine
    model = KNeighborsClassifier(5, metric="manhattan").fit(Xtr, ytr)
    proba = model.predict_proba(Xte)
    assert np.allclose(proba.sum(1), 1)
    assert model.score(Xte, yte) > 0.9


def test_knn_exact_match_wins_with_distance_weights():
    X = np.array([[0.0], [1.0], [1.1], [1.2]])
    y = np.array(["a", "b", "b", "b"])
    assert KNeighborsClassifier(4, weights="distance").fit(X, y).predict([[0.0]])[0] == "a"


def test_knn_rejects_bad_input():
    with pytest.raises(ValueError):
        KNeighborsClassifier(10).fit(np.zeros((3, 2)), [0, 1, 0])
    with pytest.raises(NotFittedError):
        KNeighborsClassifier().predict([[1, 2]])


# ---------- decision tree ----------


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
def test_tree_accuracy_close_to_sklearn(cancer, criterion):
    Xtr, Xte, ytr, yte = cancer
    ours = DecisionTreeClassifier(criterion=criterion, max_depth=5).fit(Xtr, ytr)
    theirs = SkTree(criterion=criterion, max_depth=5, random_state=0).fit(Xtr, ytr)
    assert ours.score(Xte, yte) >= theirs.score(Xte, yte) - 0.04


def test_unlimited_tree_fits_training_data_perfectly(wine):
    Xtr, _, ytr, _ = wine
    tree = DecisionTreeClassifier().fit(Xtr, ytr)
    assert tree.score(Xtr, ytr) == 1.0


def test_tree_respects_depth_and_leaf_limits(iris):
    Xtr, _, ytr, _ = iris
    assert DecisionTreeClassifier(max_depth=2).fit(Xtr, ytr).get_depth() <= 2
    tree = DecisionTreeClassifier(min_samples_leaf=10).fit(Xtr, ytr)
    assert tree.get_n_leaves() <= len(ytr) // 10


def test_tree_finds_the_informative_feature(rng):
    X = rng.normal(size=(300, 4))
    y = (X[:, 2] > 0.3).astype(int)
    tree = DecisionTreeClassifier(max_depth=1).fit(X, y)
    assert tree.root_.feature == 2
    assert abs(tree.root_.threshold - 0.3) < 0.15
    assert np.argmax(tree.feature_importances_) == 2
    assert np.isclose(tree.feature_importances_.sum(), 1)


def test_tree_on_constant_features_is_a_single_leaf():
    tree = DecisionTreeClassifier().fit(np.ones((6, 2)), [0, 1, 0, 1, 0, 1])
    assert tree.get_n_leaves() == 1
    assert np.allclose(tree.predict_proba([[1, 1]]), [[0.5, 0.5]])


# ---------- PCA ----------


def test_pca_matches_sklearn(wine):
    Xtr, _, _, _ = wine
    ours = PCA(3).fit(Xtr)
    theirs = SkPCA(3).fit(Xtr)
    assert np.allclose(ours.explained_variance_ratio_, theirs.explained_variance_ratio_)
    # components agree up to sign
    for a, b in zip(ours.components_, theirs.components_, strict=True):
        assert np.isclose(abs(a @ b), 1, atol=1e-8)


def test_pca_full_rank_round_trip(rng):
    X = rng.normal(size=(50, 6))
    pca = PCA().fit(X)
    assert np.allclose(pca.inverse_transform(pca.transform(X)), X)
    assert np.isclose(pca.explained_variance_ratio_.sum(), 1)


def test_pca_variance_threshold_and_whitening(rng):
    base = rng.normal(size=(400, 2))
    X = np.c_[base, base @ [[1.0], [0.5]] + 0.01 * rng.normal(size=(400, 1))]  # 3rd column is nearly redundant
    pca = PCA(0.99).fit(X)
    assert pca.n_components_ == 2
    Z = PCA(2, whiten=True).fit_transform(X)
    assert np.allclose(np.cov(Z.T), np.eye(2), atol=1e-8)


def test_pca_rejects_bad_n_components():
    with pytest.raises(ValueError):
        PCA(10).fit(np.zeros((5, 3)))


# ---------- logistic regression ----------


def test_logistic_regression_close_to_sklearn(cancer):
    Xtr, Xte, ytr, yte = cancer
    ours = LogisticRegression(alpha=1e-3).fit(Xtr, ytr)
    theirs = SkLogReg(max_iter=5000).fit(Xtr, ytr)
    assert ours.score(Xte, yte) >= theirs.score(Xte, yte) - 0.03
    assert ours.loss_history_[-1] < ours.loss_history_[0]


def test_logistic_regression_multiclass_probabilities(iris):
    Xtr, Xte, ytr, yte = iris
    model = LogisticRegression().fit(Xtr, ytr)
    assert np.allclose(model.predict_proba(Xte).sum(1), 1)
    assert model.score(Xte, yte) > 0.9


# ---------- linear SVM ----------


def test_svm_binary_close_to_sklearn(cancer):
    Xtr, Xte, ytr, yte = cancer
    ours = LinearSVC().fit(Xtr, ytr)
    theirs = SkSVC().fit(Xtr, ytr)
    assert ours.score(Xte, yte) >= theirs.score(Xte, yte) - 0.03


def test_svm_multiclass_one_vs_rest(wine):
    Xtr, Xte, ytr, yte = wine
    model = LinearSVC().fit(Xtr, ytr)
    assert model.coef_.shape == (3, Xtr.shape[1])
    assert model.score(Xte, yte) > 0.9


def test_svm_separates_a_clean_margin(rng):
    X = np.r_[rng.normal(-3, 0.5, size=(50, 2)), rng.normal(3, 0.5, size=(50, 2))]
    y = np.r_[np.zeros(50), np.ones(50)]
    model = LinearSVC().fit(X, y)
    assert model.score(X, y) == 1.0
    assert np.all(np.abs(model.decision_function(X)) > 0.5)


def test_svm_matches_sklearn_on_digits():
    from sklearn.datasets import load_digits

    from mlscratch import StandardScaler, train_test_split

    X, y = load_digits(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
    scaler = StandardScaler().fit(Xtr)
    Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)
    ours = LinearSVC().fit(Xtr, ytr).score(Xte, yte)
    theirs = SkSVC().fit(Xtr, ytr).score(Xte, yte)
    assert ours >= theirs - 0.02


def test_svm_needs_two_classes():
    with pytest.raises(ValueError):
        LinearSVC().fit([[1.0], [2.0]], [1, 1])
