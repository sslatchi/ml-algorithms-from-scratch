"""Draws the figures in docs/: PCA of handwritten digits and decision boundaries of each classifier.

python examples/plots.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.datasets import load_digits, make_moons  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlscratch import PCA, DecisionTreeClassifier, KNeighborsClassifier, LinearSVC, LogisticRegression  # noqa: E402

DOCS = Path(__file__).resolve().parents[1] / "docs"
DOCS.mkdir(exist_ok=True)


def pca_digits() -> None:
    X, y = load_digits(return_X_y=True)
    pca = PCA(2).fit(X)
    Z = pca.transform(X)
    fig, ax = plt.subplots(figsize=(7, 6), dpi=130)
    sc = ax.scatter(Z[:, 0], Z[:, 1], c=y, cmap="tab10", s=9, alpha=0.8)
    ax.legend(*sc.legend_elements(), title="Digit", loc="upper right", fontsize=8, frameon=False)
    share = pca.explained_variance_ratio_.sum() * 100
    ax.set_title(f"64-pixel digits projected to 2 components ({share:.0f}% of variance)")
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(DOCS / "pca_digits.png")
    plt.close(fig)


def boundaries() -> None:
    X, y = make_moons(400, noise=0.25, random_state=0)
    models = {
        "k-NN (k=15)": KNeighborsClassifier(15),
        "Decision tree (depth 6)": DecisionTreeClassifier(max_depth=6),
        "Logistic regression": LogisticRegression(),
        "Linear SVM": LinearSVC(),
    }
    xx, yy = np.meshgrid(np.linspace(-1.6, 2.6, 300), np.linspace(-1.2, 1.7, 220))
    grid = np.c_[xx.ravel(), yy.ravel()]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), dpi=120, sharey=True)
    for ax, (name, model) in zip(axes, models.items(), strict=True):
        model.fit(X, y)
        zz = model.predict(grid).reshape(xx.shape)
        ax.contourf(xx, yy, zz, levels=[-0.5, 0.5, 1.5], colors=["#e8e3dc", "#f4c7c3"])
        ax.scatter(X[:, 0], X[:, 1], c=np.where(y == 1, "#c8302a", "#1b1c1e"), s=8)
        ax.set_title(f"{name}\ntrain accuracy {model.score(X, y):.2f}", fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(DOCS / "decision_boundaries.png")
    plt.close(fig)


if __name__ == "__main__":
    pca_digits()
    boundaries()
    print(f"Saved figures to {DOCS}")
