"""Compare each from-scratch model with scikit-learn on three datasets.

python benchmarks/compare.py            # prints a Markdown table
python benchmarks/compare.py --write    # also saves it to benchmarks/RESULTS.md
"""

import sys
import time
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.linear_model import LogisticRegression as SkLogReg
from sklearn.neighbors import KNeighborsClassifier as SkKNN
from sklearn.svm import LinearSVC as SkSVC
from sklearn.tree import DecisionTreeClassifier as SkTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mlscratch import (  # noqa: E402
    DecisionTreeClassifier,
    KNeighborsClassifier,
    LinearSVC,
    LogisticRegression,
    StandardScaler,
    train_test_split,
)

DATASETS = {"Breast cancer": load_breast_cancer, "Wine": load_wine, "Digits": load_digits}
MODELS = {
    "k-NN (k=5)": (lambda: KNeighborsClassifier(5), lambda: SkKNN(5)),
    "Decision tree (depth 8)": (
        lambda: DecisionTreeClassifier(max_depth=8),
        lambda: SkTree(max_depth=8, random_state=0),
    ),
    "Logistic regression": (lambda: LogisticRegression(), lambda: SkLogReg(max_iter=5000)),
    "Linear SVM": (lambda: LinearSVC(), lambda: SkSVC()),
}


def run(make, Xtr, Xte, ytr, yte):
    start = time.perf_counter()
    model = make().fit(Xtr, ytr)
    fit_ms = (time.perf_counter() - start) * 1000
    return float(np.mean(model.predict(Xte) == yte)), fit_ms


def main() -> str:
    lines = [
        "| Dataset | Model | Accuracy (ours) | Accuracy (scikit-learn) | Fit time (ours) |",
        "|---|---|--:|--:|--:|",
    ]
    for dname, loader in DATASETS.items():
        X, y = loader(return_X_y=True)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0)
        scaler = StandardScaler().fit(Xtr)
        Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)
        for mname, (ours, theirs) in MODELS.items():
            acc, ms = run(ours, Xtr, Xte, ytr, yte)
            sk_acc, _ = run(theirs, Xtr, Xte, ytr, yte)
            lines.append(f"| {dname} | {mname} | {acc:.3f} | {sk_acc:.3f} | {ms:.0f} ms |")
    return "\n".join(lines)


if __name__ == "__main__":
    table = main()
    print(table)
    if "--write" in sys.argv:
        out = Path(__file__).with_name("RESULTS.md")
        out.write_text("# Results\n\n30% held-out test split, features standardized.\n\n" + table + "\n")
        print(f"\nSaved to {out}")
