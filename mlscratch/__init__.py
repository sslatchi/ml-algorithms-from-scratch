"""Classic machine learning algorithms implemented from scratch with NumPy."""

from .knn import KNeighborsClassifier
from .linear import LinearSVC, LogisticRegression
from .metrics import accuracy_score, confusion_matrix, precision_recall_f1
from .pca import PCA
from .preprocessing import StandardScaler, train_test_split
from .tree import DecisionTreeClassifier

__all__ = [
    "PCA",
    "DecisionTreeClassifier",
    "KNeighborsClassifier",
    "LinearSVC",
    "LogisticRegression",
    "StandardScaler",
    "accuracy_score",
    "confusion_matrix",
    "precision_recall_f1",
    "train_test_split",
]
__version__ = "1.0.0"
