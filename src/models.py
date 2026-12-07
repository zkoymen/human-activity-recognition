"""Model zoo and the fitted preprocessing pipeline.

Every model is wrapped in the same ``Pipeline`` so that scaling and feature
selection are fitted on the training fold only. Hyper-parameter grids are kept
small on purpose: 7,352 x 561 is enough for a linear model to converge in
seconds, but a blind grid search over an RBF kernel would run for hours.
"""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import SEED

# Model identifiers used in every table and figure.
MODEL_NAMES = ["logreg", "random_forest", "svc", "knn", "naive_bayes"]

DISPLAY_NAMES = {
    "logreg": "Logistic regression",
    "random_forest": "Random forest",
    "svc": "SVM (RBF)",
    "knn": "k-NN",
    "naive_bayes": "Gaussian naive Bayes",
}


def make_estimator(name: str, probability: bool = False):
    """Fresh estimator instance, with the seed fixed for reproducibility."""
    if name == "logreg":
        return LogisticRegression(max_iter=2000, C=1.0, random_state=SEED)
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=300, n_jobs=-1, random_state=SEED
        )
    if name == "svc":
        # Probabilities are only needed for the demo, where they are requested
        # explicitly; Platt scaling roughly triples the fit time.
        return SVC(
            kernel="rbf", C=10.0, probability=probability, random_state=SEED
        )
    if name == "knn":
        return KNeighborsClassifier(n_neighbors=7, n_jobs=-1)
    if name == "naive_bayes":
        return GaussianNB()
    raise KeyError(f"unknown model {name!r}")


def make_pipeline(estimator, selector=None) -> Pipeline:
    """Scaler, optional feature selector and estimator, in that order."""
    steps = [("scaler", StandardScaler())]
    if selector is not None:
        steps.append(("selector", selector))
    steps.append(("model", estimator))
    return Pipeline(steps)


def make_model(name: str, selector=None, probability: bool = False) -> Pipeline:
    return make_pipeline(make_estimator(name, probability), selector)


# Small, defensible grids. Sized so that a full sweep finishes during a coffee
# break rather than overnight.
PARAM_GRIDS = {
    "logreg": {"model__C": [0.1, 1.0, 10.0]},
    "random_forest": {
        "model__n_estimators": [300],
        "model__max_features": ["sqrt", 0.1],
        "model__min_samples_leaf": [1, 2],
    },
    "svc": {"model__C": [1.0, 10.0, 100.0], "model__gamma": ["scale", 0.01]},
    "knn": {"model__n_neighbors": [3, 7, 15], "model__weights": ["uniform", "distance"]},
    "naive_bayes": {"model__var_smoothing": [1e-9, 1e-8, 1e-7]},
}

# SVC with probability estimates is the only model whose cost changes noticeably
# with the feature count, so the k-curve uses a lighter version of it.
FAST_SVC_C = 10.0
