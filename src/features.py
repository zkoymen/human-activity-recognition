"""Feature taxonomy and selection utilities.

The 561 descriptors were published as pre-computed numbers with no grouping, yet
they follow a strict naming convention. Tagging them by family is what makes the
ablations and the "which features matter" discussion possible.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Families are matched against the descriptive name of each feature, in the order
# below. A feature may belong to several families (an accelerometer jerk magnitude
# is body + accelerometer + jerk + magnitude at once).
_FAMILY_PATTERNS = {
    "time_domain": r"^tBody|^tGravity",
    "frequency_domain": r"^fBody|^fGravity",
    "accelerometer": r"Acc",
    "gyroscope": r"Gyro",
    "gravity": r"Gravity|gravity",
    "jerk": r"Jerk",
    "magnitude": r"Mag",
    "angle": r"^angle",
    "energy": r"bandsEnergy",
    "mean": r"mean\(\)|Mean",
    "std": r"std\(\)",
    "entropy": r"entropy",
    "correlation": r"correlation",
    "frequency_stats": r"iqr|skewness|kurtosis|sma|maxInds|arCoeff",
}

_STATISTIC_SUFFIX = re.compile(r"-(mean\(\)|std\(\)|mad\(\)|max\(\)|min\(\)|sma\(\)|energy\(\)|"
                               r"iqr\(\)|entropy\(\)|arCoeff\(\)|correlation\(\)|"
                               r"maxInds\(\)|skewness\(\)|kurtosis\(\))")

SENSOR_BLOCKS = [
    ("body_acc", r"^tBodyAcc|^fBodyAcc|^tBodyAccJerk|^fBodyAccJerk|^tBodyAccMag|^fBodyAccMag"),
    ("body_gyro", r"^tBodyGyro|^fBodyGyro|^tBodyGyroJerk|^fBodyGyroJerk|^tBodyGyroMag|^fBodyGyroMag"),
    ("gravity", r"^tGravityAcc|^tGravityAccMag|^fGravity"),
    ("orientation", r"^angle"),
]


def family_table(lookup: pd.DataFrame) -> pd.DataFrame:
    """One boolean column per family, plus the positional and descriptive names."""
    table = pd.DataFrame({"feature": lookup["feature"].values, "name": lookup["name"].values})
    for family, pattern in _FAMILY_PATTERNS.items():
        table[family] = lookup["name"].str.contains(pattern, regex=True).values
    return table


def family_members(table: pd.DataFrame, family: str) -> list[str]:
    """Positional names (``f0123``) of the features that belong to ``family``."""
    if family not in _FAMILY_PATTERNS:
        raise KeyError(f"unknown family {family!r}")
    return table.loc[table[family], "feature"].tolist()


def sensor_block(name: str) -> str:
    """Coarse sensor block used when a descriptive label is needed in the report."""
    for block, pattern in SENSOR_BLOCKS:
        if re.search(pattern, name):
            return block
    return "other"


def statistic(name: str) -> str:
    """Summary statistic encoded in a feature name (``mean``, ``std``, ...)."""
    match = _STATISTIC_SUFFIX.search(name)
    if match is None:
        return "other"
    return match.group(1).replace("()", "")


def read_features() -> pd.DataFrame:
    """Family table for every feature, built from the published name lookup."""
    from src.io_har import feature_lookup

    return family_table(feature_lookup())


def correlation_prune(
    X: np.ndarray, threshold: float = 0.95, keep: np.ndarray | None = None
) -> np.ndarray:
    """Indices kept after greedily removing one feature of every correlated pair.

    Features are visited in the given order and a feature is dropped when its
    absolute correlation with an already kept feature reaches ``threshold``.
    Deterministic, so the same fold gives the same subset.
    """
    order = np.arange(X.shape[1]) if keep is None else np.asarray(keep)
    if X.shape[1] == 0:
        return order
    correlation = np.abs(np.corrcoef(X[:, order].T))
    correlation = np.nan_to_num(correlation)
    dropped = np.zeros(len(order), dtype=bool)
    for i in range(len(order)):
        if dropped[i]:
            continue
        redundant = correlation[i] >= threshold
        redundant[: i + 1] = False
        dropped |= redundant
    return order[~dropped]


class CorrelationPruner(BaseEstimator, TransformerMixin):
    """Pipeline step wrapping ``correlation_prune``.

    The kept columns are decided in ``fit``, so inside a pipeline they come from
    the training rows only and the held-out rows are merely subset.
    """

    def __init__(self, threshold: float = 0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        self.columns_ = correlation_prune(np.asarray(X, dtype=float), self.threshold)
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def transform(self, X):
        return np.asarray(X)[:, self.columns_]


def deduplicate_columns(X: pd.DataFrame) -> pd.Series:
    """Flag columns whose values are identical to an earlier column."""
    duplicated = X.T.duplicated(keep="first")
    return pd.Series(~duplicated.values, index=X.columns, name="unique")


def random_subset(n_features: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Sorted random subset of size ``k``; the control arm of the k-curve."""
    return np.sort(rng.choice(n_features, size=k, replace=False))
