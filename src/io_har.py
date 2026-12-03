"""Dataset ingestion and integrity checks for the UCI HAR files.

The published archive stores each split as five whitespace-separated text files,
and two details are easy to get wrong:

* Some mirrors ship ``X_train.txt``/``X_test.txt`` with 563 columns, i.e. the 561
  descriptors followed by the subject id and the activity label. Others ship the
  561 descriptors only. Both layouts are accepted here, the trailing columns are
  dropped when present, and a guard then verifies that no label or identifier
  survived into the feature matrix.
* ``features.txt`` lists 561 rows but only 477 distinct names, so columns are
  addressed positionally (``f0001`` .. ``f0561``) and the raw names stay in a
  lookup table.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from src.config import ACTIVITIES, DATASET_DIR, N_FEATURES


@dataclass(frozen=True)
class HARData:
    """Feature matrix, labels and subject ids for one split."""

    X: pd.DataFrame
    y: pd.Series
    subject: pd.Series

    def __len__(self) -> int:
        return len(self.X)


def _read_matrix(path) -> pd.DataFrame:
    # np.loadtxt is roughly twice as fast as the pandas parser on these files.
    return pd.DataFrame(np.loadtxt(path, dtype=np.float64))


def _read_vector(path) -> pd.Series:
    return pd.read_csv(path, sep=r"\s+", header=None)[0].astype(int)


@lru_cache(maxsize=1)
def feature_names() -> pd.Series:
    """Positional names ``f0001..f0561``, unaffected by duplicated raw names."""
    rows = pd.read_csv(DATASET_DIR / "features.txt", sep=r"\s+", header=None)
    return pd.Series([f"f{i:04d}" for i in range(1, len(rows) + 1)], name="feature")


@lru_cache(maxsize=1)
def feature_lookup() -> pd.DataFrame:
    """Original descriptive names, aligned to the positional columns."""
    raw = pd.read_csv(
        DATASET_DIR / "features.txt", sep=r"\s+", header=None, names=["index", "name"]
    )
    raw["feature"] = feature_names().values
    return raw[["feature", "name"]]


@lru_cache(maxsize=1)
def activity_names() -> list[str]:
    raw = pd.read_csv(
        DATASET_DIR / "activity_labels.txt",
        sep=r"\s+",
        header=None,
        names=["code", "name"],
    )
    names = raw.sort_values("code")["name"].tolist()
    assert names == ACTIVITIES, f"unexpected activity labels: {names}"
    return names


def _load_split(split: str) -> HARData:
    base = DATASET_DIR / split
    matrix = _read_matrix(base / f"X_{split}.txt")
    labels = _read_vector(base / f"y_{split}.txt")
    subjects = _read_vector(base / f"subject_{split}.txt")

    features = _strip_trailing_columns(matrix, labels, subjects, split)
    _check_features(features, labels, subjects, split)

    X = pd.DataFrame(features.to_numpy(), columns=feature_names())
    return HARData(
        X=X,
        y=pd.Series(labels.to_numpy(), name="activity"),
        subject=pd.Series(subjects.to_numpy(), name="subject"),
    )


def _strip_trailing_columns(
    matrix: pd.DataFrame, labels: pd.Series, subjects: pd.Series, split: str
) -> pd.DataFrame:
    """Return the 561 descriptor columns, discarding a redundant id/label tail."""
    n_cols = matrix.shape[1]
    assert n_cols in (N_FEATURES, N_FEATURES + 2), (
        f"{split}: expected {N_FEATURES} or {N_FEATURES + 2} columns, found {n_cols}"
    )
    if n_cols == N_FEATURES + 2:
        # The tail must be exactly the side files, otherwise our mapping is wrong.
        assert np.allclose(matrix.iloc[:, -2].to_numpy(), subjects.to_numpy()), (
            f"{split}: column -2 is not the subject id"
        )
        assert np.allclose(matrix.iloc[:, -1].to_numpy(), labels.to_numpy()), (
            f"{split}: column -1 is not the activity label"
        )
        return matrix.iloc[:, :N_FEATURES]
    return matrix


def _check_features(
    features: pd.DataFrame, labels: pd.Series, subjects: pd.Series, split: str
) -> None:
    """Guards against the label or the subject id reaching the model."""
    assert features.shape[1] == N_FEATURES, f"{split}: wrong feature count"
    assert len(features) == len(labels) == len(subjects), f"{split}: length mismatch"
    assert not features.isna().any().any(), f"{split}: unexpected missing values"
    assert set(labels.unique()) == set(range(1, 7)), f"{split}: bad label codes"

    values = features.to_numpy()
    # A column that equals the label converts the task into a lookup table.
    target = labels.to_numpy()[:, None]
    assert not np.isclose(values, target).all(axis=0).any(), (
        f"{split}: a feature column equals the activity label"
    )
    # The 30 subject ids occupy one column; descriptors never take 30 such values.
    subject_values = np.sort(subjects.unique())
    for column in range(values.shape[1]):
        column_unique = np.unique(values[:, column])
        if len(column_unique) == len(subject_values):
            assert not np.allclose(column_unique, subject_values), (
                f"{split}: a feature column looks like the subject id"
            )


def load_train() -> HARData:
    return _load_split("train")


def load_test() -> HARData:
    return _load_split("test")


def load_all() -> dict[str, HARData]:
    """Both splits, plus the checks that need to see them together."""
    train, test = load_train(), load_test()
    shared = set(train.subject.unique()) & set(test.subject.unique())
    assert not shared, f"subjects appear in both splits: {sorted(shared)}"
    assert len(train) + len(test) == 10299, "unexpected number of windows"
    return {"train": train, "test": test}
