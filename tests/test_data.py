"""Tests for the loader and the feature utilities.

These are the assertions that protect the project from its two known traps: a
label column entering the feature matrix, and duplicated feature names breaking
positional lookups.

Run:  python -m pytest -q
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import (
    CorrelationPruner,
    correlation_prune,
    deduplicate_columns,
    family_members,
    family_table,
    random_subset,
    sensor_block,
    statistic,
)
from src.io_har import feature_lookup, feature_names, load_all, load_test, load_train


@pytest.fixture(scope="module")
def data():
    return load_all()


def test_shapes_match_the_documentation(data):
    assert data["train"].X.shape == (7352, 561)
    assert data["test"].X.shape == (2947, 561)
    assert len(data["train"].y) == 7352
    assert len(data["test"].y) == 2947


def test_subjects_are_disjoint(data):
    assert not set(data["train"].subject) & set(data["test"].subject)
    assert data["train"].subject.nunique() == 21
    assert data["test"].subject.nunique() == 9


def test_labels_cover_six_activities(data):
    for split in data.values():
        assert sorted(split.y.unique()) == [1, 2, 3, 4, 5, 6]


def test_no_missing_values(data):
    for split in data.values():
        assert not split.X.isna().any().any()


def test_feature_names_are_unique_and_positional():
    names = feature_names()
    assert len(names) == 561
    assert names.is_unique
    assert names.iloc[0] == "f0001"
    assert names.iloc[-1] == "f0561"


def test_label_is_not_a_feature(data):
    train = data["train"]
    target = train.y.to_numpy()[:, None]
    assert not np.isclose(train.X.to_numpy(), target).all(axis=0).any()


def test_subject_is_not_a_feature(data):
    train = data["train"]
    subject_values = np.sort(train.subject.unique())
    for column in train.X.columns:
        unique = np.unique(train.X[column].to_numpy())
        if len(unique) == len(subject_values):
            assert not np.allclose(unique, subject_values)


def test_lookup_alignment():
    lookup = feature_lookup()
    assert len(lookup) == 561
    assert lookup["feature"].tolist() == feature_names().tolist()


def test_raw_names_are_duplicated_but_positional_names_are_not():
    lookup = feature_lookup()
    assert lookup["name"].duplicated().sum() == 84
    assert not lookup["feature"].duplicated().any()


def test_family_table_partitions_the_columns():
    table = family_table(feature_lookup())
    time_and_frequency = table["time_domain"] | table["frequency_domain"]
    assert time_and_frequency.sum() == 554
    assert (~time_and_frequency).sum() == 7  # the seven angle features


def test_family_members_are_subset_of_columns():
    table = family_table(feature_lookup())
    columns = set(feature_names())
    for family in ("time_domain", "frequency_domain", "accelerometer", "angle"):
        members = family_members(table, family)
        assert members and set(members).issubset(columns)


def test_sensor_block_and_statistic_helpers():
    assert sensor_block("tBodyAcc-mean()-X") == "body_acc"
    assert sensor_block("tBodyGyroJerk-std()-X") == "body_gyro"
    assert sensor_block("angle(X,gravityMean)") == "orientation"
    assert statistic("tBodyAcc-mean()-X") == "mean"
    assert statistic("tBodyAcc-std()-Y") == "std"
    assert statistic("fBodyAcc-bandsEnergy()-1,8") == "other"


def test_correlation_prune_keeps_one_of_a_correlated_pair():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(500, 1))
    X = np.hstack([base, base * 2, rng.normal(size=(500, 1))])
    kept = correlation_prune(X, threshold=0.95)
    assert len(kept) == 2
    assert 2 in kept


def test_correlation_prune_is_deterministic():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 6))
    X[:, 1] = X[:, 0] + 1e-6
    first = correlation_prune(X, 0.99)
    second = correlation_prune(X, 0.99)
    assert np.array_equal(first, second)


def test_correlation_pruner_learns_columns_from_fit_rows_only():
    rng = np.random.default_rng(2)
    train = rng.normal(size=(300, 4))
    train[:, 1] = train[:, 0] * 3
    pruner = CorrelationPruner(threshold=0.95).fit(train)
    assert np.array_equal(pruner.columns_, correlation_prune(train, 0.95))
    # Held-out rows are only subset: their own correlations play no part.
    held_out = rng.normal(size=(50, 4))
    assert pruner.transform(held_out).shape == (50, len(pruner.columns_))
    assert np.array_equal(pruner.transform(held_out), held_out[:, pruner.columns_])


def test_deduplicate_columns_flags_repeats():
    frame = pd.DataFrame({"a": [1, 2, 3], "b": [1, 2, 3], "c": [1, 2, 4]})
    flags = deduplicate_columns(frame)
    assert flags["a"] and not flags["b"] and flags["c"]


def test_random_subset_is_sorted_and_unique():
    subset = random_subset(561, 50, np.random.default_rng(7))
    assert len(subset) == 50
    assert len(set(subset)) == 50
    assert np.all(np.diff(subset) > 0)
