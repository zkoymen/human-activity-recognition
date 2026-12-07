"""Data audit: shapes, class balance, feature quality and redundancy.

Everything the "Data overview" and "Data preparation" sections of the report
need comes out of this script. It writes tables only; no modelling happens here.

Run:  python run.py audit
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import ACTIVITIES
from src.evaluate import plot_confusion, save_figure, save_table
from src.features import family_table, correlation_prune, sensor_block, statistic
from src.io_har import feature_lookup, load_all

import matplotlib.pyplot as plt


def main() -> None:
    data = load_all()
    train, test = data["train"], data["test"]

    summary = build_summary(train, test)
    save_table(summary, "01_dataset_summary")

    balance = build_balance(train, test)
    save_table(balance, "01_class_balance")

    quality = build_quality(train)
    save_table(quality, "01_feature_quality")

    outliers, by_activity = build_outliers(train)
    save_table(outliers, "01_outliers")
    save_table(by_activity, "01_outliers_by_activity")

    lookup = feature_lookup()
    families = family_table(lookup)
    families.insert(2, "sensor_block", [sensor_block(n) for n in lookup["name"]])
    families.insert(3, "statistic", [statistic(n) for n in lookup["name"]])
    families["unique_values"] = train.X.nunique().values
    families["mean_abs_z"] = np.abs(
        (train.X - train.X.mean()) / train.X.std(ddof=0)
    ).mean().values
    families.to_csv(
        "results/tables/01_feature_families.csv", index=False
    )

    plot_balance(balance)
    plot_subject_coverage(train, test)


def build_summary(train, test) -> pd.DataFrame:
    rows = [
        ("windows_train", len(train)),
        ("windows_test", len(test)),
        ("windows_total", len(train) + len(test)),
        ("features", train.X.shape[1]),
        ("subjects_train", train.subject.nunique()),
        ("subjects_test", test.subject.nunique()),
        ("classes", train.y.nunique()),
        ("missing_values", int(train.X.isna().sum().sum() + test.X.isna().sum().sum())),
        ("constant_features", int((train.X.std(ddof=0) == 0).sum())),
        ("duplicate_feature_names", int(feature_lookup()["name"].duplicated().sum())),
        ("identical_feature_pairs", int(identical_columns(train.X))),
        ("majority_baseline", float(train.y.value_counts(normalize=True).max())),
    ]
    return pd.DataFrame(rows, columns=["metric", "value"])


def build_balance(train, test) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "activity": ACTIVITIES,
            "train_count": train.y.value_counts().sort_index().values,
            "test_count": test.y.value_counts().sort_index().values,
        }
    )
    frame["train_share"] = frame["train_count"] / len(train)
    frame["test_share"] = frame["test_count"] / len(test)
    return frame


def build_quality(train: pd.DataFrame) -> pd.DataFrame:
    """Per-feature diagnostics that the preparation section can quote."""
    X = train.X
    z_scores = (X - X.mean()) / X.std(ddof=0)
    outliers = (z_scores.abs() > 5).sum()
    correlation = np.abs(np.corrcoef(X.to_numpy().T))
    np.fill_diagonal(correlation, 0)

    rows = [
        ("features", X.shape[1]),
        ("features_with_outliers_beyond_5sd", int((outliers > 0).sum())),
        ("total_outlier_values", int(outliers.sum())),
        ("share_of_values_beyond_5sd", float(outliers.sum() / X.size)),
        ("pairs_above_0.95", int((correlation > 0.95).sum() / 2)),
        ("pairs_above_0.99", int((correlation > 0.99).sum() / 2)),
        ("features_after_correlation_pruning", len(correlation_prune(X.to_numpy(), 0.95))),
        ("features_after_correlation_pruning_0.99", len(correlation_prune(X.to_numpy(), 0.99))),
        ("feature_min", float(X.to_numpy().min())),
        ("feature_max", float(X.to_numpy().max())),
    ]
    return pd.DataFrame(rows, columns=["check", "value"])


def build_outliers(train) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extreme values under four common rules, and where they occur.

    The z-score rules assume a roughly normal column; the IQR rules do not. Both
    are computed per feature on the training rows. The breakdown by activity
    tells whether flagged values are scattered noise or belong to particular
    movements.
    """
    X = train.X
    z_scores = ((X - X.mean()) / X.std(ddof=0)).abs()
    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    iqr = q3 - q1

    masks = {
        "z_above_3": z_scores > 3,
        "z_above_5": z_scores > 5,
        "iqr_1.5": (X < q1 - 1.5 * iqr) | (X > q3 + 1.5 * iqr),
        "iqr_3.0": (X < q1 - 3.0 * iqr) | (X > q3 + 3.0 * iqr),
    }
    rows = []
    for rule, mask in masks.items():
        flagged_rows = mask.any(axis=1)
        rows.append(
            {
                "rule": rule,
                "flagged_values": int(mask.to_numpy().sum()),
                "share_of_values": float(mask.to_numpy().mean()),
                "features_affected": int(mask.any(axis=0).sum()),
                "windows_affected": int(flagged_rows.sum()),
                "share_of_windows": float(flagged_rows.mean()),
            }
        )
    summary = pd.DataFrame(rows)

    labels = train.y.to_numpy()
    strict = masks["z_above_5"].to_numpy()
    activity_rows = []
    for code, activity in enumerate(ACTIVITIES, start=1):
        rows_of_activity = labels == code
        activity_rows.append(
            {
                "activity": activity,
                "windows": int(rows_of_activity.sum()),
                "z5_values": int(strict[rows_of_activity].sum()),
                "z5_values_per_window": float(strict[rows_of_activity].sum(axis=1).mean()),
                "share_of_all_z5_values": float(strict[rows_of_activity].sum() / strict.sum()),
            }
        )
    return summary, pd.DataFrame(activity_rows)


def identical_columns(X: pd.DataFrame) -> int:
    """Number of columns whose values repeat an earlier column exactly."""
    hashed = {}
    duplicates = 0
    for column in X.columns:
        key = hash(np.round(X[column].to_numpy(), 10).tobytes())
        if key in hashed:
            duplicates += 1
        else:
            hashed[key] = column
    return duplicates


def plot_balance(balance: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    positions = np.arange(len(balance))
    width = 0.38
    ax.bar(positions - width / 2, balance["train_count"], width, label="Train (21 subjects)")
    ax.bar(positions + width / 2, balance["test_count"], width, label="Test (9 subjects)")
    ax.set_xticks(positions)
    ax.set_xticklabels(
        [a.replace("WALKING_", "WALK ").replace("_", " ").title() for a in balance["activity"]],
        rotation=20,
        ha="right",
        fontsize=8,
    )
    ax.set_ylabel("Windows")
    ax.set_title("Class distribution of the official split")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, "01_class_balance")


def plot_subject_coverage(train, test) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    train_counts = train.subject.value_counts().sort_index()
    test_counts = test.subject.value_counts().sort_index()
    subjects = range(1, 31)
    ax.bar(
        subjects,
        [train_counts.get(s, 0) for s in subjects],
        color="#3b6ea5",
        label="Train",
    )
    ax.bar(
        subjects,
        [test_counts.get(s, 0) for s in subjects],
        bottom=[train_counts.get(s, 0) for s in subjects],
        color="#c9873b",
        label="Test",
    )
    ax.set_xlabel("Volunteer id")
    ax.set_ylabel("Windows")
    ax.set_xticks(list(subjects))
    ax.set_title("Windows per volunteer, coloured by split", pad=20)
    # Above the axes: inside, the legend would cover the bars of volunteers 1-3.
    ax.legend(fontsize=8, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              frameon=False)
    fig.tight_layout()
    save_figure(fig, "01_subject_coverage")


if __name__ == "__main__":
    main()
