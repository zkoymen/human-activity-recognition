"""Feature-selection study: five complementary sub-experiments.

E2.1  Family ablation      drop one feature family at a time, and keep time or
                           frequency features only.
E2.2  k-curve              accuracy against the number of ANOVA-selected features.
E2.3  Random control       the same k with random features; if the selected subset
                           does not beat it, the selection claim is empty.
E2.4  Model-based ranking  random-forest importance and L1 logistic regression,
                           compared with the ANOVA top-k.
E2.5  Redundancy           greedy correlation pruning, plus exact duplicates.

Every selector is fitted on the training rows only and never sees the test rows.
The curves are scored on the official test split; they describe how accuracy
responds to the input, and no configuration is chosen from them.

Run:  python run.py selection
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

from src.config import K_VALUES, RANDOM_K_REPEATS, SEED
from src.evaluate import (
    load_table,
    plot_family_ablation,
    plot_k_curve,
    plot_top_features,
    save_table,
)
from src.features import (
    correlation_prune,
    deduplicate_columns,
    family_members,
    family_table,
    random_subset,
    sensor_block,
    statistic,
)
from src.io_har import feature_lookup, load_all
from src.models import make_model

FAMILIES = [
    "time_domain",
    "frequency_domain",
    "accelerometer",
    "gyroscope",
    "gravity",
    "jerk",
    "magnitude",
    "angle",
]

PRIMARY_MODEL = "svc"


def main(stages: tuple[str, ...] = ("ablation", "kcurve", "importance", "redundancy")) -> None:
    np.random.seed(SEED)
    data = load_all()
    train, test = data["train"], data["test"]
    X_train, y_train = train.X.to_numpy(), train.y.to_numpy()
    X_test, y_test = test.X.to_numpy(), test.y.to_numpy()
    label = feature_lookup()["name"].values

    baseline_accuracy = fit_and_score(X_train, y_train, X_test, y_test)
    print(f"all features: accuracy={baseline_accuracy:.4f}\n", flush=True)

    if "ablation" in stages:
        ablation = family_ablation(
            X_train, y_train, X_test, y_test, label, baseline_accuracy
        )
        save_table(ablation, "04_family_ablation")
        plot_family_ablation(ablation, baseline_accuracy, "04_family_ablation")

    if "kcurve" in stages:
        curve = k_curve(X_train, y_train, X_test, y_test)
        save_table(curve, "04_k_curve")
        plot_k_curve(curve, "04_k_curve")

    if "importance" in stages:
        importance = importance_table(
            X_train, y_train, X_test, y_test, label, baseline_accuracy
        )
        save_table(importance, "04_feature_importance")
        plot_top_features(importance, "04_top_features")

    if "redundancy" in stages:
        redundancy = redundancy_table(train.X, y_train, X_test, y_test, label)
        save_table(redundancy, "04_redundancy")

    # The summary needs both tables; read them back when only part of the stage ran.
    curve = load_table("04_k_curve")
    redundancy = load_table("04_redundancy")

    summary = pd.DataFrame(
        [
            ("all features", 561, baseline_accuracy),
            (
                "best ANOVA subset",
                int(curve.loc[curve["accuracy"].idxmax(), "k"]),
                float(curve["accuracy"].max()),
            ),
            (
                "correlation-pruned (0.95)",
                int(len(correlation_prune(X_train, 0.95))),
                float(redundancy.loc[redundancy["setting"] == "pruned_0.95", "accuracy"].iloc[0]),
            ),
        ],
        columns=["setting", "n_features", "accuracy"],
    )
    save_table(summary, "04_selection_summary")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def fit_and_score(X_train, y_train, X_test, y_test, columns: np.ndarray | None = None) -> float:
    if columns is not None:
        X_train, X_test = X_train[:, columns], X_test[:, columns]
    pipeline = make_model(PRIMARY_MODEL)
    pipeline.fit(X_train, y_train)
    return float(accuracy_score(y_test, pipeline.predict(X_test)))


def select_columns(X, y, method: str, k: int | None = None, penalty: str = "l2") -> np.ndarray:
    """Indices chosen by a selector on the given training rows."""
    scaler = StandardScaler().fit(X)
    if method == "anova":
        selector = SelectKBest(f_classif, k=k).fit(scaler.transform(X), y)
        return np.where(selector.get_support())[0]
    if method == "l1":
        # In scikit-learn 1.8 the regularisation strength is selected with
        # `l1_ratio`; a pure L1 penalty is l1_ratio=1.0.
        model = LogisticRegression(
            l1_ratio=1.0, solver="saga", C=1.0, max_iter=3000, tol=1e-3,
            random_state=SEED,
        ).fit(scaler.transform(X), y)
        return np.where(np.abs(model.coef_).sum(axis=0) > 1e-6)[0]
    raise KeyError(method)


def family_ablation(X_train, y_train, X_test, y_test, label, baseline_accuracy) -> pd.DataFrame:
    rows = [("all features", 561, baseline_accuracy, 0.0)]
    families = family_table(feature_lookup())

    for family in FAMILIES:
        keep = np.setdiff1d(np.arange(561), indices_of(families, family))
        accuracy = fit_and_score(X_train, y_train, X_test, y_test, keep)
        rows.append(
            (f"without {family.replace('_', ' ')}", len(keep), accuracy,
             accuracy - baseline_accuracy)
        )

    for family, label_text in (
        ("time_domain", "time domain only"),
        ("frequency_domain", "frequency domain only"),
    ):
        keep = indices_of(families, family)
        accuracy = fit_and_score(X_train, y_train, X_test, y_test, keep)
        rows.append((label_text, len(keep), accuracy, accuracy - baseline_accuracy))

    frame = pd.DataFrame(
        rows, columns=["setting", "n_features", "accuracy", "delta_vs_all"]
    )
    print("\nFamily ablation:", flush=True)
    print(frame.to_string(index=False), flush=True)
    return frame


def indices_of(table: pd.DataFrame, family: str) -> np.ndarray:
    """Column positions of a feature family, in positional order."""
    member_set = set(family_members(table, family))
    return np.array(
        [i for i, feature in enumerate(table["feature"]) if feature in member_set]
    )


def k_curve(X_train, y_train, X_test, y_test) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(SEED)
    for k in K_VALUES:
        columns = select_columns(X_train, y_train, "anova", k=k)
        selected = fit_and_score(X_train, y_train, X_test, y_test, columns)
        # The control uses exactly the same number of columns as the selected arm.
        size = columns.size
        random_scores = [
            fit_and_score(
                X_train, y_train, X_test, y_test,
                random_subset(X_train.shape[1], size, rng),
            )
            for _ in range(RANDOM_K_REPEATS)
        ]
        rows.append(
            {
                "k": k,
                "accuracy": selected,
                "random_accuracy": float(np.mean(random_scores)),
                "random_std": float(np.std(random_scores)),
                "random_repeats": RANDOM_K_REPEATS,
                "gain_over_random": selected - float(np.mean(random_scores)),
            }
        )
        print(
            f"k={k:4d} selected={selected:.4f} random={rows[-1]['random_accuracy']:.4f}",
            flush=True,
        )
    return pd.DataFrame(rows)


def importance_table(
    X_train, y_train, X_test, y_test, label, baseline_accuracy
) -> pd.DataFrame:
    """Model-based ranking, plus a top-40 subset scored on the held-out split."""
    from sklearn.ensemble import RandomForestClassifier

    scaler = StandardScaler().fit(X_train)
    scaled = scaler.transform(X_train)

    forest = RandomForestClassifier(
        n_estimators=300, n_jobs=-1, random_state=SEED
    ).fit(scaled, y_train)
    forest_importance = forest.feature_importances_

    l1_model = LogisticRegression(
        l1_ratio=1.0, solver="saga", C=1.0, max_iter=3000, tol=1e-3,
        random_state=SEED,
    ).fit(scaled, y_train)
    l1_importance = np.abs(l1_model.coef_).sum(axis=0)
    l1_importance = l1_importance / l1_importance.max()

    anova = SelectKBest(f_classif, k="all").fit(scaled, y_train).scores_
    anova_importance = anova / anova.max()

    lookup = feature_lookup()
    frame = pd.DataFrame(
        {
            "feature": lookup["feature"],
            "name": lookup["name"],
            "sensor_block": [sensor_block(n) for n in label],
            "statistic": [statistic(n) for n in label],
            "rf_importance": forest_importance,
            "l1_importance": l1_importance,
            "anova_score": anova_importance,
        }
    ).sort_values("rf_importance", ascending=False)

    # Does the model-based ranking actually help? Keep its top 40 and refit.
    top = frame.head(40)["feature"].to_numpy()
    columns = np.array([int(f[1:]) - 1 for f in top])
    top_accuracy = fit_and_score(X_train, y_train, X_test, y_test, columns)
    frame["in_top40"] = frame["feature"].isin(top)
    frame.attrs["top40_accuracy"] = top_accuracy
    print(
        f"\ntop-40 by random forest: accuracy={top_accuracy:.4f} "
        f"(all features: {baseline_accuracy:.4f})",
        flush=True,
    )
    return frame.reset_index(drop=True)


def redundancy_table(X: pd.DataFrame, y_train, X_test, y_test, label) -> pd.DataFrame:
    unique = deduplicate_columns(X)
    rows = [
        ("all features", 561, fit_and_score(X.to_numpy(), y_train, X_test, y_test)),
        (
            "one of each exact duplicate removed",
            int(unique.sum()),
            fit_and_score(
                X.to_numpy(), y_train, X_test, y_test, np.where(unique.values)[0]
            ),
        ),
    ]
    for threshold in (0.99, 0.95, 0.90):
        columns = correlation_prune(X.to_numpy(), threshold)
        rows.append(
            (
                f"pruned_{threshold:.2f}",
                len(columns),
                fit_and_score(X.to_numpy(), y_train, X_test, y_test, columns),
            )
        )
    frame = pd.DataFrame(rows, columns=["setting", "n_features", "accuracy"])
    frame["share_of_features"] = frame["n_features"] / 561
    print("\nRedundancy:", flush=True)
    print(frame.to_string(index=False), flush=True)
    return frame


if __name__ == "__main__":
    main()
