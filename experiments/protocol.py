"""Evaluation-protocol experiment: how much does the split inflate the score?

The dataset ships 10,299 sliding windows of 2.56 s with a 50% overlap. Windows of
the same volunteer are therefore highly similar. When folds are drawn at random,
nearly every test window has a near-duplicate twin of the same person in the
training fold, and the score rises by several points without the model having
learned anything extra.

Two protocols are compared on the same training rows and the same models:

* ``random_cv``    - shuffled 5-fold; volunteers appear in several folds.
* ``grouped_cv``   - 5-fold split by volunteer id; test volunteers are unseen.

Both are cross-validation on the *training* split, so the held-out test set stays
untouched for the headline result in ``02_model_comparison``.

Run:  python run.py protocol
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold, cross_validate

from src.config import CV_FOLDS, SEED
from src.evaluate import (
    PROTOCOLS,
    plot_protocol_gap,
    save_table,
    seed_everything,
)
from src.io_har import load_all
from src.models import DISPLAY_NAMES, MODEL_NAMES, make_model

SCORING = {"accuracy": "accuracy", "macro_f1": "f1_macro"}


def main() -> None:
    seed_everything()
    data = load_all()
    train = data["train"]
    X, y, groups = train.X.to_numpy(), train.y.to_numpy(), train.subject.to_numpy()

    random_cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    grouped_cv = GroupKFold(n_splits=CV_FOLDS)

    rows = []
    for name in MODEL_NAMES:
        for protocol, splitter in (("random_cv", random_cv), ("grouped_cv", grouped_cv)):
            scores = cross_validate(
                make_model(name),
                X,
                y,
                groups=groups if protocol == "grouped_cv" else None,
                cv=splitter,
                scoring=SCORING,
                n_jobs=1,
                return_train_score=False,
            )
            rows.append(
                {
                    "model": name,
                    "model_label": DISPLAY_NAMES[name],
                    "protocol": protocol,
                    "protocol_label": PROTOCOLS[protocol],
                    "accuracy_mean": scores["test_accuracy"].mean(),
                    "accuracy_std": scores["test_accuracy"].std(),
                    "macro_f1_mean": scores["test_macro_f1"].mean(),
                    "macro_f1_std": scores["test_macro_f1"].std(),
                    "fit_seconds": scores["fit_time"].sum(),
                }
            )
            print(
                f"{name:14s} {protocol:11s} accuracy={rows[-1]['accuracy_mean']:.4f} "
                f"+- {rows[-1]['accuracy_std']:.4f}",
                flush=True,
            )

    results = pd.DataFrame(rows)

    # The gap is the actual finding: one row per model.
    wide = results.pivot(index="model", columns="protocol", values="accuracy_mean")
    gap = pd.DataFrame(
        {
            "model": wide.index,
            "accuracy_random_cv": wide["random_cv"].values,
            "accuracy_grouped_cv": wide["grouped_cv"].values,
        }
    )
    gap["gap_points"] = (gap["accuracy_random_cv"] - gap["accuracy_grouped_cv"]) * 100
    gap = gap.sort_values("gap_points", ascending=False)

    save_table(results, "03_protocol_comparison")
    save_table(gap, "03_protocol_gap")
    plot_protocol_gap(results, "03_protocol_gap")

    print("\nMean gap: "
          f"{gap['gap_points'].mean():.2f} accuracy points "
          f"(random CV minus grouped CV)", flush=True)


if __name__ == "__main__":
    main()
