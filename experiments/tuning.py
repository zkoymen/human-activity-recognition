"""Light hyper-parameter tuning with grouped cross-validation.

Grids are deliberately small (see ``src/models.PARAM_GRIDS``): the goal is a
defensible, reproducible model, not a leaderboard entry. The search runs on the
training split with volunteer-disjoint folds, so the reported score is honest.

Run:  python run.py tune
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, GroupKFold

from src.config import CV_FOLDS, SEED
from src.evaluate import save_json, save_table
from src.io_har import load_all
from src.models import MODEL_NAMES, PARAM_GRIDS, make_model


def main() -> None:
    np.random.seed(SEED)
    train = load_all()["train"]
    X, y, groups = train.X.to_numpy(), train.y.to_numpy(), train.subject.to_numpy()
    splitter = GroupKFold(n_splits=CV_FOLDS)

    rows, best_params = [], {}
    for name in MODEL_NAMES:
        search = GridSearchCV(
            make_model(name),
            PARAM_GRIDS[name],
            scoring="accuracy",
            cv=splitter,
            n_jobs=1,
            return_train_score=False,
        )
        search.fit(X, y, groups=groups)
        best_params[name] = search.best_params_
        rows.append(
            {
                "model": name,
                "best_accuracy": search.best_score_,
                "best_params": str(search.best_params_),
                "candidates": len(search.cv_results_["params"]),
            }
        )
        print(f"{name:14s} best={search.best_score_:.4f} {search.best_params_}", flush=True)

    frame = pd.DataFrame(rows).sort_values("best_accuracy", ascending=False)
    save_table(frame, "05_tuning")
    save_json(best_params, "best_params")

    table = pd.DataFrame(
        [
            {
                "model": name,
                **{
                    key.replace("model__", ""): value
                    for key, value in params.items()
                },
            }
            for name, params in best_params.items()
        ]
    )
    save_table(table, "05_best_hyperparameters")


if __name__ == "__main__":
    main()
