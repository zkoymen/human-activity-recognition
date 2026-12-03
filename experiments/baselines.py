"""Model comparison on the official subject-disjoint split.

All five models see exactly the same training rows, the same scaling and the same
held-out test set. The only thing that changes is the classifier, which is what
makes the comparison table meaningful.

Run:  python run.py baselines
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.config import SEED
from src.evaluate import (
    per_class_table,
    plot_confusion,
    plot_metric_bars,
    save_table,
    summarise,
    timed_fit_predict,
)
from src.io_har import load_all
from src.models import MODEL_NAMES, make_model


def main() -> None:
    data = load_all()
    train, test = data["train"], data["test"]
    X_train, y_train = train.X.to_numpy(), train.y.to_numpy()
    X_test, y_test = test.X.to_numpy(), test.y.to_numpy()

    rows, class_rows = [], []
    for name in MODEL_NAMES:
        pipeline = make_model(name)
        predictions, timings = timed_fit_predict(pipeline, X_train, y_train, X_test)
        rows.append(summarise(y_test, predictions, name, **timings))
        class_rows.append(per_class_table(y_test, predictions, name))

        matrix = confusion_matrix(y_test, predictions, labels=range(1, 7))
        plot_confusion(matrix, f"{name}: official split", f"02_confusion_{name}")
        np.save(f"results/models/predictions_{name}.npy", predictions)

        # Cache the fitted pipeline: the demo must never train on stage.
        joblib.dump(
            {"pipeline": pipeline, "feature_names": list(train.X.columns)},
            f"results/models/baseline_{name}.joblib",
        )
        print(f"{name:14s} accuracy={rows[-1]['accuracy']:.4f} "
              f"macro_f1={rows[-1]['macro_f1']:.4f} fit={timings['fit_seconds']}s",
              flush=True)

    results = pd.DataFrame(rows).sort_values("accuracy", ascending=False)
    results.insert(1, "protocol", "official_split")
    save_table(results, "02_model_comparison")
    save_table(pd.concat(class_rows), "02_per_class")

    plot_metric_bars(results, "accuracy", "02_accuracy_comparison", "Test accuracy")
    plot_metric_bars(results, "macro_f1", "02_macro_f1_comparison", "Test macro-F1")
    save_table(
        results[["model_label", "accuracy", "macro_f1", "fit_seconds"]],
        "02_table_for_report",
    )


if __name__ == "__main__":
    np.random.seed(SEED)
    main()
