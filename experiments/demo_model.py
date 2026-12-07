"""Train and cache the model that the live demonstration uses.

The demonstration must never train in front of an audience, so this script fits
the final pipeline once, stores it with joblib, and exports three ready-made
examples. A single prediction from the cached pipeline takes milliseconds.

Run:  python run.py demo-model
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from src.config import ACTIVITIES, MODEL_DIR, SEED
from src.evaluate import save_table
from src.io_har import load_all
from src.models import make_model


def main() -> None:
    np.random.seed(SEED)
    data = load_all()
    train, test = data["train"], data["test"]

    pipeline = make_model("svc", probability=True)
    pipeline.fit(train.X.to_numpy(), train.y.to_numpy())

    probabilities = pipeline.predict_proba(test.X.to_numpy())
    accuracy = accuracy_score(test.y.to_numpy(), probabilities.argmax(axis=1) + 1)
    print(f"cached model accuracy on the official test split: {accuracy:.4f}", flush=True)

    # One confident example per activity, so the demo can show all six cases.
    examples = []
    for code, name in enumerate(ACTIVITIES, start=1):
        rows = np.flatnonzero(test.y.to_numpy() == code)
        confidence = probabilities[rows, code - 1]
        best = rows[int(np.argmax(confidence))]
        examples.append(
            {
                "activity": name,
                "test_row": int(best),
                "confidence": float(probabilities[best, code - 1]),
            }
        )

    save_table(pd.DataFrame(examples), "06_demo_examples")
    joblib.dump(
        {
            "pipeline": pipeline,
            "feature_names": list(train.X.columns),
            "activities": ACTIVITIES,
            "accuracy": float(accuracy),
        },
        MODEL_DIR / "har_model.joblib",
    )
    np.save(MODEL_DIR / "demo_probabilities.npy", probabilities)
    print("saved results/models/har_model.joblib", flush=True)


if __name__ == "__main__":
    main()
