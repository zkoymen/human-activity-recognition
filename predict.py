"""Classify a single sensor window and print the probability of each activity.

This is the script behind the live demonstration. It loads the cached pipeline
and never touches the training data; the prediction itself takes a few
milliseconds, and loading the model and the test split takes a few seconds.

Usage
-----
    python predict.py --row 42          # a window from the official test split
    python predict.py --row 42 --top    # show all six probabilities
"""

from __future__ import annotations

import argparse
import sys

import joblib
import numpy as np

from src.config import ACTIVITIES, MODEL_DIR
from src.io_har import load_test

MODEL_PATH = MODEL_DIR / "har_model.joblib"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--row", type=int, required=True, help="row index in the test split")
    parser.add_argument("--top", action="store_true", help="print all activities")
    args = parser.parse_args(argv)

    if not MODEL_PATH.exists():
        print("model not found: run 'python run.py demo-model' first", file=sys.stderr)
        return 1

    bundle = joblib.load(MODEL_PATH)
    test = load_test()
    if not 0 <= args.row < len(test):
        print(f"row must be between 0 and {len(test) - 1}", file=sys.stderr)
        return 1

    window = test.X.iloc[[args.row]].to_numpy()
    probabilities = bundle["pipeline"].predict_proba(window)[0]
    order = np.argsort(probabilities)[::-1]

    truth = ACTIVITIES[int(test.y.iloc[args.row]) - 1]
    print(f"window {args.row} (true activity: {truth})")
    for position in order[: 6 if args.top else 3]:
        bar = "#" * int(round(probabilities[position] * 40))
        print(f"  {ACTIVITIES[position]:<20} {probabilities[position]:6.1%} {bar}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
