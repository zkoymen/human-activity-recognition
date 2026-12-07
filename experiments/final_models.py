"""Tuned models on the official split, with all features and with selected ones.

Two questions are answered on the held-out volunteers:

* Does the grouped grid search (``run.py tune``) change the official-split result?
  Each model is refitted on all 7,352 training windows with the parameters the
  search selected and compared with its default configuration.
* What does feature selection cost or save? Each tuned model is fitted on three
  inputs: all 561 features, the columns that survive correlation pruning at 0.95,
  and the same number of columns ranked by the ANOVA F-score. Both selectors are
  pipeline steps, so they are fitted on the training rows only. Holding the size
  fixed separates the effect of removing redundancy from the effect of keeping
  the most class-relevant columns. The 0.95 threshold is fixed in advance rather
  than picked from the test scores.

Fit and prediction times are wall-clock seconds on a single machine; they are
comparable within this table, not across hardware.

Run:  python run.py final
"""

from __future__ import annotations

import ast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif

from src.config import SEED
from src.evaluate import load_table, save_figure, save_table, summarise, timed_fit_predict
from src.features import CorrelationPruner, correlation_prune
from src.io_har import load_all
from src.models import DISPLAY_NAMES, MODEL_NAMES, make_model

PRUNE_THRESHOLD = 0.95

FEATURE_SETS = {
    "all": "All features",
    "pruned": "Correlation-pruned (0.95)",
    "anova": "ANOVA top-k (same size)",
}


def tuned_parameters() -> dict[str, dict]:
    """Best parameters of the grouped search, read from its committed table."""
    tuning = load_table("05_tuning")
    return {
        row.model: ast.literal_eval(row.best_params) for row in tuning.itertuples()
    }


def make_selector(feature_set: str, size: int):
    if feature_set == "all":
        return None
    if feature_set == "pruned":
        return CorrelationPruner(PRUNE_THRESHOLD)
    if feature_set == "anova":
        return SelectKBest(f_classif, k=size)
    raise KeyError(feature_set)


def main() -> None:
    np.random.seed(SEED)
    data = load_all()
    train, test = data["train"], data["test"]
    X_train, y_train = train.X.to_numpy(), train.y.to_numpy()
    X_test, y_test = test.X.to_numpy(), test.y.to_numpy()

    parameters = tuned_parameters()
    # The ANOVA arm gets exactly as many columns as pruning keeps on these rows.
    size = int(len(correlation_prune(X_train, PRUNE_THRESHOLD)))
    print(f"correlation pruning at {PRUNE_THRESHOLD} keeps {size} columns", flush=True)

    rows = []
    for name in MODEL_NAMES:
        for feature_set in FEATURE_SETS:
            pipeline = make_model(name, selector=make_selector(feature_set, size))
            pipeline.set_params(**parameters[name])
            predictions, timings = timed_fit_predict(pipeline, X_train, y_train, X_test)
            n_features = 561 if feature_set == "all" else size
            rows.append(
                summarise(
                    y_test,
                    predictions,
                    name,
                    feature_set=feature_set,
                    feature_set_label=FEATURE_SETS[feature_set],
                    n_features=n_features,
                    **timings,
                )
            )
            print(
                f"{name:14s} {feature_set:7s} n={n_features:3d} "
                f"accuracy={rows[-1]['accuracy']:.4f} fit={timings['fit_seconds']}s",
                flush=True,
            )

    results = pd.DataFrame(rows)
    save_table(results, "05_feature_sets")

    # Default versus tuned, both with all features on the official split.
    defaults = load_table("02_model_comparison").set_index("model")
    tuned = results[results["feature_set"] == "all"].set_index("model")
    comparison = pd.DataFrame(
        {
            "model": MODEL_NAMES,
            "model_label": [DISPLAY_NAMES[name] for name in MODEL_NAMES],
            "default_accuracy": [defaults.loc[name, "accuracy"] for name in MODEL_NAMES],
            "tuned_accuracy": [tuned.loc[name, "accuracy"] for name in MODEL_NAMES],
            "default_macro_f1": [defaults.loc[name, "macro_f1"] for name in MODEL_NAMES],
            "tuned_macro_f1": [tuned.loc[name, "macro_f1"] for name in MODEL_NAMES],
            "tuned_fit_seconds": [tuned.loc[name, "fit_seconds"] for name in MODEL_NAMES],
            "tuned_params": [
                str({k.replace("model__", ""): v for k, v in parameters[name].items()})
                for name in MODEL_NAMES
            ],
        }
    )
    comparison["change_points"] = (
        comparison["tuned_accuracy"] - comparison["default_accuracy"]
    ) * 100
    comparison = comparison.sort_values("tuned_accuracy", ascending=False)
    save_table(comparison, "05_tuned_official")

    plot_feature_sets(results, "05_feature_sets")


def plot_feature_sets(results: pd.DataFrame, name: str) -> None:
    """Accuracy and training time of every model on the three inputs."""
    order = (
        results[results["feature_set"] == "all"]
        .sort_values("accuracy", ascending=False)["model"]
        .tolist()
    )
    labels = [DISPLAY_NAMES[m].replace("Gaussian naive Bayes", "Naive Bayes") for m in order]
    positions = np.arange(len(order))
    width = 0.27

    fig, (left, right) = plt.subplots(1, 2, figsize=(7.4, 3.2))
    for offset, (feature_set, label) in enumerate(FEATURE_SETS.items()):
        subset = results[results["feature_set"] == feature_set].set_index("model").loc[order]
        shift = (offset - 1) * width
        left.bar(positions + shift, subset["accuracy"], width, label=label)
        right.bar(positions + shift, subset["fit_seconds"], width, label=label)

    for axis in (left, right):
        axis.set_xticks(positions)
        axis.set_xticklabels(labels, rotation=25, ha="right", fontsize=7)
    left.set_ylim(0.7, 1.0)
    left.set_ylabel("Test accuracy")
    left.set_title("Accuracy")
    right.set_ylabel("Fit time (s)")
    right.set_title("Training cost")
    handles, legend_labels = left.get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="lower center", ncol=3, fontsize=7,
               frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    save_figure(fig, name)


if __name__ == "__main__":
    main()
