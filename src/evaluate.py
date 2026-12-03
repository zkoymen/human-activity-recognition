"""Metrics, tables and figures shared by every experiment script.

Each experiment writes one tidy CSV into ``results/tables`` and, where useful, a
PNG into ``results/figures``. Nothing is printed only to the console, so the
report can always be rebuilt from the saved artefacts.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # figures are written to disk, never shown

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from src.config import ACTIVITIES, FIGURE_DIR, MODEL_DIR, SEED, TABLE_DIR
from src.models import DISPLAY_NAMES

# scikit-learn 1.8 emits a deprecation notice when a parallel estimator runs
# inside a single-process search; it is noise for this project.
warnings.filterwarnings("ignore", message=".*parallel.delayed.*")
warnings.filterwarnings("ignore", category=FutureWarning)

plt.rcParams.update(
    {
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
        "figure.autolayout": False,
        "savefig.bbox": "tight",
    }
)

PROTOCOLS = {
    "official_split": "Official subject-disjoint split",
    "grouped_cv": "Grouped 5-fold CV (unseen subjects)",
    "random_cv": "Random 5-fold CV (subjects mixed)",
}


def ensure_dirs() -> None:
    for directory in (TABLE_DIR, FIGURE_DIR, MODEL_DIR):
        Path(directory).mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #


def summarise(y_true, y_pred, model: str, **extra) -> dict:
    """One row of results: headline metrics plus per-class recall."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=range(1, 7), zero_division=0
    )
    row = {
        "model": model,
        "model_label": DISPLAY_NAMES.get(model, model),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
    }
    for index, activity in enumerate(ACTIVITIES, start=1):
        row[f"recall_{activity.lower()}"] = recall[index - 1]
    row.update(extra)
    return row


def timed_fit_predict(pipeline, X_train, y_train, X_eval) -> tuple[np.ndarray, dict]:
    """Fit a pipeline and predict, reporting wall-clock cost in seconds."""
    start = time.perf_counter()
    pipeline.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    predictions = pipeline.predict(X_eval)
    predict_seconds = time.perf_counter() - start
    return predictions, {
        "fit_seconds": round(fit_seconds, 2),
        "predict_seconds": round(predict_seconds, 3),
    }


def per_class_table(y_true, y_pred, model: str) -> pd.DataFrame:
    report = classification_report(
        y_true,
        y_pred,
        labels=range(1, 7),
        target_names=ACTIVITIES,
        output_dict=True,
        zero_division=0,
    )
    rows = [
        {
            "model": model,
            "activity": activity,
            "precision": report[activity]["precision"],
            "recall": report[activity]["recall"],
            "f1": report[activity]["f1-score"],
            "support": report[activity]["support"],
        }
        for activity in ACTIVITIES
    ]
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #


def save_table(frame: pd.DataFrame, name: str, decimals: int = 4) -> Path:
    """Write a results table as CSV with fixed precision for readable diffs."""
    ensure_dirs()
    path = TABLE_DIR / f"{name}.csv"
    output = frame.copy()
    for column in output.columns:
        if pd.api.types.is_float_dtype(output[column]):
            output[column] = output[column].round(decimals)
    output.to_csv(path, index=False)
    return path


def save_figure(fig, name: str) -> Path:
    ensure_dirs()
    path = FIGURE_DIR / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def save_json(payload: dict, name: str) -> Path:
    ensure_dirs()
    path = MODEL_DIR / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_table(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLE_DIR / f"{name}.csv")


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #


def plot_confusion(matrix: np.ndarray, title: str, name: str) -> Path:
    fig, ax = plt.subplots(figsize=(4.8, 4.0))
    normalised = matrix / matrix.sum(axis=1, keepdims=True)
    image = ax.imshow(normalised, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(ACTIVITIES)))
    ax.set_yticks(range(len(ACTIVITIES)))
    labels = [a.replace("WALKING_", "WALK ").replace("_", " ").title() for a in ACTIVITIES]
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    ax.grid(False)
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = normalised[row, column]
            ax.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if value > 0.55 else "black",
            )
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Row-normalised share")
    fig.tight_layout()
    return save_figure(fig, name)


def plot_metric_bars(frame: pd.DataFrame, metric: str, name: str, ylabel: str) -> Path:
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    order = frame.sort_values(metric)
    positions = np.arange(len(order))
    ax.barh(positions, order[metric], height=0.6, color="#3b6ea5")
    ax.set_yticks(positions)
    ax.set_yticklabels(order["model_label"])
    ax.set_xlabel(ylabel)
    ax.set_xlim(max(0, order[metric].min() - 0.05), 1.0)
    for position, value in zip(positions, order[metric]):
        ax.text(value + 0.002, position, f"{value:.3f}", va="center", fontsize=8)
    fig.tight_layout()
    return save_figure(fig, name)


def plot_k_curve(curve: pd.DataFrame, name: str) -> Path:
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    ax.plot(curve["k"], curve["accuracy"], marker="o", label="Selected features (ANOVA F)")
    if "random_accuracy" in curve:
        ax.plot(
            curve["k"],
            curve["random_accuracy"],
            marker="s",
            linestyle="--",
            label="Random feature subset",
        )
    full = curve["accuracy"].iloc[-1]
    ax.axhline(full, color="grey", linestyle=":", linewidth=1, label="All 561 features")
    ax.set_xlabel("Number of retained features (k)")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Accuracy against the number of features")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    return save_figure(fig, name)


def plot_protocol_gap(frame: pd.DataFrame, name: str) -> Path:
    """Grouped bars: the same model under the honest and the leaky protocol."""
    fig, ax = plt.subplots(figsize=(5.8, 3.3))
    models = list(frame["model_label"].unique())
    # Shortened for the axis only; the tables keep the full names.
    short = [name.replace("Gaussian naive Bayes", "Naive Bayes") for name in models]
    width = 0.35
    positions = np.arange(len(models))
    for offset, protocol in enumerate(["grouped_cv", "random_cv"]):
        means = [
            frame[(frame["model_label"] == model) & (frame["protocol"] == protocol)][
                "accuracy_mean"
            ].mean()
            for model in models
        ]
        ax.bar(
            positions + (offset - 0.5) * width,
            means,
            width=width,
            label=PROTOCOLS[protocol],
        )
    ax.set_xticks(positions)
    ax.set_xticklabels(short, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Cross-validated accuracy")
    ax.set_ylim(0.6, 1.0)
    ax.set_title("Effect of the evaluation protocol", pad=26)
    # Above the axes: the bars reach the top of the range, so an inside legend
    # would cover the tallest one.
    ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2,
              frameon=False)
    fig.tight_layout()
    return save_figure(fig, name)


def plot_family_ablation(frame: pd.DataFrame, full_accuracy: float, name: str) -> Path:
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    order = frame.sort_values("accuracy")
    positions = np.arange(len(order))
    colours = ["#b5482f" if value < full_accuracy else "#3b6ea5" for value in order["accuracy"]]
    ax.barh(positions, order["accuracy"], height=0.62, color=colours)
    ax.axvline(full_accuracy, color="black", linestyle="--", linewidth=1)
    ax.set_yticks(positions)
    ax.set_yticklabels(order["setting"], fontsize=8)
    ax.set_xlabel("Test accuracy")
    ax.set_xlim(0.6, 1.0)
    ax.set_title("Feature-family ablation (dashed line: all features)")
    for position, value in zip(positions, order["accuracy"]):
        ax.text(value + 0.004, position, f"{value:.3f}", va="center", fontsize=7)
    fig.tight_layout()
    return save_figure(fig, name)


def plot_top_features(
    frame: pd.DataFrame, name: str, top: int = 15, column: str = "rf_importance"
) -> Path:
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    subset = frame.head(top).iloc[::-1]
    ax.barh(np.arange(len(subset)), subset[column], height=0.65, color="#3b6ea5")
    ax.set_yticks(np.arange(len(subset)))
    ax.set_yticklabels(subset["name"], fontsize=7)
    ax.set_xlabel("Importance (random forest, impurity based)")
    ax.set_title(f"Top {top} features by model-based importance")
    fig.tight_layout()
    return save_figure(fig, name)


def seed_everything() -> None:
    np.random.seed(SEED)
