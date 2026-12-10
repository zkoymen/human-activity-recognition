"""Cross-check the classifier comparison in WEKA 3.8.

The official split is exported as two ARFF files and the same kinds of models are
trained in WEKA from the command line: an RBF SVM (SMO), logistic regression,
random forest, k-NN (IBk) and naive Bayes, plus a C4.5 decision tree (J48), which
the Python study does not include. WEKA's own feature selection, correlation-based
subset evaluation (CfsSubsetEval with best-first search), is fitted on the
training file only and applied to both files, and every classifier is run again
on the selected attributes.

The fitted models are saved, so the demonstration can load them in the WEKA
Explorer and re-evaluate them on the test file without training on stage.

WEKA is located through the ``WEKA_HOME`` environment variable, or in the
default install folders. The ARFF files and models are large and stay out of
version control; the WEKA text reports and the summary table are kept.

Run:  python run.py weka
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ACTIVITIES, RESULTS_DIR, SEED
from src.evaluate import save_table
from src.io_har import feature_lookup, load_all

WEKA_DIR = RESULTS_DIR / "weka"
ARFF_DIR = WEKA_DIR / "arff"
MODEL_DIR = WEKA_DIR / "models"
REPORT_DIR = WEKA_DIR / "reports"

# sklearn's gamma="scale" equals 1 / (n_features * variance); after
# standardisation the variance is 1, so the matching WEKA kernel width is 1/561.
RBF_GAMMA = 1.0 / 561

CLASSIFIERS = {
    "svc": ("SVM (SMO, RBF kernel)", "weka.classifiers.functions.SMO",
            ["-C", "10.0", "-N", "1", "-K",
             f"weka.classifiers.functions.supportVector.RBFKernel -G {RBF_GAMMA:.7f}"]),
    "logreg": ("Logistic regression", "weka.classifiers.functions.Logistic",
               ["-R", "1.0", "-M", "-1"]),
    "random_forest": ("Random forest", "weka.classifiers.trees.RandomForest",
                      ["-I", "300", "-S", str(SEED), "-num-slots", "0"]),
    "knn": ("k-NN (IBk, k = 7)", "weka.classifiers.lazy.IBk", ["-K", "7"]),
    # The Gaussian version is kept to document a numerical failure: several
    # features are almost constant within the static postures, the fitted
    # variances collapse, and WEKA leaves those windows unclassified. Supervised
    # discretisation (-D) is WEKA's standard remedy.
    "naive_bayes": ("Naive Bayes (Gaussian)", "weka.classifiers.bayes.NaiveBayes", []),
    "naive_bayes_disc": ("Naive Bayes (discretised)", "weka.classifiers.bayes.NaiveBayes",
                         ["-D"]),
    "j48": ("Decision tree (J48)", "weka.classifiers.trees.J48", []),
}

CFS_EVALUATOR = "weka.attributeSelection.CfsSubsetEval"
CFS_SEARCH = "weka.attributeSelection.BestFirst -D 1 -N 5"


def find_weka() -> tuple[Path, str]:
    """weka.jar and the Java executable to run it with."""
    candidates = []
    if os.environ.get("WEKA_HOME"):
        candidates.append(Path(os.environ["WEKA_HOME"]))
    candidates += [
        Path.home() / "Weka-3-8-7",
        Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Weka-3-8-7",
    ]
    for folder in candidates:
        jar = folder / "weka.jar"
        if jar.exists():
            # Prefer the Java runtime bundled with the installer.
            executable = "java.exe" if os.name == "nt" else "java"
            bundled = sorted((folder / "jre").glob(f"*/bin/{executable}"))
            java = str(bundled[0]) if bundled else "java"
            return jar, java
    raise FileNotFoundError("weka.jar not found: set WEKA_HOME to the WEKA folder")


def attribute_names() -> list[str]:
    """Unique, readable ARFF names: position plus the published feature name."""
    names = []
    for position, name in enumerate(feature_lookup()["name"], start=1):
        clean = name.replace("()", "").replace(",", "_").replace("'", "")
        names.append(f"f{position:03d}_{clean}")
    return names


def write_arff(path: Path, X: np.ndarray, y: np.ndarray, relation: str) -> None:
    names = attribute_names()
    labels = np.array(ACTIVITIES)[y - 1]
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(f"@relation {relation}\n\n")
        for name in names:
            handle.write(f"@attribute '{name}' numeric\n")
        handle.write(f"@attribute activity {{{','.join(ACTIVITIES)}}}\n\n@data\n")
        for row, label in zip(X, labels):
            handle.write(",".join(f"{value:.7g}" for value in row) + f",{label}\n")


def run_weka(jar: Path, java: str, arguments: list[str]) -> str:
    # Java 17 and later refuse WEKA's reflective class loading without this flag.
    command = [java, "-Xmx6g", "--add-opens", "java.base/java.lang=ALL-UNNAMED",
               "-cp", str(jar), *arguments]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(f"WEKA failed: {' '.join(arguments[:2])}\n{completed.stderr}")
    return completed.stdout


def test_section_metrics(report: str) -> dict:
    """Accuracy, F-measures and unclassified share from the test-set report."""
    if "=== Error on test data ===" not in report:
        raise ValueError("no test-set section in the WEKA report")
    section = report.split("=== Error on test data ===")[-1]
    unclassified = re.search(r"UnClassified Instances\s+\d+\s+([\d.]+)\s*%", section)
    accuracy = float(
        re.search(r"Correctly Classified Instances\s+\d+\s+([\d.]+)\s*%", section).group(1)
    ) / 100
    weighted = re.search(r"Weighted Avg\.\s+([\d.\s?]+)", section).group(1).split()
    # Columns: TP rate, FP rate, precision, recall, F-measure, ...
    per_class = re.findall(
        r"^\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+[\d.]+\s+([\d.]+)\s+.*?\s(\w+)\s*$",
        section.split("=== Detailed Accuracy By Class ===")[-1].split("Weighted Avg.")[0],
        flags=re.MULTILINE,
    )
    macro_f1 = float(np.mean([float(f1) for f1, label in per_class if label in ACTIVITIES]))
    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": float(weighted[4]),
        "unclassified": float(unclassified.group(1)) / 100 if unclassified else 0.0,
    }


def selected_attributes(arff: Path) -> list[str]:
    names = []
    with arff.open(encoding="utf-8") as handle:
        for line in handle:
            if line.lower().startswith("@attribute"):
                # WEKA rewrites names without quotes when they need none.
                name = line.split(None, 1)[1].rsplit(None, 1)[0].strip().strip("'")
                if name != "activity":
                    names.append(name)
            if line.lower().startswith("@data"):
                break
    return names


def main() -> None:
    jar, java = find_weka()
    for folder in (ARFF_DIR, MODEL_DIR, REPORT_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    data = load_all()
    train, test = data["train"], data["test"]
    files = {"all": (ARFF_DIR / "har_train.arff", ARFF_DIR / "har_test.arff")}
    write_arff(files["all"][0], train.X.to_numpy(), train.y.to_numpy(), "har_train")
    write_arff(files["all"][1], test.X.to_numpy(), test.y.to_numpy(), "har_test")
    print("wrote ARFF files", flush=True)

    # Supervised attribute selection in batch mode: fitted on the training file,
    # the same attributes are then kept in the test file.
    files["cfs"] = (ARFF_DIR / "har_train_cfs.arff", ARFF_DIR / "har_test_cfs.arff")
    run_weka(jar, java, [
        "weka.filters.supervised.attribute.AttributeSelection",
        "-E", CFS_EVALUATOR, "-S", CFS_SEARCH, "-b",
        "-i", str(files["all"][0]), "-o", str(files["cfs"][0]),
        "-r", str(files["all"][1]), "-s", str(files["cfs"][1]), "-c", "last",
    ])
    chosen = selected_attributes(files["cfs"][0])
    pd.DataFrame({"attribute": chosen}).to_csv(
        REPORT_DIR / "cfs_selected_attributes.csv", index=False
    )
    print(f"CfsSubsetEval kept {len(chosen)} attributes", flush=True)

    rows = []
    for feature_set, (train_file, test_file) in files.items():
        for key, (label, classname, options) in CLASSIFIERS.items():
            model_path = MODEL_DIR / f"{key}_{feature_set}.model"
            start = time.perf_counter()
            report = run_weka(jar, java, [
                classname, *options,
                "-t", str(train_file), "-T", str(test_file),
                # -o: no model text; -v: no statistics on the training file.
                "-d", str(model_path), "-o", "-v", "-c", "last",
            ])
            seconds = time.perf_counter() - start
            (REPORT_DIR / f"{key}_{feature_set}.txt").write_text(report, encoding="utf-8")
            metrics = test_section_metrics(report)
            rows.append(
                {
                    "model": key,
                    "model_label": label,
                    "feature_set": feature_set,
                    "n_features": 561 if feature_set == "all" else len(chosen),
                    **metrics,
                    "wall_seconds": seconds,
                    "weka_options": " ".join(options),
                }
            )
            print(f"{key:14s} {feature_set:4s} accuracy={metrics['accuracy']:.4f} "
                  f"({seconds:.0f}s)", flush=True)

    save_table(pd.DataFrame(rows), "07_weka_crosscheck")
    followup_tables()


def followup_tables() -> None:
    """Two checks on the WEKA results, computed with scikit-learn.

    * The CFS columns against the ANOVA top-k of the same size, both with the
      same scikit-learn SVM, so that the selectors are compared in one library.
    * Features that are almost constant inside one activity (standard deviation
      below 0.001 on the training rows): the variance estimates of a Gaussian
      naive Bayes break down on them.
    """
    from sklearn.feature_selection import SelectKBest, f_classif
    from sklearn.metrics import accuracy_score

    from src.models import make_model

    data = load_all()
    train, test = data["train"], data["test"]
    X, y = train.X.to_numpy(), train.y.to_numpy()
    X_test, y_test = test.X.to_numpy(), test.y.to_numpy()

    chosen = pd.read_csv(REPORT_DIR / "cfs_selected_attributes.csv")["attribute"]
    cfs = np.array([int(name.split("_")[0][1:]) - 1 for name in chosen])
    anova = np.where(SelectKBest(f_classif, k=len(cfs)).fit(X, y).get_support())[0]

    def svm_accuracy(columns: np.ndarray) -> float:
        model = make_model("svc").fit(X[:, columns], y)
        return float(accuracy_score(y_test, model.predict(X_test[:, columns])))

    save_table(
        pd.DataFrame(
            [
                {"selector": "cfs", "n_features": len(cfs), "svm_accuracy": svm_accuracy(cfs)},
                {"selector": "anova", "n_features": len(anova), "svm_accuracy": svm_accuracy(anova)},
            ]
        ),
        "07_cfs_vs_anova",
    )

    near_constant = np.zeros(X.shape[1], dtype=bool)
    rows = []
    for code, activity in enumerate(ACTIVITIES, start=1):
        flat = X[y == code].std(axis=0) < 1e-3
        near_constant |= flat
        rows.append({"activity": activity, "near_constant_features": int(flat.sum())})
    rows.append({"activity": "any", "near_constant_features": int(near_constant.sum())})
    rows.append({"activity": "kept_by_cfs", "near_constant_features": int(near_constant[cfs].sum())})
    save_table(pd.DataFrame(rows), "07_near_constant_features")


if __name__ == "__main__":
    main()
