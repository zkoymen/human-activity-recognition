# Human Activity Recognition from Smartphone Sensor Data

Multi-class classification of six daily activities from the motion signals of a
waist-mounted smartphone, with a controlled study of feature selection and of the
evaluation protocol.

The dataset is the public [UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
collection (DOI `10.24432/C54S4K`, CC BY 4.0): 10,299 sliding windows of 2.56 s,
30 volunteers, 561 pre-computed time- and frequency-domain descriptors.

## What the study shows

1. **The evaluation protocol moves the score more than the choice between the
   strongest classifiers.** Drawing cross-validation folds at random puts windows
   of the same volunteer in both training and test, and the score rises by 6.3
   accuracy points on average. Folding by volunteer id removes that near-duplicate
   leak and gives the honest number.
2. **Most of the 561 descriptors are redundant.** Correlation pruning keeps about
   half of them at no measurable cost. A ranked selection beats a random subset of
   the same size only when very few features are kept; above roughly 100 features
   almost any subset works equally well.
3. **Static postures are the hard part.** Sitting versus standing and walking
   upstairs versus downstairs dominate the error matrix, and both are explained by
   the physics of the signal rather than by the algorithm.

## Repository layout

```
src/                  importable pipeline code
  config.py           paths, constants, seeds
  io_har.py           readers plus the integrity guards
  features.py         feature families, correlation pruning, deduplication
  models.py           model zoo and the shared pipeline
  evaluate.py         metrics, result tables, figures
experiments/          one script per experiment, all driven by run.py
run.py                single entry point (audit, baselines, protocol, ...)
predict.py            classify one window with the cached model
tests/                pytest suite for the loader and the feature utilities
results/tables/       CSV outputs (small, committed)
results/figures/      PNG figures (small, committed)
results/weka/reports/ WEKA text output of every cross-check run
report/               builds the term report from the result tables
```

## Getting the data

Download the archive from the UCI page and extract it so that the folder is

```
data/raw/UCI HAR Dataset/
```

containing `train/`, `test/`, `features.txt` and `activity_labels.txt`. The archive
is distributed as a zip inside a zip; extract the inner one.

`src/io_har.py` verifies the layout on load. Two members of this dataset are easy
to get wrong and both are asserted: some mirrors ship the feature matrices with
563 columns (561 descriptors plus the subject id and the label), and
`features.txt` lists 561 names of which only 477 are distinct. Columns are
therefore addressed positionally (`f0001` .. `f0561`) and the descriptive names
stay in a lookup table.

## Installing and running

```
pip install -r requirements.txt

python run.py audit          # dataset audit: shapes, balance, redundancy
python run.py baselines      # five classifiers on the official split
python run.py protocol       # random CV versus volunteer-disjoint CV
python run.py selection      # ablation, k-curve, random control, importance
python run.py tune           # small grouped grid search
python run.py final          # tuned models, all versus selected features
python run.py weka           # the same comparison in WEKA 3.8 (local install needed)
python run.py demo-model     # cache the pipeline used by predict.py
python run.py all            # every Python stage, in order
```

Every stage writes its tables to `results/tables` and its figures to
`results/figures`; nothing depends on console output.

`run.py all` runs every Python stage. The WEKA stage is separate because it needs
a local WEKA 3.8 installation; it finds `weka.jar` through the `WEKA_HOME`
environment variable or the default install folder, exports the official split
as ARFF, runs WEKA's SMO, Logistic, RandomForest, IBk, NaiveBayes and J48 (with
all features and with the subset chosen by `CfsSubsetEval`), saves the models
for the demonstration, and writes `results/tables/07_weka_crosscheck.csv`.

Classify a single test window:

```
python predict.py --row 120 --top
```

## Protocol and reproducibility

* The official 7,352 / 2,947 split is used for headline numbers, so volunteers in
  the test set are never seen during training.
* Cross-validation uses `GroupKFold` on the volunteer id; scaling and feature
  selection sit inside the pipeline and are fitted on the training fold only.
* Every random operation is seeded (`SEED` in `src/config.py`).
* `tests/` guards the two known traps: a label or subject column reaching the
  feature matrix, and duplicated feature names breaking positional lookups.

## Results

All numbers below come from `results/tables` and were produced by the commands
above on the official split. Five classifiers in their fixed configuration,
561 features, standardisation fitted on the training rows only:

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Logistic regression | 0.9549 | 0.9546 |
| SVM (RBF, C = 10) | 0.9549 | 0.9540 |
| Random forest (300 trees) | 0.9267 | 0.9249 |
| k-NN (k = 7) | 0.8863 | 0.8830 |
| Gaussian naive Bayes | 0.7703 | 0.7672 |

Fit and prediction times are in `results/tables/02_model_comparison.csv`; they
are wall-clock seconds on one machine. Refitting with the parameters of the
grouped search (`05_tuned_official.csv`) moves no model by more than 0.51 points
and leaves the SVM unchanged.

Majority-class baseline: 0.191. Errors concentrate between sitting and standing
and between the two walking directions, which are the physically ambiguous pairs
for a waist-mounted sensor.

### The evaluation protocol changes the answer

The same models, cross-validated on the training split under two protocols
(`results/tables/03_protocol_gap.csv`):

| Model | Random 5-fold | Grouped 5-fold (unseen volunteers) | Gap |
|---|---|---|---|
| k-NN | 0.9582 | 0.8699 | 8.84 |
| SVM (RBF) | 0.9871 | 0.9241 | 6.30 |
| Random forest | 0.9814 | 0.9188 | 6.26 |
| Gaussian naive Bayes | 0.7289 | 0.6777 | 5.12 |
| Logistic regression | 0.9844 | 0.9345 | 4.99 |

Windows overlap by 50%, so shuffled folds place near-duplicates of the same
volunteer on both sides. The mean difference is **6.3 accuracy points**, which
explains part of the 94% to 98% range of published scores on this dataset.

### Feature selection: where the ranking matters and where it does not

| k | 20 | 50 | 100 | 200 | 400 | 561 |
|---|---|---|---|---|---|---|
| selected (ANOVA F) | 0.885 | 0.901 | 0.912 | 0.932 | 0.940 | 0.955 |
| random subset | 0.761 | 0.874 | 0.910 | 0.937 | 0.950 | 0.955 |
| gain over random | +12.4 | +2.6 | +0.2 | −0.5 | −1.0 | 0.0 |

The ANOVA ranking carries real information when you are forced down to a few
dozen features, and stops mattering above roughly 100: at that point almost any
subset of that size performs the same, because the descriptors are heavily
redundant. Pruning one of every pair correlated above 0.95 keeps 276 of 561
columns; with that input the SVM scores 0.9532 against 0.9549 with all features
(`05_feature_sets.csv`).

Family ablation says the same thing from the other side: the time-domain block
alone reaches 0.9566, removing the seven `angle(...)` features costs nothing, and
keeping only the frequency domain drops to 0.8707.

### The same comparison in WEKA

The official split exported to ARFF and run in WEKA 3.8.7
(`results/tables/07_weka_crosscheck.csv`, full output in `results/weka/reports`):

| Model | WEKA, 561 features | WEKA, 49 CFS features |
|---|---|---|
| SVM (SMO, RBF kernel) | 0.9549 | 0.9145 |
| Logistic regression | 0.9488 | 0.9033 |
| Random forest | 0.9399 | 0.8901 |
| k-NN (IBk) | 0.9053 | 0.8843 |
| Naive Bayes (discretised) | 0.8263 | 0.8843 |
| Decision tree (J48) | 0.8297 | 0.8402 |

The ranking is the same as in scikit-learn and the SVM score is identical. WEKA's
Gaussian naive Bayes leaves about half of the test windows unclassified on all
561 features, because several features are almost constant within the static
postures; supervised discretisation avoids it.

## Report

`python report/build_report.py` writes the term report as a Word document. Every
number, table and figure in it is read from `results/`, and table, figure and
citation numbers are assigned automatically. The cover details are read from
`report/meta.json`, which is not part of the repository; without it the script
uses the placeholders in `report/meta.example.json`.

## Tests

`python -m pytest -q` runs 25 tests: loading and layout guards, the label and
subject leakage checks, feature-family tagging, correlation pruning and its
pipeline step, the pipeline contract (scaler and selector always inside), and the
metric helper. The tests read the dataset, so download it first.

## References

- D. Anguita, A. Ghio, L. Oneto, X. Parra, J. L. Reyes-Ortiz, "A public domain
  dataset for human activity recognition using smartphones," *ESANN*, 2013.
- F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *JMLR*, 12,
  2011.
- M. Hall et al., "The WEKA data mining software: An update," *SIGKDD
  Explorations*, 11(1), 2009.
