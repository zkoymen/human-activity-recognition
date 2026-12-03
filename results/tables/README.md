# Feature selection: one row per sub-experiment, ready for the report

`python run.py selection` writes the tables below. Numbers come from a single
run with `SEED = 42` on the official 7,352 / 2,947 split.

| Table | Content |
|---|---|
| `04_family_ablation.csv` | accuracy after removing one feature family, or keeping only one domain |
| `04_k_curve.csv` | accuracy against k for ANOVA-selected features, next to a random subset of the same size |
| `04_feature_importance.csv` | random-forest, L1-logistic and ANOVA rankings over all 561 columns |
| `04_redundancy.csv` | exact duplicates removed, then greedy pruning at three correlation thresholds |
| `04_selection_summary.csv` | the three headline configurations side by side |

Reading order for the report: family ablation first (what the features encode),
then the k-curve (how many are needed), then the random control (whether the
selection is doing anything), then redundancy (why the curve flattens).
