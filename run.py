"""Single entry point for every experiment and artefact.

Usage
-----
    python run.py audit        # dataset audit tables and figures
    python run.py baselines    # model comparison on the official split
    python run.py protocol     # random CV vs grouped CV
    python run.py selection    # feature-selection study
    python run.py tune         # light hyper-parameter search
    python run.py final        # tuned models, all versus selected features
    python run.py demo-model   # train and cache the model used in the demo
    python run.py weka         # WEKA cross-check (needs a local WEKA 3.8 install)
    python run.py all          # every Python stage above, in order
"""

from __future__ import annotations

import argparse
import sys

STAGES = ["audit", "baselines", "protocol", "selection", "tune", "final", "demo-model"]
# Needs an external WEKA installation, so it is never part of "all".
EXTERNAL_STAGES = ["weka"]

DESCRIPTIONS = {
    "audit": "dataset audit (shapes, balance, redundancy)",
    "baselines": "model comparison on the official split",
    "protocol": "random CV versus volunteer-disjoint CV",
    "selection": "feature-selection study",
    "tune": "grouped grid search",
    "final": "tuned models with all and with selected features",
    "demo-model": "cache the inference pipeline",
    "weka": "WEKA cross-check of the classifiers and of feature selection",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=STAGES + EXTERNAL_STAGES + ["all"], help="which stage to run")
    args = parser.parse_args(argv)

    stages = STAGES if args.stage == "all" else [args.stage]

    if "audit" in stages:
        from experiments import data_audit

        data_audit.main()
    if "baselines" in stages:
        from experiments import baselines

        baselines.main()
    if "protocol" in stages:
        from experiments import protocol

        protocol.main()
    if "selection" in stages:
        from experiments import feature_selection

        feature_selection.main()
    if "tune" in stages:
        from experiments import tuning

        tuning.main()
    if "final" in stages:
        from experiments import final_models

        final_models.main()
    if "demo-model" in stages:
        from experiments import demo_model

        demo_model.main()
    if "weka" in stages:
        from experiments import weka_crosscheck

        weka_crosscheck.main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
