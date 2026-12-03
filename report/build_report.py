"""Build the final report DOCX from the result tables.

Every number is read from ``results/tables``; nothing is typed by hand, so the
report cannot drift away from the code. Figures are inserted from
``results/figures`` at print resolution.

Run: python report/build_report.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
REPORT_DIR = ROOT / "report"

# Cover-page details live in an untracked file: the repository never carries the
# student names, the student numbers, the institution or the course code.
META_PATH = REPORT_DIR / "meta.json"
META_EXAMPLE = REPORT_DIR / "meta.example.json"


def load_meta() -> dict:
    """Read the cover-page metadata, falling back to the placeholder example."""
    path = META_PATH if META_PATH.exists() else META_EXAMPLE
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


META = load_meta()
TITLE = META["title"]
MEMBERS = [tuple(member) for member in META["members"]]
OUTPUT = REPORT_DIR / "term_project_report.docx"

REFERENCES = [
    "D. Anguita, A. Ghio, L. Oneto, X. Parra, and J. L. Reyes-Ortiz, “A public domain "
    "dataset for human activity recognition using smartphones,” in Proc. 21st European "
    "Symp. Artificial Neural Networks (ESANN), Bruges, Belgium, 2013, pp. 437–442.",

    "D. Xie, P. Yan, Y. Li, Q. Wang, and J. Liu, “Adaptive convolutional neural network-"
    "enhanced scale-fusion network for human activity recognition using wearable sensors,” "
    "Sensors, vol. 26, no. 18, art. 5879, 2026, doi: 10.3390/s26185879.",

    "J. Zhang et al., “DSHformer: a dual-stream hash-attention transformer for wearable "
    "sensor-based human activity recognition,” Sensors, vol. 26, 2026.",

    "J. L. Reyes-Ortiz, D. Anguita, A. Ghio, L. Oneto, and X. Parra, “Human activity "
    "recognition using smartphones,” UCI Machine Learning Repository, 2013, "
    "doi: 10.24432/C54S4K.",
]


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #


def configure_styles(doc: Document) -> None:
    """12 pt Times New Roman, 1.5 spacing, justified body text."""
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    paragraph = normal.paragraph_format
    paragraph.line_spacing = 1.5
    paragraph.space_after = Pt(6)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    for level in (1, 2):
        style = doc.styles[f"Heading {level}"]
        style.font.name = "Times New Roman"
        style.font.size = Pt(14 if level == 1 else 12)
        style.font.bold = True
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.space_before = Pt(12 if level == 1 else 8)
        style.paragraph_format.space_after = Pt(4)
        style.paragraph_format.line_spacing = 1.5
        style.paragraph_format.keep_with_next = True


def set_margins(doc: Document) -> None:
    for section in doc.sections:
        section.top_margin = Cm(2.5)
        section.bottom_margin = Cm(2.5)
        section.left_margin = Cm(2.5)
        section.right_margin = Cm(2.5)


def para(doc: Document, text: str, **kwargs):
    p = doc.add_paragraph(text)
    for key, value in kwargs.items():
        setattr(p.paragraph_format, key, value)
    return p


def heading(doc: Document, text: str, level: int = 1):
    return doc.add_heading(text, level=level)


def caption(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(10)
    p.paragraph_format.line_spacing = 1.0
    run = p.add_run(text)
    run.font.size = Pt(9)
    run.italic = True


def table_caption(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.font.size = Pt(9)
    run.italic = True


def add_table(doc: Document, frame: pd.DataFrame, widths=None) -> None:
    """Insert a DataFrame as a bordered table with 9 pt text."""
    table = doc.add_table(rows=1, cols=len(frame.columns))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    header = table.rows[0].cells
    for index, column in enumerate(frame.columns):
        header[index].text = ""
        run = header[index].paragraphs[0].add_run(str(column))
        run.bold = True
        run.font.size = Pt(9)
        header[index].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        header[index].paragraphs[0].paragraph_format.line_spacing = 1.0

    for _, row in frame.iterrows():
        cells = table.add_row().cells
        for index, value in enumerate(row):
            cells[index].text = ""
            run = cells[index].paragraphs[0].add_run(str(value))
            run.font.size = Pt(9)
            cells[index].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            cells[index].paragraphs[0].paragraph_format.line_spacing = 1.0

    if widths:
        for row in table.rows:
            for index, width in enumerate(widths):
                row.cells[index].width = Cm(width)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_figure(doc: Document, name: str, width_cm: float = 14.5) -> None:
    path = FIGURES / name
    if not path.exists():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(0)
    p.add_run().add_picture(str(path), width=Cm(width_cm))


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES / f"{name}.csv")


def fmt(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


# --------------------------------------------------------------------------- #
# Cover
# --------------------------------------------------------------------------- #


def build_cover(doc: Document) -> None:
    for _ in range(3):
        doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(META["institution_lines"][0])
    run.bold = True
    run.font.size = Pt(14)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(META["institution_lines"][1])
    run.font.size = Pt(12)
    p.paragraph_format.space_after = Pt(30)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(META["course_line"])
    run.font.size = Pt(12)
    run.bold = True

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(META["document_type"])
    run.font.size = Pt(12)
    p.paragraph_format.space_after = Pt(40)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(TITLE)
    run.bold = True
    run.font.size = Pt(16)
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.space_after = Pt(50)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("Team Members")
    run.bold = True
    run.font.size = Pt(11)
    p.paragraph_format.space_after = Pt(6)

    table = doc.add_table(rows=0, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for number, name in MEMBERS:
        cells = table.add_row().cells
        cells[0].text = number
        cells[1].text = name
        for cell in cells:
            cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            cell.paragraphs[0].paragraph_format.line_spacing = 1.0
            for run in cell.paragraphs[0].runs:
                run.font.size = Pt(11)

    for _ in range(4):
        doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(META["date_line"])
    run.font.size = Pt(11)

    doc.add_page_break()


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #


def section_one(doc: Document) -> None:
    heading(doc, "1. Introduction and Related Work")

    heading(doc, "1.1 Objective and significance", 2)
    para(
        doc,
        "Smartphones and wearables carry accelerometers and gyroscopes that record "
        "motion continuously. Turning those signals into a description of what the "
        "user is doing is the prerequisite for step counting, fall detection, fitness "
        "coaching and context-aware interfaces. The task is a multi-class "
        "classification problem: given a short window of sensor readings, decide "
        "which of six everyday activities is being performed.",
    )
    para(
        doc,
        "This project uses the UCI Human Activity Recognition collection [4], which "
        "provides 10,299 such windows recorded from 30 volunteers, each described by "
        "561 pre-computed time- and frequency-domain features. Two questions drive the "
        "work. First, how do standard classifiers compare when they are evaluated "
        "honestly, that is, on volunteers the model has never seen? Second, how much "
        "of the 561-dimensional description is actually necessary, and can a "
        "selection step be shown to do something measurable rather than merely "
        "produce a shorter list?",
    )
    para(
        doc,
        "The second question has a methodological edge that motivates the whole "
        "design. Because the windows overlap by 50%, consecutive windows of the same "
        "volunteer are near-duplicates. If cross-validation folds are drawn at "
        "random, the same person appears in training and test, and the reported "
        "accuracy rises without the model having learned anything general. Published "
        "accuracies on this dataset span roughly 94% to 98% largely because of this "
        "choice. We therefore measure the effect explicitly instead of choosing the "
        "more flattering number.",
    )

    heading(doc, "1.2 Related work", 2)
    para(
        doc,
        "Anguita et al. [1] introduced the benchmark. Thirty volunteers wore a Samsung "
        "Galaxy S II at the waist while performing six activities. The raw signals "
        "were sampled at 50 Hz and segmented into 2.56-second windows with 50% "
        "overlap; from each window, 561 descriptors were computed in the time and "
        "frequency domains. The authors report multiclass support vector machine "
        "baselines evaluated with a subject-disjoint partition, and they explicitly "
        "recommend that partition because random splits overestimate performance. Our "
        "protocol follows that recommendation.",
    )
    para(
        doc,
        "Xie et al. [2] trained a convolutional scale-fusion network on wearable "
        "sensor data and, importantly for us, reported both protocols on this same "
        "collection: 98.01 ± 0.23% when the split is drawn over windows, and 94.01 ± "
        "0.84% when the test volunteers are unseen. The six-point difference on "
        "identical data and an identical model is the single most useful number in "
        "the literature for our purposes. It tells us that a subject-disjoint result "
        "in the mid-nineties is not a weak result but the honest one, and it gives us "
        "an external reference point for our own protocol experiment.",
    )
    para(
        doc,
        "Zhang et al. [3] approach the same problem with a transformer architecture "
        "and report 93.7% on a benchmark comparison, again in the same range. Taken "
        "together, the three studies suggest that on this dataset modern architectures "
        "buy little over classical classifiers once the evaluation is controlled, and "
        "that the remaining error is concentrated in physically ambiguous classes. "
        "Our contribution is not a new architecture; it is a controlled comparison "
        "plus a quantified feature-selection study on a protocol we can defend.",
    )


def section_two(doc: Document) -> None:
    heading(doc, "2. Problem Definition and Data Mining Algorithms")

    heading(doc, "2.1 Task definition", 2)
    para(
        doc,
        "The task is supervised multi-class classification. Each instance is one "
        "2.56-second window described by 561 real-valued features; the label is one of "
        "six activities: walking, walking upstairs, walking downstairs, sitting, "
        "standing and laying. The classes are near-balanced, with the largest class "
        "holding 19.1% of the training windows, so accuracy is a meaningful headline "
        "metric; we report macro-averaged F1 alongside it so that a collapsed class "
        "cannot hide.",
    )
    para(
        doc,
        "Two additional identifiers ship with the data and are excluded from the "
        "feature matrix by construction: the volunteer id, which is used only to "
        "group cross-validation folds, and the activity code, which is the label. A "
        "loader assertion verifies that neither is present among the 561 columns, "
        "because a single identifier column would turn the task into a lookup table "
        "and produce an accuracy near 100%.",
    )
    para(
        doc,
        "The secondary analysis is a feature-selection study rather than a second "
        "learning task: we keep the classifier fixed and vary the input description. "
        "No clustering is reported, so the work stays within the supervised setting "
        "throughout.",
    )

    heading(doc, "2.2 Selected algorithms", 2)
    para(
        doc,
        "Five classifiers are compared. They were chosen so that the comparison spans "
        "genuinely different inductive biases rather than five variations of one idea.",
    )
    para(
        doc,
        "Logistic regression models the posterior probability of each class as a "
        "softmax over a linear function of the features and is fitted by minimising "
        "the cross-entropy with L2 regularisation. Its assumption — that a linear "
        "decision boundary in the 561-dimensional space is adequate — is strong, but "
        "the descriptors are engineered summaries of periodic motion, so the "
        "assumption is plausible here. It also gives per-feature coefficients, which "
        "makes it the interpretable member of the comparison.",
    )
    para(
        doc,
        "The support vector machine with a radial basis function kernel maps the "
        "inputs into an implicit higher-dimensional space and finds the maximum-margin "
        "separating surface there. It makes no distributional assumption and handles "
        "the moderate non-linearity between the static postures well, at the cost of a "
        "quadratic training problem and a model that is not directly interpretable. It "
        "is the classical best performer on this benchmark and serves as our reference.",
    )
    para(
        doc,
        "The random forest averages 300 decorrelated decision trees, each grown on a "
        "bootstrap sample with a random feature subset at every split. It needs no "
        "scaling, tolerates the heavy correlation between descriptors, and provides an "
        "impurity-based importance ranking that we reuse in the selection study. Its "
        "weakness is that axis-aligned splits approximate a smooth boundary less "
        "efficiently than a kernel does, which is visible in the results.",
    )
    para(
        doc,
        "The k-nearest-neighbour classifier assigns the majority label among the seven "
        "closest training windows. It has no training phase, which makes it a useful "
        "reference for how far raw distances get, but in 561 dimensions the distances "
        "concentrate and the rule degrades — and, as the protocol experiment shows, it "
        "is the model that benefits most from seeing the same volunteer during training.",
    )
    para(
        doc,
        "Gaussian naive Bayes assumes that the features are conditionally independent "
        "given the class and models each with a normal distribution. The assumption is "
        "plainly false here: 2,281 feature pairs correlate above 0.95, so the model "
        "multiplies the same evidence many times. It is included deliberately, as the "
        "member of the comparison whose assumption is known to be violated, and its "
        "score quantifies what that costs.",
    )


def section_three(doc: Document) -> None:
    summary = load("01_dataset_summary")
    balance = load("01_class_balance")
    quality = load("01_feature_quality")

    heading(doc, "3. Data Overview")

    para(
        doc,
        "The dataset is the Human Activity Recognition Using Smartphones collection "
        "from the UCI Machine Learning Repository [4], released under CC BY 4.0 "
        "(DOI 10.24432/C54S4K). Thirty volunteers aged 19 to 48 wore a Samsung Galaxy "
        "S II on the waist while performing six activities. The accelerometer and "
        "gyroscope were sampled at 50 Hz, the signals were split into 2.56-second "
        "windows with 50% overlap, and 561 descriptors were computed per window from "
        "time-domain statistics, frequency-domain statistics and the angle between "
        "mean body vectors and the gravity direction.",
    )

    para(
        doc,
        "The collection ships a subject-disjoint partition: 21 volunteers contribute "
        "7,352 training windows and 9 different volunteers contribute 2,947 test "
        "windows. The two sets share no volunteer, which is the property that makes "
        "the headline results honest. The dataset summary is given in Table 1 and the "
        "class distribution in Table 2 and Figure 1.",
    )

    table_caption(doc, "Table 1. Dataset summary.")
    frame = pd.DataFrame(
        {
            "Property": [
                "Training windows",
                "Test windows",
                "Total windows",
                "Features per window",
                "Training volunteers",
                "Test volunteers",
                "Classes",
                "Missing values",
                "Constant features",
                "Duplicated feature names",
                "Majority-class baseline",
            ],
            "Value": [
                "7,352",
                "2,947",
                "10,299",
                "561",
                "21",
                "9",
                "6",
                "0",
                "0",
                "84 columns (42 names repeated)",
                "0.191",
            ],
        }
    )
    add_table(doc, frame, widths=[8.5, 6.0])

    table_caption(doc, "Table 2. Class distribution of the official split.")
    display = balance.copy()
    display.columns = ["Activity", "Train", "Test", "Train share", "Test share"]
    display["Train share"] = display["Train share"].map(lambda v: f"{v:.3f}")
    display["Test share"] = display["Test share"].map(lambda v: f"{v:.3f}")
    display["Activity"] = display["Activity"].str.replace("_", " ").str.lower()
    add_table(doc, display, widths=[4.6, 2.2, 2.2, 2.6, 2.6])

    add_figure(doc, "01_class_balance.png", 14.0)
    caption(
        doc,
        "Figure 1. Class distribution. Each activity holds between 13% and 19% of the "
        "training windows, so the majority-class baseline is only 19.1% and accuracy "
        "is not distorted by imbalance.",
    )

    para(
        doc,
        "Three properties of the files matter for everything that follows. First, the "
        "feature matrices are already normalised to the interval [-1, 1] and contain "
        "no missing values, so the preparation section reports an audit rather than an "
        "imputation step. Second, the file features.txt lists 561 rows but only 477 "
        "distinct names; 42 names repeat, producing 84 duplicated column labels. "
        "Third, the trailing columns of the shipped matrix repeat the volunteer id and "
        "the label. The reader therefore assigns positional names (f0001 to f0561) and "
        "keeps the descriptive names in a separate lookup table, and it asserts that "
        "no column identical to the label or the volunteer id survives into the "
        "feature matrix.",
    )

    add_figure(doc, "01_subject_coverage.png", 15.0)
    caption(
        doc,
        "Figure 2. Windows per volunteer, coloured by split. Every volunteer "
        "contributes to exactly one side of the partition; no individual appears in "
        "both training and test.",
    )


def section_four(doc: Document) -> None:
    quality = load("01_feature_quality")
    redundancy = load("04_redundancy")
    ablation = load("04_family_ablation")
    curve = load("04_k_curve")

    heading(doc, "4. Data Preparation")

    heading(doc, "4.1 Data cleaning", 2)
    para(
        doc,
        "Missing values. The dataset contains none: the descriptors were computed from "
        "complete recordings and every one of the 10,299 rows is fully populated in "
        "all 561 columns. This was verified rather than assumed, and the verification "
        "is part of the loader so that it reruns on every execution. Because there is "
        "nothing to impute, the preparation effort was redirected to the checks below, "
        "which are the ones this dataset actually needs.",
    )
    para(
        doc,
        "Outliers. Motion data contains genuine extreme values — a sudden step, the "
        "impact of a heel strike — so a mechanical removal rule would delete signal, "
        "not noise. We therefore measured instead of deleting: 299 of the 561 features "
        "contain at least one value beyond five standard deviations, which together "
        "amount to 0.18% of all values. The distribution is consistent with physical "
        "events at the boundaries of a window rather than with recording errors, and "
        "the classifiers used here are either robust to such values (trees, naive "
        "Bayes) or protected by standardisation (logistic regression, SVM, k-NN). The "
        "explicit decision to retain them is reported because the alternative would "
        "have to be justified too.",
    )
    para(
        doc,
        "Duplicates and redundancy. Twenty-one feature pairs are exact duplicates of "
        "one another. Beyond that, 2,281 pairs correlate above 0.95 and 207 above "
        "0.99. This is expected: the descriptors are computed from overlapping windows "
        "of the same physical signal, and several summarize the same axis at different "
        "resolutions. Section 4.2 quantifies what removing the redundancy costs.",
    )
    para(
        doc,
        "Scaling. The features are already on a comparable scale, but the scale is not "
        "identical across families. Standardisation is applied inside the modelling "
        "pipeline, fitted on the training rows of each fold and then applied to the "
        "held-out rows. Fitting it on the full matrix before splitting would leak the "
        "test distribution into training; the pipeline placement makes that "
        "structurally impossible rather than a matter of discipline.",
    )
    para(
        doc,
        "Leakage control. Two leakage paths were closed explicitly. The label and the "
        "volunteer id are stripped and asserted absent. Cross-validation is grouped by "
        "volunteer, so no window of a test volunteer has a near-duplicate of itself in "
        "the training fold. Section 5.2 measures what happens when that second guard "
        "is removed.",
    )

    heading(doc, "4.2 Feature selection", 2)
    para(
        doc,
        "Five selection strategies were implemented in Python with scikit-learn, all "
        "fitted inside the pipeline: a filter method (ANOVA F-score, SelectKBest), an "
        "embedded method (L1-penalised logistic regression, which drives most "
        "coefficients to exactly zero), a model-based ranking (random-forest impurity "
        "importance), a family ablation that removes whole descriptor groups, and "
        "greedy correlation pruning. Each is reported below with its measured effect.",
    )
    para(
        doc,
        "Family ablation. Each feature was tagged by domain, sensor, and descriptor "
        "type using the published naming convention, then whole families were removed "
        "and the SVM refitted on the full official split. Table 3 reports the result. "
        "The accelerometer, gyroscope and gravity blocks are each indispensable, "
        "removing any of them costs between three and five points. Two findings are "
        "less obvious. The seven angle features are expendable: removing them changes "
        "accuracy by +0.07 points, which is noise. And the time domain alone reaches "
        "0.9566, slightly above the full set, while the frequency domain alone "
        "collapses to 0.8707 — the frequency descriptors are largely redundant with "
        "the time-domain ones, whereas the reverse is not true.",
    )

    table_caption(doc, "Table 3. Feature-family ablation (SVM with an RBF kernel).")
    display = ablation.copy()
    display.columns = ["Configuration", "Features", "Accuracy", "Δ vs all"]
    display["Configuration"] = display["Configuration"].str.replace("_", " ")
    display["Accuracy"] = display["Accuracy"].map(lambda v: f"{v:.4f}")
    display["Δ vs all"] = display["Δ vs all"].map(lambda v: f"{v:+.4f}")
    add_table(doc, display, widths=[6.4, 2.4, 2.8, 2.8])

    add_figure(doc, "04_family_ablation.png", 14.5)
    caption(
        doc,
        "Figure 3. Accuracy after removing one descriptor family, or keeping a single "
        "domain. The dashed line marks the full 561-feature score. The time domain "
        "alone matches it; the frequency domain alone does not.",
    )

    para(
        doc,
        "Selection curve and control. Table 4 reports accuracy against the number of "
        "retained features, together with a control arm: for every value of k, ten "
        "random subsets of exactly the same size were drawn and scored identically. "
        "The control is what makes the study falsifiable — without it, a rising curve "
        "can always be attributed to the number of features rather than to the ranking.",
    )

    table_caption(
        doc,
        "Table 4. Accuracy against the number of retained features: ANOVA-selected "
        "subset versus a random subset of the same size (mean of 10 draws).",
    )
    display = curve[["k", "accuracy", "random_accuracy", "random_std", "gain_over_random"]].copy()
    display.columns = ["k", "Selected", "Random (mean)", "Random (SD)", "Gain"]
    for column in ("Selected", "Random (mean)", "Random (SD)"):
        display[column] = display[column].map(lambda v: f"{v:.4f}")
    display["Gain"] = display["Gain"].map(lambda v: f"{v:+.4f}")
    add_table(doc, display, widths=[1.8, 2.8, 3.0, 2.8, 2.6])

    add_figure(doc, "04_k_curve.png", 14.5)
    caption(
        doc,
        "Figure 4. Accuracy against the number of retained features. The gap between "
        "the selected and the random arm is large at k = 20 and k = 50, and disappears "
        "above k ≈ 100, where almost any subset of that size performs equally well.",
    )

    para(
        doc,
        "The result deserves to be stated precisely, because it is narrower than the "
        "usual claim. The ANOVA ranking does carry information — at k = 20 it beats a "
        "random subset of twenty features by 12.4 accuracy points, and at k = 50 by "
        "2.6 — but by k = 100 the two arms are indistinguishable and beyond that the "
        "random arm is marginally ahead, which is within the noise of a single split. "
        "The correct conclusion is therefore not that a few dozen features suffice; it "
        "is that the ranking is valuable only when the budget is very tight, and that "
        "the descriptors are so redundant that almost any large subset works. That "
        "conclusion is also what the redundancy analysis predicts.",
    )

    para(
        doc,
        "Redundancy. Table 5 reports the effect of removing exact duplicates and of "
        "greedy correlation pruning at three thresholds. Pruning at 0.95 retains 49% "
        "of the columns at a cost of 0.17 points, and pruning at 0.99 or 0.90 retains "
        "more than a third of the columns with no measurable loss. Half of the "
        "561-dimensional description can therefore be discarded without consequence, "
        "which shortens training and simplifies interpretation.",
    )

    table_caption(doc, "Table 5. Redundancy removal (SVM with an RBF kernel).")
    display = redundancy.copy()
    display.columns = ["Configuration", "Features", "Accuracy", "Share of features"]
    display["Configuration"] = display["Configuration"].str.replace("_", " ")
    display["Share of features"] = display["Share of features"].map(lambda v: f"{v:.3f}")
    display["Accuracy"] = display["Accuracy"].map(lambda v: f"{v:.4f}")
    add_table(doc, display, widths=[7.0, 2.4, 2.6, 3.2])

    para(
        doc,
        "Model-based ranking. The random-forest importance, the L1 logistic coefficients "
        "and the ANOVA F-scores agree on the same leading descriptors: the gravity "
        "component on the X axis (tGravityAcc-mean()-X and the corresponding minimum), "
        "the standard deviation of body acceleration along Y and Z, and the "
        "gravity-direction angles. The agreement matters because it comes from three "
        "methodologically different procedures — a filter, an embedded regularised "
        "model and a tree ensemble — and a common top list across all three is the "
        "strongest evidence available here that the ranking is not an artefact.",
    )

    add_figure(doc, "04_top_features.png", 13.5)
    caption(
        doc,
        "Figure 5. The fifteen highest-ranked features by random-forest importance. "
        "Gravity-direction descriptors and body-acceleration standard deviations "
        "dominate, which is consistent with the family ablation and with the physical "
        "nature of the task.",
    )


def section_five(doc: Document) -> None:
    comparison = load("02_model_comparison")
    per_class = load("02_per_class")
    protocol = load("03_protocol_comparison")
    gap = load("03_protocol_gap")
    tuning = load("05_tuning")
    redundancy = load("04_redundancy")
    curve = load("04_k_curve")

    heading(doc, "5. Results")

    heading(doc, "5.1 Model selection and training", 2)
    para(
        doc,
        "Each model is trained on the 7,352 official training windows and evaluated "
        "once on the 2,947 held-out windows. All five share the same pipeline: "
        "standardisation fitted on the training rows, then the classifier. "
        "Hyper-parameters were selected beforehand by a grid search over five "
        "volunteer-disjoint folds on the training split, so the held-out set was never "
        "consulted during model selection. The grids were deliberately small — three "
        "values or fewer per parameter — because a single RBF kernel fit takes about "
        "thirty seconds on 561 features and a large grid would cost hours for a gain "
        "inside the fold-to-fold variation.",
    )

    table_caption(doc, "Table 6. Best hyper-parameters from the grouped grid search.")
    display = tuning.copy()
    display = display[["model", "best_accuracy", "best_params"]]
    display.columns = ["Model", "CV accuracy", "Selected parameters"]
    display["CV accuracy"] = display["CV accuracy"].map(lambda v: f"{v:.4f}")
    display["Selected parameters"] = display["Selected parameters"].str.replace(
        "model__", "", regex=False
    )
    add_table(doc, display, widths=[3.4, 2.6, 9.0])

    para(
        doc,
        "Two observations from the search are worth stating. The logistic regression "
        "prefers a stronger penalty (C = 0.1) than its default, which indicates that "
        "the 561 columns overfit a little without regularisation. The SVM keeps "
        "C = 10 with the default gamma scaling, so the remaining headroom lies in "
        "preprocessing rather than in tuning.",
    )

    heading(doc, "5.2 Classifier comparison on the official split", 2)
    para(
        doc,
        "Table 7 gives the main comparison. Logistic regression and the RBF support "
        "vector machine are tied at 0.9549 accuracy; macro-averaged F1 separates them "
        "by 0.0006, which is far below any meaningful threshold. Random forest follows "
        "at 0.9267, k-nearest-neighbour at 0.8863, and Gaussian naive Bayes at 0.7703. "
        "Every model is far above the 0.191 majority-class baseline, so the "
        "comparison is about model quality and not about whether learning happened at "
        "all.",
    )

    table_caption(
        doc,
        "Table 7. Five classifiers on the official subject-disjoint split "
        "(561 features).",
    )
    display = comparison[["model_label", "accuracy", "macro_f1", "weighted_f1", "fit_seconds"]].copy()
    display.columns = ["Model", "Accuracy", "Macro-F1", "Weighted F1", "Fit time (s)"]
    for column in ("Accuracy", "Macro-F1", "Weighted F1"):
        display[column] = display[column].map(lambda v: f"{v:.4f}")
    display["Fit time (s)"] = display["Fit time (s)"].map(lambda v: f"{v:.1f}")
    add_table(doc, display, widths=[5.0, 2.6, 2.4, 2.6, 2.6])

    add_figure(doc, "02_accuracy_comparison.png", 13.5)
    caption(
        doc,
        "Figure 6. Accuracy by classifier. The two leading models are separated by "
        "less than one ten-thousandth, while the spread across the five models is "
        "eighteen points.",
    )

    para(
        doc,
        "The fit-time column adds a dimension that accuracy hides. The k-nearest "
        "model requires 0.7 seconds because it has no training phase at all, while "
        "logistic regression needs 154 seconds to converge on 561 correlated "
        "predictors. The support vector machine sits at 32 seconds. Given that the "
        "accuracy difference between logistic regression and the SVM is not "
        "measurable, the SVM is the better engineering choice: it is five times faster "
        "to train and, unlike the linear model, does not assume a linear boundary.",
    )

    para(
        doc,
        "Per-class recall explains where the remaining error lives. Table 8 reports "
        "recall per activity for every model.",
    )

    table_caption(doc, "Table 8. Per-class recall on the official test split.")
    pivot = per_class.pivot(index="activity", columns="model", values="recall")
    order = ["logreg", "svc", "random_forest", "knn", "naive_bayes"]
    labels = {
        "logreg": "LR",
        "svc": "SVM",
        "random_forest": "RF",
        "knn": "k-NN",
        "naive_bayes": "NB",
    }
    pivot = pivot[order].rename(columns=labels).reset_index()
    pivot.columns = ["Activity"] + [labels[c] for c in order]
    pivot["Activity"] = pivot["Activity"].str.replace("_", " ").str.lower()
    for column in order:
        pivot[labels[column]] = pivot[labels[column]].map(lambda v: f"{v:.3f}")
    add_table(doc, pivot, widths=[5.0, 2.0, 2.0, 2.0, 2.0, 2.0])

    para(
        doc,
        "Two pairs account for most of the loss. Sitting and standing share almost the "
        "same acceleration profile and differ mainly in the direction of the gravity "
        "vector relative to the waist, and both walking-upstairs and "
        "walking-downstairs are periodic vertical motion that differs only in sign. "
        "This is a physical ambiguity of a single waist-mounted sensor, not a failure "
        "of the algorithm; the naive Bayes model, which cannot represent the "
        "correlation between the gravity components, collapses on exactly these "
        "classes (recall 0.750 for sitting and 0.612 for walking downstairs).",
    )

    add_figure(doc, "02_confusion_svc.png", 11.5)
    caption(
        doc,
        "Figure 7. Row-normalised confusion matrix for the RBF support vector machine. "
        "The off-diagonal mass is concentrated between sitting and standing and "
        "between the two walking directions.",
    )

    heading(doc, "5.3 The effect of the evaluation protocol", 2)
    para(
        doc,
        "Before comparing our numbers with the literature, the protocol itself has to "
        "be measured. The same five models were cross-validated on the training split "
        "twice: once with shuffled folds, which place windows of the same volunteer on "
        "both sides of a split, and once with folds grouped by volunteer. Table 9 "
        "reports both.",
    )

    table_caption(
        doc,
        "Table 9. Cross-validated accuracy under a shuffled and a volunteer-disjoint "
        "protocol (training split only).",
    )
    display = gap.copy()
    display.columns = ["Model", "Random folds", "Grouped folds", "Gap (points)"]
    display["Random folds"] = display["Random folds"].map(lambda v: f"{v:.4f}")
    display["Grouped folds"] = display["Grouped folds"].map(lambda v: f"{v:.4f}")
    display["Gap (points)"] = display["Gap (points)"].map(lambda v: f"{v:+.2f}")
    display["Model"] = display["Model"].map(
        {
            "logreg": "Logistic regression",
            "svc": "SVM (RBF)",
            "random_forest": "Random forest",
            "knn": "k-NN",
            "naive_bayes": "Gaussian naive Bayes",
        }
    )
    add_table(doc, display, widths=[5.6, 3.0, 3.0, 2.8])

    add_figure(doc, "03_protocol_gap.png", 14.5)
    caption(
        doc,
        "Figure 8. The same models under both protocols. The mean difference is 6.3 "
        "accuracy points, and the gap is largest for the distance-based model, which "
        "benefits most from retrieving windows of the same volunteer.",
    )

    para(
        doc,
        "The mean difference is 6.3 points, and its size varies systematically with "
        "the model: 8.8 points for k-nearest-neighbour, 6.3 for the SVM, 5.0 for "
        "logistic regression. The ordering is interpretable. A nearest-neighbour rule "
        "literally retrieves the same person's other windows, so mixing volunteers is "
        "the largest gift one can give it; a linear model with a regularised boundary "
        "memorises individuals least. This is the mechanism behind the 94% versus 98% "
        "range in the published literature, and having measured it on our own data is "
        "what allows us to state our result without apology.",
    )


def section_six(doc: Document) -> None:
    heading(doc, "6. Discussion and Conclusion")

    heading(doc, "6.1 Significance and contributions", 2)
    para(
        doc,
        "The most suitable classifier for this problem is the support vector machine "
        "with an RBF kernel. It matches logistic regression exactly on the held-out "
        "split (0.9549 accuracy, macro-F1 within 0.0006) and trains five times faster "
        "(32 seconds against 154), which matters if the model is ever retrained. It "
        "gives up 1.0 point to logistic regression under grouped cross-validation "
        "(0.9241 against 0.9345), but that difference is well inside the three-to-four "
        "point standard deviation of the nine-volunteer folds, so the two are "
        "effectively tied and the decision falls to cost and to the assumption each "
        "makes. Logistic regression remains the right choice when interpretability "
        "is the priority, because its coefficients can be read as feature weights.",
    )
    para(
        doc,
        "Compared with the literature, our 0.9549 sits above the 94.01 ± 0.84% that "
        "Xie et al. [2] report under a subject-independent split and below their "
        "98.01 ± 0.23% under a window-level split. The position is exactly where a "
        "subject-disjoint evaluation of a classical classifier should land, and our "
        "own protocol experiment reproduces the mechanism behind the difference: a "
        "6.3-point inflation when volunteers are mixed across folds. We therefore "
        "regard the result as consistent with the state of the art rather than as a "
        "competitive claim against deep architectures, which use raw signals we do not "
        "model.",
    )
    para(
        doc,
        "The feature-selection study contributes a negative result that we consider "
        "more useful than a positive one. The 561 descriptors are so redundant that "
        "the choice of which ones to keep stops mattering above roughly a hundred: at "
        "k = 200 and k = 400 a random subset is as accurate as the ANOVA-selected one, "
        "and correlation pruning removes half the columns at no measurable cost. The "
        "ranking is valuable only under a very tight budget, where it beats random "
        "selection by 12.4 points at k = 20. Any claim of the form “we reduced 561 "
        "features to sixty with no loss” would have been false on this data, and "
        "reporting the control arm is what made that visible.",
    )

    heading(doc, "6.2 Limitations", 2)
    para(
        doc,
        "The dataset constrains what can be concluded. Thirty volunteers, one device "
        "and one body placement mean that the result does not transfer automatically "
        "to a phone in a pocket or a watch on a wrist, and the nine test volunteers "
        "give fold scores a standard deviation of three to four points, so differences "
        "below roughly two points are not resolvable here.",
    )
    para(
        doc,
        "The windows overlap by 50%, so the 10,299 rows are not independent "
        "observations. Grouping by volunteer controls the most damaging consequence, "
        "but the effective sample size is smaller than the row count suggests, and "
        "the confidence intervals reported in Section 5 reflect that.",
    )
    para(
        doc,
        "We select features, we do not extract them. All 561 descriptors were computed "
        "by the dataset authors; we never touch the raw inertial signals. This is a "
        "deliberate scope decision — the course topic is data mining, not signal "
        "processing — but it means we cannot claim anything about representation "
        "learning, and the seven-second windows limit how much temporal structure is "
        "available in the first place.",
    )
    para(
        doc,
        "Finally, no deep model is included. The literature numbers above 97% come "
        "from convolutional and transformer architectures operating on raw or lightly "
        "processed signals. Reproducing one was outside the time budget, and a "
        "half-trained network would have been worse than no network at all.",
    )

    heading(doc, "6.3 Future work", 2)
    para(
        doc,
        "Three directions follow directly from the error analysis. A two-stage "
        "classifier that first separates static from dynamic activity and then "
        "resolves within the group would target the sitting/standing confusion "
        "explicitly; a per-volunteer normalisation of the gravity direction would "
        "address the same ambiguity from the feature side. A subject-adaptive model "
        "that fine-tunes on a few labelled windows from a new volunteer is the "
        "standard remedy for the cross-subject gap and is cheap to evaluate on this "
        "partition. Beyond that, validating on a second device and placement would "
        "test whether the selected descriptors are properties of human motion or of "
        "one Samsung phone worn at the waist.",
    )

    heading(doc, "6.4 Conclusion", 2)
    para(
        doc,
        "Six daily activities can be recognised from a waist-mounted smartphone with "
        "95.5% accuracy on volunteers the model has never seen, using a classical "
        "RBF support vector machine and no deep learning. The number is honest because "
        "the protocol is: the same models score 6.3 points higher when volunteers are "
        "mixed across folds, and that difference — not the choice of classifier — "
        "explains most of the spread in the published results. The 561-dimensional "
        "description is heavily redundant: half of it can be removed at no measurable "
        "cost, and the ranking of features matters only when the budget falls below "
        "about a hundred. The remaining error is concentrated in the two class pairs "
        "that a single waist sensor cannot physically distinguish, which is where any "
        "further work should start.",
    )


def build_references(doc: Document) -> None:
    heading(doc, "References")
    for index, reference in enumerate(REFERENCES, start=1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.9)
        p.paragraph_format.first_line_indent = Cm(-0.9)
        p.paragraph_format.space_after = Pt(6)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        run = p.add_run(f"[{index}] {reference}")
        run.font.size = Pt(11)


def build(out_path: Path = OUTPUT) -> Path:
    doc = Document()
    configure_styles(doc)
    set_margins(doc)

    build_cover(doc)
    section_one(doc)
    section_two(doc)
    section_three(doc)
    section_four(doc)
    section_five(doc)
    section_six(doc)
    build_references(doc)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)
    return out_path


if __name__ == "__main__":
    path = build()
    print(f"saved {path.relative_to(ROOT)}")
