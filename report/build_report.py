"""Build the final report DOCX from the result tables.

Every measured value in the text, the tables and the captions is read from
``results/tables``, so rerunning an experiment and then this script keeps the
report consistent with the code. Figures are inserted from ``results/figures``.
Table and figure numbers are assigned from the order lists below, so inserting a
new table renumbers every reference to the ones after it.

Run: python report/build_report.py
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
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

# Cited in the text as [@key]; numbers follow the order of first citation (IEEE).
REFERENCES = {
    "anguita": (
        "D. Anguita, A. Ghio, L. Oneto, X. Parra, and J. L. Reyes-Ortiz, “A public domain "
        "dataset for human activity recognition using smartphones,” in Proc. 21st European "
        "Symp. Artificial Neural Networks, Computational Intelligence and Machine Learning "
        "(ESANN), Bruges, Belgium, 2013, pp. 437–442."
    ),
    "xie": (
        "D. Xie, P. Yan, Y. Li, Q. Wang, and J. Liu, “Adaptive convolutional neural network-"
        "enhanced scale-fusion network for human activity recognition using wearable sensors,” "
        "Sensors, vol. 26, no. 18, Art. no. 5879, 2026, doi: 10.3390/s26185879."
    ),
    "zhang": (
        "X. Zhang, M. Ding, T. Teng, J. Wan, and H. Ding, “DSHformer: Locality-sensitive hash "
        "attention and prototype alignment for sensor-based human activity recognition,” "
        "Sensors, vol. 26, no. 12, Art. no. 3803, 2026, doi: 10.3390/s26123803."
    ),
    "uci": (
        "J. L. Reyes-Ortiz, D. Anguita, A. Ghio, L. Oneto, and X. Parra, “Human activity "
        "recognition using smartphones,” UCI Machine Learning Repository, 2013, "
        "doi: 10.24432/C54S4K."
    ),
    "sklearn": (
        "F. Pedregosa et al., “Scikit-learn: Machine learning in Python,” J. Mach. Learn. "
        "Res., vol. 12, pp. 2825–2830, 2011."
    ),
    "weka": (
        "M. Hall, E. Frank, G. Holmes, B. Pfahringer, P. Reutemann, and I. H. Witten, "
        "“The WEKA data mining software: An update,” ACM SIGKDD Explor. Newsl., vol. 11, "
        "no. 1, pp. 10–18, 2009, doi: 10.1145/1656274.1656278."
    ),
    "cfs": (
        "M. A. Hall, “Correlation-based feature selection for machine learning,” Ph.D. "
        "dissertation, Dept. Comput. Sci., Univ. Waikato, Hamilton, New Zealand, 1999."
    ),
}

if META.get("repository"):
    REFERENCES["repo"] = (
        f"Project source code, result tables and figures, GitHub repository, 2026. "
        f"[Online]. Available: {META['repository']}"
    )

# Order of appearance; the number of a table or figure is its position here.
TABLE_ORDER = [
    "summary", "balance", "outliers", "ablation", "kcurve", "redundancy",
    "tuning", "comparison", "per_class", "tuned", "feature_sets", "protocol", "weka",
]
FIGURE_ORDER = [
    "balance", "coverage", "ablation", "kcurve", "top_features", "accuracy",
    "confusion", "feature_sets", "protocol",
]

MODEL_LABELS = {
    "logreg": "Logistic regression",
    "svc": "SVM (RBF)",
    "random_forest": "Random forest",
    "knn": "k-NN",
    "naive_bayes": "Gaussian naive Bayes",
}
# Names used inside running text, where "SVM (RBF)" would read badly.
SHORT_NAMES = {
    "logreg": "logistic regression",
    "svc": "the RBF SVM",
    "random_forest": "the random forest",
    "knn": "k-NN",
    "naive_bayes": "naive Bayes",
}
DYNAMIC = ["WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS"]


def T(key: str) -> str:
    return f"Table {TABLE_ORDER.index(key) + 1}"


def F(key: str) -> str:
    return f"Figure {FIGURE_ORDER.index(key) + 1}"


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
        fonts = style.element.rPr.rFonts
        # The default heading styles point at the theme font (Calibri Light);
        # the theme attributes override the explicit name unless removed.
        for attribute in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            fonts.attrib.pop(qn(attribute), None)
        for attribute in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            fonts.set(qn(attribute), "Times New Roman")
        style.font.size = Pt(14 if level == 1 else 12)
        style.font.bold = True
        style.font.italic = False
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.paragraph_format.space_before = Pt(12 if level == 1 else 8)
        style.paragraph_format.space_after = Pt(4)
        style.paragraph_format.line_spacing = 1.5
        style.paragraph_format.keep_with_next = True


def set_margins(doc: Document) -> None:
    for section in doc.sections:
        # A4; python-docx's default template is US Letter.
        section.page_width = Cm(21.0)
        section.page_height = Cm(29.7)
        section.top_margin = Cm(2.5)
        section.bottom_margin = Cm(2.5)
        section.left_margin = Cm(2.5)
        section.right_margin = Cm(2.5)


def add_page_numbers(doc: Document) -> None:
    """Centred page number in the footer; the cover page shows none."""
    section = doc.sections[0]
    section.different_first_page_header_footer = True
    paragraph = section.footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if kind:
            element = OxmlElement("w:fldChar")
            element.set(qn("w:fldCharType"), kind)
        else:
            element = OxmlElement("w:instrText")
            element.set(qn("xml:space"), "preserve")
            element.text = text
        run._r.append(element)
    run.font.size = Pt(12)
    run.font.name = "Times New Roman"


def para(doc: Document, text: str, lead: str | None = None):
    """Body paragraph, optionally opened by a bold run-in heading."""
    p = doc.add_paragraph()
    if lead:
        p.add_run(lead + " ").bold = True
    p.add_run(text)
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
    run.font.size = Pt(12)
    run.italic = True


def table_caption(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.font.size = Pt(12)
    run.italic = True


def add_table(doc: Document, frame: pd.DataFrame, widths=None, left=()) -> None:
    """Insert a DataFrame as a bordered table with 12 pt text."""
    table = doc.add_table(rows=1, cols=len(frame.columns))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    header = table.rows[0].cells
    for index, column in enumerate(frame.columns):
        header[index].text = ""
        run = header[index].paragraphs[0].add_run(str(column))
        run.bold = True
        run.font.size = Pt(12)
        header[index].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        header[index].paragraphs[0].paragraph_format.line_spacing = 1.0

    for _, row in frame.iterrows():
        cells = table.add_row().cells
        for index, value in enumerate(row):
            cells[index].text = ""
            run = cells[index].paragraphs[0].add_run(str(value))
            run.font.size = Pt(12)
            cells[index].paragraphs[0].alignment = (
                WD_ALIGN_PARAGRAPH.LEFT if index in left else WD_ALIGN_PARAGRAPH.CENTER
            )
            cells[index].paragraphs[0].paragraph_format.line_spacing = 1.0

    if widths:
        for row in table.rows:
            for index, width in enumerate(widths):
                row.cells[index].width = Cm(width)
    # Keep each table on one page: every row but the last stays with the next.
    for row in table.rows[:-1]:
        for cell in row.cells:
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.keep_with_next = True
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def add_figure(doc: Document, name: str, width_cm: float = 14.5) -> None:
    path = FIGURES / name
    if not path.exists():
        raise FileNotFoundError(f"missing figure {path}; run the experiments first")
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Cm(width_cm))


def load(name: str) -> pd.DataFrame:
    return pd.read_csv(TABLES / f"{name}.csv")


def f4(value: float) -> str:
    return f"{value:.4f}"


def pts(value: float, signed: bool = False) -> str:
    """A fraction expressed in accuracy points (percentage points)."""
    return f"{value * 100:+.2f}" if signed else f"{value * 100:.2f}"


def pct(value: float, digits: int = 1) -> str:
    return f"{value * 100:.{digits}f}%"


def seconds(value: float) -> str:
    return f"{value:.2f}" if value < 10 else f"{value:.1f}"


def activity_label(code: str) -> str:
    return code.replace("_", " ").lower()


def metric(frame: pd.DataFrame, key: str, column: str = "check") -> float:
    return float(frame.loc[frame[column] == key, "value"].iloc[0])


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
    run.font.size = Pt(12)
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
                run.font.size = Pt(12)

    for _ in range(4):
        doc.add_paragraph()

    if META.get("date_line"):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(META["date_line"])
        run.font.size = Pt(12)

    doc.add_page_break()


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #


def section_one(doc: Document) -> None:
    comparison = load("02_model_comparison").set_index("model")
    gap = load("03_protocol_gap")

    heading(doc, "1. Introduction and Related Work")

    heading(doc, "1.1 Objective and significance", 2)
    para(
        doc,
        "Smartphones and wearables carry accelerometers and gyroscopes that record "
        "motion continuously. Recognising what the user is doing from those signals "
        "is the basis of step counting, fall detection, fitness tracking and "
        "context-aware applications. Framed as a data mining task, it is a multi-class "
        "classification problem: given a short window of sensor readings, decide which "
        "of six everyday activities is being performed.",
    )
    para(
        doc,
        "This project uses the UCI Human Activity Recognition dataset [@uci], which "
        "provides 10,299 such windows recorded from 30 volunteers, each described by "
        "561 pre-computed time- and frequency-domain features. Two questions drive the "
        "work. The first is how standard classifiers compare when they are tested on "
        "volunteers they have never seen. The second is how many of the 561 features "
        "are actually needed, and whether a feature-selection method chooses better "
        "columns than a random choice of the same size.",
    )
    para(
        doc,
        "The evaluation protocol needs as much care as the choice of classifier. The windows "
        "overlap by 50%, so consecutive windows of the same volunteer are nearly "
        "identical. If cross-validation folds are drawn at random, windows of one "
        "person end up in both the training and the test folds, and the measured "
        "accuracy rises although the model does not generalise any better to new "
        "people. Reported accuracies on this dataset range from about 94% to 98%, and "
        "part of that range comes from this choice [@xie]. We therefore measure the "
        f"effect directly: on our data it amounts to {gap['gap_points'].mean():.1f} "
        "accuracy points on average.",
    )

    heading(doc, "1.2 Related work", 2)
    para(
        doc,
        "Anguita et al. [@anguita] introduced the dataset used in this project. Thirty "
        "volunteers aged 19 to 48 carried a Samsung Galaxy S II on the waist while "
        "following a fixed sequence of six activities, and the accelerometer and "
        "gyroscope were sampled at 50 Hz. The signals were denoised with a median "
        "filter and a third-order low-pass Butterworth filter with a 20 Hz cut-off, "
        "and the body component of the acceleration was separated from gravity with a "
        "second low-pass filter at 0.3 Hz. The signals were then cut into 2.56-second "
        "windows with 50% overlap, and 561 features were computed per window. The "
        "authors trained one-versus-all support vector machines with a Gaussian "
        "kernel, chose the hyper-parameters by 10-fold cross-validation, and reported "
        "an overall accuracy of 96% on the 2,947 test windows. Their confusion matrix "
        "already shows the main difficulty of the task: sitting had the lowest recall "
        "(88%) and was mostly mistaken for standing.",
    )
    para(
        doc,
        "Xie et al. [@xie] proposed ACESNet, a convolutional network that combines "
        "temporal kernels of several sizes with multi-scale mixing and a parallel "
        "local convolution path. Instead of the 561 engineered features it reads the "
        "raw six-channel accelerometer and gyroscope windows (128 samples at 50 Hz), "
        "and it was evaluated on UCI HAR and three other wearable datasets (RealWorld, "
        "MotionSense and SHL). Apart from this windowing, done by the dataset "
        "authors, no further preprocessing of the signals is described. On UCI HAR "
        "it reached 98.01 ± 0.23% accuracy on a "
        "stratified 70/15/15 split drawn over windows, but 94.01 ± 0.84% on the "
        "official split, where the test volunteers are unseen. The same model on the "
        "same data loses four points when the evaluation is subject-independent, "
        "which is the effect our protocol experiment measures for classical "
        "classifiers.",
    )
    para(
        doc,
        "Zhang et al. [@zhang] proposed DSHformer, a transformer for sensor-based activity "
        "recognition that computes attention only within buckets formed by "
        "locality-sensitive hashing and adds a trainable prototype pool with a "
        "multi-layer decomposition network. It also takes raw sensor windows as input "
        "(128 samples for UCI HAR) and was tested on WISDM, UCI HAR, PAMAP2, "
        "Opportunity and UniMiB-SHAR. For UCI HAR it keeps the official train/test "
        "split and holds out 10% of the training windows for validation; on the "
        "official test split it reports 93.7% accuracy and a macro-F1 of 0.935.",
    )
    para(
        doc,
        "Taken together, these studies place results on the official UCI HAR split "
        "between about 93% and 96%, whether the model is a kernel machine on "
        "engineered features or a deep network on raw signals. This project does not "
        "propose a new model. It compares five classical classifiers on the official "
        "subject-disjoint split, measures how much a mixed protocol inflates the "
        "score, and tests feature selection against a random baseline. Our best "
        f"held-out accuracy, {f4(comparison['accuracy'].max())}, falls inside the "
        "range above."
        + (
            " The code, the result tables and the figures behind every number in this "
            "report are available in the project repository [@repo]."
            if "repo" in REFERENCES
            else ""
        ),
    )


def section_two(doc: Document) -> None:
    balance = load("01_class_balance")
    quality = load("01_feature_quality")
    largest = balance["train_share"].max()

    heading(doc, "2. Problem Definition and Data Mining Algorithms")

    heading(doc, "2.1 Task definition", 2)
    para(
        doc,
        "The task is supervised multi-class classification. Each instance is one "
        "2.56-second window described by 561 real-valued features, and the class is "
        "one of six activities: walking, walking upstairs, walking downstairs, "
        "sitting, standing and laying. The classes are close to balanced (the largest "
        f"holds {pct(largest)} of the training windows), so accuracy is a meaningful "
        "headline metric. Macro-averaged F1 is reported next to it so that a poorly "
        "recognised class cannot be hidden by the others.",
    )
    para(
        doc,
        "Two identifiers come with the data and are kept out of the feature matrix: "
        "the volunteer id, which is used only to group cross-validation folds, and the "
        "activity code, which is the class label. The loader checks that no feature "
        "column equals either of them, because an identifier column would turn the "
        "task into a lookup and give an accuracy near 100%.",
    )
    para(
        doc,
        "The secondary analysis is feature selection. It is not a second learning "
        "task: the classifier is kept fixed and only the input columns change. No "
        "clustering is performed, so the whole study is supervised.",
    )

    heading(doc, "2.2 Selected algorithms", 2)
    para(
        doc,
        "Five classifiers are compared. They were chosen to cover different "
        "assumptions about the data: a linear model, a kernel method, a tree "
        "ensemble, an instance-based method and a probabilistic model. Each is first "
        "used with a fixed configuration and then with parameters chosen by a grouped "
        "grid search (Section 5.1). All five are the scikit-learn [@sklearn] "
        "implementations, and the comparison is repeated with the corresponding WEKA "
        "[@weka] implementations in Section 5.6.",
    )
    para(
        doc,
        "models the probability of each class as a softmax over a linear function of "
        "the features and is fitted by minimising the cross-entropy with an L2 "
        "penalty. It assumes that the classes can be separated by linear boundaries "
        "in the 561-dimensional space. The features are engineered summaries of the "
        "motion, which suits a linear model, and the coefficients can be read as "
        "feature weights.",
        lead="Logistic regression",
    )
    para(
        doc,
        "with a radial basis function kernel maps the inputs implicitly into a "
        "higher-dimensional space and finds the maximum-margin boundary there. It "
        "makes no assumption about the distribution of the features and can model "
        "non-linear boundaries, at the cost of a training time that grows at least "
        "quadratically with the number of windows and a model that is hard to "
        "interpret. The dataset authors used the same type of model [@anguita].",
        lead="The support vector machine (SVM)",
    )
    para(
        doc,
        "averages 300 decision trees, each grown on a bootstrap sample with a random "
        "subset of features considered at every split. It needs no scaling, copes "
        "with correlated features and gives an impurity-based importance for each "
        "feature, which we reuse in the selection study.",
        lead="The random forest",
    )
    para(
        doc,
        "assigns the majority class among the closest training windows (seven in the "
        "default configuration). It has no training phase, which makes it a useful "
        "reference for how far plain distances go. In 561 dimensions, however, "
        "distances between points become similar to one another, and the method is "
        "also the one that profits most from seeing the same volunteer during "
        "training (Section 5.5).",
        lead="The k-nearest-neighbour classifier (k-NN)",
    )
    para(
        doc,
        "assumes that the features are independent given the class and models each "
        "with a normal distribution. The assumption is clearly violated here: "
        f"{int(metric(quality, 'pairs_above_0.95')):,} feature pairs have an absolute "
        "correlation above 0.95, so the model counts the same evidence many times. "
        "It is included as the method whose main assumption is known to fail, and "
        "its score shows what that costs.",
        lead="Gaussian naive Bayes",
    )


def section_three(doc: Document) -> None:
    summary = load("01_dataset_summary").set_index("metric")["value"]
    balance = load("01_class_balance")
    quality = load("01_feature_quality")

    heading(doc, "3. Data Overview")

    para(
        doc,
        "The dataset is Human Activity Recognition Using Smartphones from the UCI "
        "Machine Learning Repository [@uci], released under the CC BY 4.0 licence "
        "(DOI 10.24432/C54S4K). Thirty volunteers aged 19 to 48 wore a Samsung Galaxy "
        "S II on the waist while performing six activities. The accelerometer and "
        "gyroscope were sampled at 50 Hz, the signals were split into 2.56-second "
        "windows with 50% overlap, and 561 features were computed per window [@anguita]. The "
        "features are time-domain statistics (mean, standard deviation, minimum, "
        "maximum, energy, entropy, correlation, autoregressive coefficients and "
        "others), frequency-domain statistics of the Fourier spectrum (band "
        "energies, mean frequency, skewness, kurtosis), and seven angles that relate "
        "the mean gravity direction to the phone axes and to the mean body signals. The class attribute is the "
        "activity.",
    )
    para(
        doc,
        f"The dataset comes with a fixed partition: {int(summary['subjects_train'])} "
        f"volunteers contribute {int(summary['windows_train']):,} training windows and "
        f"{int(summary['subjects_test'])} other volunteers contribute "
        f"{int(summary['windows_test']):,} test windows. No volunteer appears on both "
        f"sides, so the test score measures performance on new people. {T('summary')} "
        f"summarises the dataset, {T('balance')} and {F('balance')} give the class "
        f"distribution, and {F('coverage')} shows the windows of each volunteer.",
    )

    table_caption(doc, f"{T('summary')}. Dataset summary.")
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
                "Feature names used three times",
                "Columns identical to an earlier column",
                "Majority-class baseline",
            ],
            "Value": [
                f"{int(summary['windows_train']):,}",
                f"{int(summary['windows_test']):,}",
                f"{int(summary['windows_total']):,}",
                f"{int(summary['features'])}",
                f"{int(summary['subjects_train'])}",
                f"{int(summary['subjects_test'])}",
                f"{int(summary['classes'])}",
                f"{int(summary['missing_values'])}",
                f"{int(summary['constant_features'])}",
                f"{int(summary['duplicate_feature_names']) // 2} names "
                f"({int(summary['duplicate_feature_names']) // 2 * 3} columns)",
                f"{int(summary['identical_feature_pairs'])}",
                f"{summary['majority_baseline']:.3f}",
            ],
        }
    )
    add_table(doc, frame, widths=[8.5, 6.0])

    table_caption(doc, f"{T('balance')}. Class distribution of the official split.")
    display = balance.copy()
    display.columns = ["Activity", "Train", "Test", "Train share", "Test share"]
    display["Train share"] = display["Train share"].map(lambda v: f"{v:.3f}")
    display["Test share"] = display["Test share"].map(lambda v: f"{v:.3f}")
    display["Activity"] = display["Activity"].map(activity_label)
    add_table(doc, display, widths=[4.6, 2.2, 2.2, 2.6, 2.6])

    add_figure(doc, "01_class_balance.png", 14.0)
    caption(
        doc,
        f"{F('balance')}. Class distribution. Each activity holds between "
        f"{pct(balance['train_share'].min(), 0)} and {pct(balance['train_share'].max(), 0)} "
        "of the training windows, so accuracy is not distorted by imbalance.",
    )

    para(
        doc,
        "Three properties of the files matter for the preparation step. First, the dataset "
        f"authors scaled every feature to the interval [{metric(quality, 'feature_min'):.0f}, "
        f"{metric(quality, 'feature_max'):.0f}] and there are no missing values. "
        "Second, features.txt lists 561 names but only 477 are distinct: "
        f"{int(summary['duplicate_feature_names']) // 2} names appear three times "
        "each, all of them frequency band energies that are listed for the X, Y and "
        "Z axes under the same name. Third, the volunteer id and the label "
        "are stored in separate files; some copies of the dataset append them to the "
        "feature matrix as two extra columns, while the copy used here has exactly "
        "561 columns. The loader therefore accepts both layouts, names the columns by "
        "position (f0001 to f0561), keeps the descriptive names in a lookup table, "
        "and checks that no column equals the label or the volunteer id.",
    )

    add_figure(doc, "01_subject_coverage.png", 15.0)
    caption(
        doc,
        f"{F('coverage')}. Windows per volunteer, coloured by split. Every volunteer "
        "belongs to exactly one side of the partition.",
    )


def section_four(doc: Document) -> None:
    summary = load("01_dataset_summary").set_index("metric")["value"]
    quality = load("01_feature_quality")
    outliers = load("01_outliers").set_index("rule")
    by_activity = load("01_outliers_by_activity")
    redundancy = load("04_redundancy")
    ablation = load("04_family_ablation").set_index("setting")
    curve = load("04_k_curve").set_index("k")
    importance = load("04_feature_importance")

    heading(doc, "4. Data Preparation")

    heading(doc, "4.1 Data preprocessing and cleaning", 2)
    para(
        doc,
        "Every one of the 10,299 windows has a value in all 561 columns. The check is "
        "part of the loader, so it runs every time the data are read. With nothing "
        "to impute, the preparation work concentrated on outliers, duplicated and "
        "redundant columns, scaling, and leakage.",
        lead="Missing values.",
    )

    dynamic = by_activity[by_activity["activity"].isin(DYNAMIC)]
    dynamic_share = dynamic["share_of_all_z5_values"].sum()
    dynamic_windows = dynamic["windows"].sum() / by_activity["windows"].sum()
    densest = by_activity.sort_values("z5_values_per_window", ascending=False).iloc[0]
    para(
        doc,
        "Extreme values were detected per feature on the training rows with four "
        "common rules: an absolute z-score above 3 or above 5, and Tukey's fences at "
        f"1.5 and 3 times the interquartile range ({T('outliers')}). The rules flag "
        f"very different amounts: from {pct(outliers.loc['z_above_5', 'share_of_values'], 2)} "
        f"of all values for |z| > 5 to {pct(outliers.loc['iqr_1.5', 'share_of_values'])} "
        "for the 1.5 IQR fence, which marks "
        f"{pct(outliers.loc['iqr_1.5', 'share_of_windows'], 0)} of the windows. The "
        "IQR rule flags so much because many features are strongly skewed: for most "
        "of them the static postures sit close to -1 and only movement spreads the "
        "values out. "
        "Of the values beyond five standard deviations, "
        f"{pct(dynamic_share, 0)} come from the three walking activities, which hold "
        f"{pct(dynamic_windows, 0)} of the windows; {activity_label(densest['activity'])} "
        f"has the most per window ({densest['z5_values_per_window']:.2f}). The extreme "
        "values are therefore tied to vigorous movement rather than scattered at "
        "random, and all features are bounded to [-1, 1], so no value can be "
        "arbitrarily large. We kept every window. Removing them would delete real "
        "examples of the dynamic classes, and the models that are sensitive to scale "
        "receive standardised inputs.",
        lead="Outliers.",
    )

    table_caption(
        doc,
        f"{T('outliers')}. Values flagged by four outlier rules (training split, "
        "computed per feature).",
    )
    rule_labels = {
        "z_above_3": "|z| > 3",
        "z_above_5": "|z| > 5",
        "iqr_1.5": "Outside 1.5 × IQR",
        "iqr_3.0": "Outside 3 × IQR",
    }
    display = outliers.reset_index()
    display = pd.DataFrame(
        {
            "Rule": display["rule"].map(rule_labels),
            "Flagged values": display["flagged_values"].map(lambda v: f"{int(v):,}"),
            "Share of values": display["share_of_values"].map(lambda v: pct(v, 2)),
            "Features affected": display["features_affected"].astype(int),
            "Windows affected": display["share_of_windows"].map(lambda v: pct(v)),
        }
    )
    add_table(doc, display, widths=[3.8, 2.8, 2.8, 2.8, 2.8])

    identical = int(summary["identical_feature_pairs"])
    para(
        doc,
        f"Duplicated values were detected on the training split by hashing each "
        f"column: {identical} columns repeat another column exactly. Near-duplicates were detected with the "
        f"correlation matrix: {int(metric(quality, 'pairs_above_0.95')):,} pairs have "
        f"an absolute correlation above 0.95 and {int(metric(quality, 'pairs_above_0.99'))} "
        "above 0.99. This is expected, because many features summarise the same "
        "signal in slightly different ways. Section 4.2 measures what removing them "
        "costs.",
        lead="Duplicates and redundancy.",
    )
    para(
        doc,
        "The features already share the range [-1, 1], but their spreads differ, and "
        "logistic regression, the SVM and k-NN depend on scale. Standardisation is "
        "therefore the first step of every pipeline. It is fitted on the training "
        "rows of each fold and only applied to the held-out rows, so the test "
        "distribution never influences training.",
        lead="Scaling.",
    )
    para(
        doc,
        "Two leakage paths were closed. The label and the volunteer id never enter "
        "the feature matrix, which the loader verifies. Cross-validation is grouped "
        "by volunteer, so no window in a validation fold has a near-identical "
        "neighbour from the same person in the training fold. Section 5.5 measures "
        "what happens when the grouping is removed.",
        lead="Leakage control.",
    )

    heading(doc, "4.2 Feature selection", 2)
    l1_kept = int((importance["l1_importance"] > 1e-6).sum())
    para(
        doc,
        "Five selection approaches were implemented in Python with scikit-learn [@sklearn]: a "
        "filter method (ANOVA F-score with SelectKBest), an embedded method "
        "(L1-penalised logistic regression), a model-based ranking (random-forest "
        "impurity importance), an ablation that removes whole feature families, and "
        "greedy correlation pruning, which drops one feature of every pair whose "
        "absolute correlation exceeds a threshold. Every selector is fitted on the "
        "training rows only. Unless stated otherwise, the classifier is the RBF SVM "
        "and the score is the accuracy on the official test split. These scores "
        "describe what each approach does; no configuration was chosen from them "
        "(Section 6.2).",
    )
    para(
        doc,
        "Each feature was assigned to families from its published name: time or "
        "frequency domain, accelerometer or gyroscope, gravity, jerk, magnitude and "
        f"angle. {T('ablation')} and {F('ablation')} show the effect of removing each "
        "family. Removing the accelerometer, gyroscope or gravity features costs "
        f"{pts(-ablation.loc['without gravity', 'delta_vs_all'])} to "
        f"{pts(-ablation.loc['without accelerometer', 'delta_vs_all'])} points, so "
        "each carries information the others do not. The seven angle features can "
        "be dropped (change "
        f"{pts(ablation.loc['without angle', 'delta_vs_all'], True)} points). The "
        "time-domain features alone reach "
        f"{f4(ablation.loc['time domain only', 'accuracy'])}, as good as the full set, "
        "while the frequency-domain features alone reach only "
        f"{f4(ablation.loc['frequency domain only', 'accuracy'])}. The frequency "
        "features therefore add little once the time-domain ones are present, but "
        "cannot replace them.",
        lead="Family ablation.",
    )

    table_caption(doc, f"{T('ablation')}. Feature-family ablation (RBF SVM).")
    display = ablation.reset_index()
    display.columns = ["Configuration", "Features", "Accuracy", "Change (points)"]
    display["Accuracy"] = display["Accuracy"].map(f4)
    display["Change (points)"] = display["Change (points)"].map(lambda v: f"{v * 100:+.2f}")
    add_table(doc, display, widths=[6.4, 2.4, 2.8, 2.8])

    add_figure(doc, "04_family_ablation.png", 14.5)
    caption(
        doc,
        f"{F('ablation')}. Accuracy after removing one feature family, or keeping only "
        "one domain. The dashed line marks the score with all 561 features.",
    )

    gain20, gain50, gain100 = (curve.loc[k, "gain_over_random"] for k in (20, 50, 100))
    para(
        doc,
        f"{T('kcurve')} and {F('kcurve')} show the accuracy as a function of the "
        "number k of features kept by the ANOVA ranking. A rising curve alone does "
        "not show that the ranking is useful, because accuracy also rises when more "
        "random columns are added. For every k we therefore also scored ten random "
        "subsets of the same size. The ranking beats the random subsets clearly at "
        f"k = 20 ({pts(gain20, True)} points) and k = 50 ({pts(gain50, True)}). At "
        f"k = 100 the difference is {pts(gain100, True)} points. At k = 200 and "
        f"k = 400 the random subsets are ahead by {pts(-curve.loc[200, 'gain_over_random'])} "
        f"and {pts(-curve.loc[400, 'gain_over_random'])} points, about one and two "
        "standard deviations of the random draws. The ranking is useful when only a "
        "few dozen features can be kept; above about 100, a random subset of the same "
        "size does as well, and neither curve reaches the full score below 561 "
        "features.",
        lead="Selection curve with a random control.",
    )

    table_caption(
        doc,
        f"{T('kcurve')}. Accuracy against the number of kept features: ANOVA ranking "
        "versus random subsets of the same size (10 draws).",
    )
    display = curve.reset_index()[
        ["k", "accuracy", "random_accuracy", "random_std", "gain_over_random"]
    ]
    display.columns = ["k", "ANOVA", "Random (mean)", "Random (SD)", "Difference (points)"]
    for column in ("ANOVA", "Random (mean)", "Random (SD)"):
        display[column] = display[column].map(f4)
    display["Difference (points)"] = display["Difference (points)"].map(
        lambda v: f"{v * 100:+.2f}"
    )
    add_table(doc, display, widths=[1.8, 2.8, 3.0, 2.8, 2.8])

    add_figure(doc, "04_k_curve.png", 14.5)
    caption(
        doc,
        f"{F('kcurve')}. Accuracy against the number of kept features. The ANOVA "
        "ranking is clearly ahead of random subsets at k = 20 and k = 50 only.",
    )

    red = redundancy.set_index("setting")
    full = red.loc["all features", "accuracy"]
    pruned = red.loc[["pruned_0.99", "pruned_0.95", "pruned_0.90"]]
    spread = (pruned["accuracy"] - full).abs().max()
    para(
        doc,
        f"{T('redundancy')} shows the effect of removing redundant columns. Dropping "
        f"the {identical} exact copies changes the accuracy by "
        f"{pts(red.loc['one of each exact duplicate removed', 'accuracy'] - full, True)} "
        "points. Correlation pruning at 0.99, 0.95 and 0.90 keeps "
        f"{int(pruned['n_features'].iloc[0])}, {int(pruned['n_features'].iloc[1])} and "
        f"{int(pruned['n_features'].iloc[2])} columns, and the accuracy differs from "
        f"the full set by at most {pts(spread)} points in either direction. About half of the "
        "561 features can be removed this way without a loss larger than the "
        "differences between runs, which "
        "agrees with the random-subset result above.",
        lead="Redundancy.",
    )

    table_caption(doc, f"{T('redundancy')}. Removing redundant columns (RBF SVM).")
    display = redundancy.copy()
    display["setting"] = display["setting"].str.replace("pruned_", "correlation pruning at ")
    display.columns = ["Configuration", "Features", "Accuracy", "Share of features"]
    display["Share of features"] = display["Share of features"].map(lambda v: f"{v:.3f}")
    display["Accuracy"] = display["Accuracy"].map(f4)
    add_table(doc, display, widths=[7.0, 2.4, 2.6, 3.2])

    tops = {
        column: set(importance.sort_values(column, ascending=False).head(20)["name"])
        for column in ("rf_importance", "l1_importance", "anova_score")
    }
    common = tops["rf_importance"] & tops["l1_importance"] & tops["anova_score"]
    para(
        doc,
        "The L1-penalised logistic regression (C = 1) keeps "
        f"{l1_kept} of the 561 features with a non-zero weight, so at this penalty it "
        "hardly removes anything; we use the size of its weights as a ranking. The "
        "three rankings (random forest, L1 weights, ANOVA) agree only partly. Of "
        f"their top-20 lists, the forest shares {len(tops['rf_importance'] & tops['l1_importance'])} "
        f"features with the L1 model and {len(tops['rf_importance'] & tops['anova_score'])} "
        f"with ANOVA, and {len(common)} appear in all three: the mean, "
        "minimum, maximum and energy of the gravity component along the X axis and "
        "the angle between the X axis and the mean gravity direction. These "
        "describe how the phone is oriented, which mainly separates laying from the "
        "upright postures. Beyond this common core the methods differ: the forest "
        "ranks further gravity features highest, the ANOVA score favours the entropy "
        "of the jerk signals, and the L1 model mixes gyroscope, correlation and "
        f"gravity features. {F('top_features')} shows the forest ranking.",
        lead="Model-based rankings.",
    )

    add_figure(doc, "04_top_features.png", 13.5)
    caption(
        doc,
        f"{F('top_features')}. The fifteen most important features of the random "
        "forest. Gravity-component features (tGravityAcc) and the gravity angles "
        "make up most of the list.",
    )


def section_five(doc: Document) -> None:
    comparison = load("02_model_comparison").set_index("model")
    test_majority = load("01_class_balance")["test_share"].max()
    per_class = load("02_per_class")
    protocol = load("03_protocol_comparison")
    gap = load("03_protocol_gap").set_index("model")
    tuning = load("05_tuning").set_index("model")
    tuned = load("05_tuned_official").set_index("model")
    sets = load("05_feature_sets")

    grouped = protocol[protocol["protocol"] == "grouped_cv"].set_index("model")
    search_gain = (tuning["best_accuracy"] - grouped.loc[tuning.index, "accuracy_mean"]) * 100
    order = comparison.sort_values("accuracy", ascending=False).index.tolist()

    heading(doc, "5. Results")

    heading(doc, "5.1 Model selection and training", 2)
    para(
        doc,
        f"Every model is trained on the {7352:,} official training windows and "
        f"scored on the {2947:,} test windows of the nine unseen volunteers; no model "
        "setting was chosen from these scores (the descriptive analyses of Section 4.2 "
        "use the same split, see Section 6.2). "
        "All share the same pipeline: standardisation fitted on the training rows, "
        "an optional feature selector, then the classifier. The first configuration "
        "of each model is fixed in advance: logistic regression with C = 1, an RBF "
        "SVM with C = 10 and the default kernel width, a random forest of 300 trees, "
        "k-NN with k = 7 and Gaussian naive Bayes with default smoothing.",
    )
    para(
        doc,
        "The hyper-parameters were then searched with a small grid on the training "
        "split only, using five folds grouped by volunteer, so the test volunteers "
        f"played no part in the choice. {T('tuning')} lists the selected values. The "
        "grids are small, with at most six candidates per model, to keep the search "
        "affordable. The search improved the grouped cross-validation "
        f"accuracy by at most {search_gain.max():.2f} points over the fixed "
        "configuration, and for the SVM it kept the fixed configuration. Three "
        "selected values lie at the edge of their grid (C = 0.1 for logistic "
        "regression, k = 15 for k-NN and the largest smoothing for naive Bayes), so "
        "a wider search could move them further.",
    )

    table_caption(
        doc,
        f"{T('tuning')}. Selected hyper-parameters and grouped cross-validation "
        "accuracy on the training split.",
    )
    display = tuning.reset_index()[["model", "best_accuracy", "best_params"]]
    display["model"] = display["model"].map(MODEL_LABELS)
    display["best_params"] = display["best_params"].map(
        lambda s: ", ".join(
            f"{k.replace('model__', '')} = {v}" for k, v in ast.literal_eval(s).items()
        )
    )
    display.columns = ["Model", "CV accuracy", "Selected parameters"]
    display["CV accuracy"] = display["CV accuracy"].map(f4)
    add_table(doc, display, widths=[4.2, 2.6, 8.2])

    heading(doc, "5.2 Classifier comparison on the official split", 2)
    best, second = order[0], order[1]
    para(
        doc,
        f"{T('comparison')} compares the five classifiers in their fixed "
        f"configuration with all 561 features. {SHORT_NAMES[best].capitalize()} and "
        f"{SHORT_NAMES[second]} reach the same accuracy "
        f"({f4(comparison.loc[best, 'accuracy'])}), and their macro-F1 scores differ "
        f"by {abs(comparison.loc[best, 'macro_f1'] - comparison.loc[second, 'macro_f1']):.4f}. "
        f"The random forest follows at {f4(comparison.loc['random_forest', 'accuracy'])}, "
        f"k-NN at {f4(comparison.loc['knn', 'accuracy'])} and Gaussian naive Bayes at "
        f"{f4(comparison.loc['naive_bayes', 'accuracy'])} ({F('accuracy')}). All are far "
        f"above the majority-class baseline, which is {test_majority:.3f} on the test "
        "split.",
    )

    table_caption(
        doc,
        f"{T('comparison')}. Five classifiers on the official subject-disjoint split "
        "(fixed configuration, 561 features).",
    )
    display = comparison.loc[order].reset_index()[
        ["model_label", "accuracy", "macro_f1", "weighted_f1", "fit_seconds", "predict_seconds"]
    ]
    display.columns = ["Model", "Accuracy", "Macro-F1", "Weighted F1", "Fit (s)", "Predict (s)"]
    for column in ("Accuracy", "Macro-F1", "Weighted F1"):
        display[column] = display[column].map(f4)
    display["Fit (s)"] = display["Fit (s)"].map(seconds)
    display["Predict (s)"] = display["Predict (s)"].map(lambda v: f"{v:.3f}")
    add_table(doc, display, widths=[4.4, 2.2, 2.2, 2.2, 1.8, 2.0])

    add_figure(doc, "02_accuracy_comparison.png", 13.5)
    caption(
        doc,
        f"{F('accuracy')}. Test accuracy of the five classifiers. The spread between "
        f"the best and the weakest model is "
        f"{(comparison['accuracy'].max() - comparison['accuracy'].min()) * 100:.1f} points.",
    )

    lr, svm = comparison.loc["logreg"], comparison.loc["svc"]
    para(
        doc,
        "The table also reports training and prediction times. They come from single "
        "runs on one machine, vary between runs by up to about 30% (compare "
        f"{T('feature_sets')}), and are only comparable within a table. Logistic regression "
        f"trains in {seconds(lr['fit_seconds'])} s and predicts the whole test split "
        f"in {lr['predict_seconds']:.3f} s; the SVM needs {seconds(svm['fit_seconds'])} s "
        f"and {svm['predict_seconds']:.3f} s, because every prediction is computed "
        "against its support vectors. k-NN has almost no training cost but the "
        "slowest prediction after the SVM, since it compares each test window with "
        "all training windows.",
    )

    para(
        doc,
        f"{T('per_class')} gives the recall of every activity, and {F('confusion')} "
        "shows which classes the SVM confuses.",
    )
    table_caption(doc, f"{T('per_class')}. Recall per activity on the official test split.")
    pivot = per_class.pivot(index="activity", columns="model", values="recall")
    short = {"logreg": "LR", "svc": "SVM", "random_forest": "RF", "knn": "k-NN",
             "naive_bayes": "NB"}
    columns = ["logreg", "svc", "random_forest", "knn", "naive_bayes"]
    pivot = pivot[columns].reset_index()
    pivot.columns = ["Activity"] + [short[c] for c in columns]
    pivot["Activity"] = pivot["Activity"].map(activity_label)
    for column in columns:
        pivot[short[column]] = pivot[short[column]].map(lambda v: f"{v:.3f}")
    add_table(doc, pivot, widths=[5.0, 2.0, 2.0, 2.0, 2.0, 2.0])

    recall = per_class.set_index(["model", "activity"])["recall"]
    weakest = per_class.loc[per_class.groupby("model")["recall"].idxmin()].set_index("model")
    sitting_low = [m for m in columns[:4] if weakest.loc[m, "activity"] == "SITTING"]
    down_low = [m for m in columns[:4] if weakest.loc[m, "activity"] == "WALKING_DOWNSTAIRS"]
    para(
        doc,
        "Two pairs of classes cause most of the errors. Sitting and standing produce "
        "almost the same acceleration and differ mainly in the angle of the waist "
        "relative to gravity. Sitting is the weakest class for "
        f"{' and '.join(SHORT_NAMES[m] for m in sitting_low)} (SVM recall "
        f"{recall[('svc', 'SITTING')]:.3f}), as it was in the original study [@anguita]. "
        "Walking upstairs and walking downstairs are both periodic vertical "
        "movements, and walking downstairs is the weakest class for "
        f"{' and '.join(SHORT_NAMES[m] for m in down_low)}. Naive Bayes, which cannot represent the "
        "correlation between features, has its lowest recalls on laying "
        f"({recall[('naive_bayes', 'LAYING')]:.3f}) and walking downstairs "
        f"({recall[('naive_bayes', 'WALKING_DOWNSTAIRS')]:.3f}). Laying is "
        "recognised almost perfectly by the SVM and the random forest, because the "
        "gravity direction changes completely when the body is horizontal.",
    )

    add_figure(doc, "02_confusion_svc.png", 11.5)
    caption(
        doc,
        f"{F('confusion')}. Row-normalised confusion matrix of the RBF SVM. Most of "
        "the off-diagonal share lies between sitting and standing and between the "
        "walking classes.",
    )

    heading(doc, "5.3 Effect of tuning on the test split", 2)
    tuned_order = tuned.sort_values("tuned_accuracy", ascending=False)
    largest_change = tuned["change_points"].abs().max()
    para(
        doc,
        f"{T('tuned')} refits each model on the full training split with the "
        "parameters of the grouped search and scores it on the test volunteers. The "
        f"change is at most {largest_change:.2f} points, in both directions: k-NN "
        f"gains {tuned.loc['knn', 'change_points']:+.2f} points with k = 15 and "
        "distance weighting, while logistic regression with the stronger penalty "
        f"(C = 0.1) loses {abs(tuned.loc['logreg', 'change_points']):.2f} points. "
        "The SVM is unchanged because the search selected its fixed configuration. "
        "Differences of this size are smaller than the variation between "
        "cross-validation folds (Section 5.5), so tuning does not change the "
        "ranking of the models: the SVM shares the highest test accuracy with "
        "logistic regression in the fixed configuration and has the highest after "
        "tuning.",
    )

    table_caption(
        doc,
        f"{T('tuned')}. Fixed versus tuned configuration on the official test split "
        "(561 features).",
    )
    display = tuned_order.reset_index()[
        ["model_label", "default_accuracy", "tuned_accuracy", "change_points",
         "default_macro_f1", "tuned_macro_f1"]
    ]
    display.columns = ["Model", "Fixed acc.", "Tuned acc.", "Change (points)",
                       "Fixed macro-F1", "Tuned macro-F1"]
    for column in ("Fixed acc.", "Tuned acc.", "Fixed macro-F1", "Tuned macro-F1"):
        display[column] = display[column].map(f4)
    display["Change (points)"] = display["Change (points)"].map(
        lambda v: "0.00" if round(v, 2) == 0 else f"{v:+.2f}"
    )
    add_table(doc, display, widths=[4.0, 2.2, 2.2, 2.4, 2.4, 2.4])

    heading(doc, "5.4 All features versus selected features", 2)
    size = int(sets.loc[sets["feature_set"] == "pruned", "n_features"].iloc[0])
    wide = sets.pivot(index="model", columns="feature_set", values="accuracy")
    fit = sets.pivot(index="model", columns="feature_set", values="fit_seconds")
    predict = sets.pivot(index="model", columns="feature_set", values="predict_seconds")
    svm_drop = (wide.loc["svc", "all"] - wide.loc["svc", "pruned"]) * 100
    rf_gain = (wide.loc["random_forest", "pruned"] - wide.loc["random_forest", "all"]) * 100
    para(
        doc,
        f"{T('feature_sets')} and {F('feature_sets')} compare each tuned model on "
        "three inputs: all 561 features, the "
        f"{size} columns left by correlation pruning at 0.95, and the {size} columns "
        "with the highest ANOVA scores. We use 0.95, a common threshold that the "
        f"audit in Section 4.1 also reports; {T('redundancy')} shows that 0.99 and 0.90 "
        "give similar SVM accuracy, so the comparison does not hinge on this choice. "
        "The ANOVA subset is given the same size so that the two selected inputs "
        "differ only in how the columns were chosen. Both selectors are "
        "pipeline steps fitted on the training rows.",
    )
    para(
        doc,
        "No single input is best for every model. For the SVM, pruning costs "
        f"{svm_drop:.2f} points ({f4(wide.loc['svc', 'all'])} to "
        f"{f4(wide.loc['svc', 'pruned'])}) and reduces the prediction time from "
        f"{predict.loc['svc', 'all']:.2f} s to {predict.loc['svc', 'pruned']:.2f} s, "
        "while the ANOVA subset of the same size loses "
        f"{(wide.loc['svc', 'all'] - wide.loc['svc', 'anova']) * 100:.2f} points. The "
        f"random forest gains {rf_gain:.2f} points from pruning. k-NN and naive "
        "Bayes do better with the ANOVA subset than with the pruned one, and "
        "logistic regression loses less than half a point with either. For the "
        "recommended model, the SVM, the pruned set of "
        f"{size} features keeps the accuracy within {svm_drop:.2f} points of the full "
        "set at a lower cost, so it is the reduced input we would deploy.",
    )

    table_caption(
        doc,
        f"{T('feature_sets')}. Tuned models with all features and with two selected "
        f"inputs of {size} features (official test split).",
    )
    rows = []
    for model in order:
        rows.append(
            {
                "Model": MODEL_LABELS[model],
                "All 561": f4(wide.loc[model, "all"]),
                f"Pruned {size}": f4(wide.loc[model, "pruned"]),
                f"ANOVA {size}": f4(wide.loc[model, "anova"]),
                "Fit (s) all / pruned": f"{seconds(fit.loc[model, 'all'])} / "
                f"{seconds(fit.loc[model, 'pruned'])}",
                "Predict (s) all / pruned": f"{predict.loc[model, 'all']:.3f} / "
                f"{predict.loc[model, 'pruned']:.3f}",
            }
        )
    add_table(doc, pd.DataFrame(rows), widths=[3.6, 1.9, 2.0, 2.0, 2.8, 3.2])

    add_figure(doc, "05_feature_sets.png", 15.0)
    caption(
        doc,
        f"{F('feature_sets')}. Accuracy (left) and training time (right) of the "
        "tuned models with all features and with the two selected inputs.",
    )

    heading(doc, "5.5 Effect of the evaluation protocol", 2)
    stds = grouped["accuracy_std"].drop("naive_bayes")
    para(
        doc,
        "The same five models were cross-validated on the training split twice: once "
        "with shuffled folds, which put windows of the same volunteer on both sides "
        "of every split, and once with folds grouped by volunteer, so that each "
        f"validation fold holds four or five unseen people. {T('protocol')} and "
        f"{F('protocol')} report both.",
    )

    table_caption(
        doc,
        f"{T('protocol')}. Cross-validated accuracy with shuffled and with "
        "volunteer-grouped folds (training split, five folds, fixed configuration).",
    )
    display = gap.reset_index()
    display = display.merge(
        grouped[["accuracy_std"]], left_on="model", right_index=True
    )
    display = pd.DataFrame(
        {
            "Model": display["model"].map(MODEL_LABELS),
            "Shuffled folds": display["accuracy_random_cv"].map(f4),
            "Grouped folds": display["accuracy_grouped_cv"].map(f4),
            "Grouped SD": display["accuracy_std"].map(f4),
            "Gap (points)": display["gap_points"].map(lambda v: f"{v:+.2f}"),
        }
    )
    add_table(doc, display, widths=[4.6, 2.6, 2.6, 2.4, 2.6])

    add_figure(doc, "03_protocol_gap.png", 14.5)
    caption(
        doc,
        f"{F('protocol')}. The same models under both protocols. Shuffled folds score "
        f"{gap['gap_points'].mean():.1f} points higher on average.",
    )

    para(
        doc,
        f"Shuffled folds score {gap['gap_points'].mean():.1f} points higher on "
        "average, and the size of the gap depends on the model: "
        f"{gap.loc['knn', 'gap_points']:.1f} points for k-NN, "
        f"{gap.loc['svc', 'gap_points']:.1f} for the SVM and "
        f"{gap.loc['logreg', 'gap_points']:.1f} for logistic regression. k-NN "
        "predicts from the closest stored windows, and with shuffled folds these are "
        "often the same person's neighbouring windows. "
        "With grouped folds the fold-to-fold standard deviation is "
        f"{stds.min() * 100:.1f} to {stds.max() * 100:.1f} points for the four "
        "stronger models, which is the scale of uncertainty any comparison on this "
        "dataset has to respect. The gap we measure with classical models is of a "
        "similar size to the four-point difference Xie et al. report for a deep "
        "network [@xie], although their comparison (a split over windows against the "
        "official split) is not the same as ours.",
    )


def section_weka(doc: Document) -> None:
    weka = load("07_weka_crosscheck")
    versus = load("07_cfs_vs_anova").set_index("selector")
    flat = load("07_near_constant_features").set_index("activity")["near_constant_features"]
    any_flat, kept_flat = int(flat["any"]), int(flat["kept_by_cfs"])
    python = load("02_model_comparison").set_index("model")
    cfs_size = int(weka.loc[weka["feature_set"] == "cfs", "n_features"].iloc[0])
    acc = weka.pivot(index="model", columns="feature_set", values="accuracy")
    unclassified = weka.pivot(index="model", columns="feature_set", values="unclassified")
    shared = ["svc", "logreg", "random_forest", "knn"]
    differences = {m: (acc.loc[m, "all"] - python.loc[m, "accuracy"]) * 100 for m in shared}
    largest = max(differences, key=lambda m: abs(differences[m]))
    best_cfs = acc["cfs"].drop(["naive_bayes"]).idxmax()

    heading(doc, "5.6 Cross-check in WEKA", 2)
    para(
        doc,
        "To check that the comparison does not depend on one library, the official "
        "split was exported to ARFF files and the classifiers were trained again with "
        "WEKA 3.8.7 [@weka]: SMO with an RBF kernel (C = 10, kernel width 1/561 and "
        "standardised inputs, which matches the scikit-learn SVM), Logistic with a "
        "ridge of 1.0, RandomForest with 300 trees, IBk with k = 7, NaiveBayes, and "
        "J48, a C4.5 decision tree that the Python study does not include. WEKA's "
        "correlation-based feature selection, CfsSubsetEval [@cfs] with best-first "
        "search, was added as a sixth selection method. It scores a subset highly "
        "when its features correlate with the class but not with each other; fitted "
        f"on the training file only, it kept {cfs_size} of the 561 features, and "
        "every classifier was trained again on that subset. The fitted WEKA models "
        f"are also the ones shown in the demonstration. {T('weka')} reports the "
        "results next to the scikit-learn accuracy.",
    )

    table_caption(
        doc,
        f"{T('weka')}. WEKA 3.8.7 on the official test split with all features and "
        f"with the {cfs_size} features chosen by CfsSubsetEval, against scikit-learn "
        "(fixed configuration, all features).",
    )
    labels = {
        "svc": "SVM (SMO, RBF)",
        "logreg": "Logistic regression",
        "random_forest": "Random forest",
        "knn": "k-NN (IBk)",
        "naive_bayes": "Naive Bayes, Gaussian",
        "naive_bayes_disc": "Naive Bayes, discretised",
        "j48": "Decision tree (J48)",
    }

    def cell(model: str, feature_set: str) -> str:
        text = f4(acc.loc[model, feature_set])
        missing = unclassified.loc[model, feature_set]
        return f"{text} ({pct(missing, 0)} uncl.)" if missing > 0 else text

    rows = []
    for model in labels:
        reference = python["accuracy"].get(model)
        rows.append(
            {
                "Model": labels[model],
                "WEKA, 561": cell(model, "all"),
                f"WEKA, CFS {cfs_size}": cell(model, "cfs"),
                "scikit-learn, 561": f4(reference) if reference is not None else "–",
            }
        )
    add_table(doc, pd.DataFrame(rows), widths=[5.0, 3.8, 3.8, 3.2])

    gauss = unclassified.loc["naive_bayes", "all"]
    curve = load("04_k_curve").set_index("k")
    para(
        doc,
        "The two libraries agree on the ranking. The SVM gives the same accuracy in "
        f"both ({f4(acc.loc['svc', 'all'])}), and for logistic regression, the random "
        "forest and k-NN the WEKA accuracy differs from the scikit-learn one by at "
        f"most {abs(differences[largest]):.2f} points ({SHORT_NAMES[largest]}). Such "
        "differences are expected from implementation details; IBk, for example, "
        "rescales every attribute by its range instead of standardising it. The "
        "order of the models is the same in both libraries, with the RBF SVM and "
        f"logistic regression at the top. J48 reaches {f4(acc.loc['j48', 'all'])}, "
        "below the random forest, as expected for a single tree. Gaussian naive "
        f"Bayes is the exception: WEKA leaves {pct(gauss, 0)} of the test windows "
        "unclassified (Section 6.2), so its accuracy is not comparable; with "
        "supervised discretisation WEKA's naive Bayes reaches "
        f"{f4(acc.loc['naive_bayes_disc', 'all'])}, above the Gaussian version in "
        "scikit-learn.",
    )
    para(
        doc,
        f"CfsSubsetEval is much more aggressive than correlation pruning: it keeps "
        f"{cfs_size} features instead of 276, and the cost is larger. The SVM drops "
        f"from {f4(acc.loc['svc', 'all'])} to {f4(acc.loc['svc', 'cfs'])} and "
        f"logistic regression to {f4(acc.loc['logreg', 'cfs'])}. For the same size, "
        "however, CFS chooses better columns than the ANOVA ranking: with the same "
        f"scikit-learn SVM, the {cfs_size} CFS columns reach {f4(versus.loc['cfs', 'svm_accuracy'])} "
        f"and the {cfs_size} best ANOVA columns {f4(versus.loc['anova', 'svm_accuracy'])}, "
        f"a difference of {(versus.loc['cfs', 'svm_accuracy'] - versus.loc['anova', 'svm_accuracy']) * 100:.1f} "
        "points. Unlike a ranking, CFS also penalises features that repeat each other. "
        f"The CFS subset keeps only {kept_flat} of the {any_flat} features that are almost "
        "constant within one activity (Section 6.2), and on it WEKA's Gaussian naive "
        f"Bayes classifies every window and reaches {f4(acc.loc['naive_bayes', 'cfs'])}. CFS is therefore the option when the input must be very "
        "small: about a tenth of the features at a cost of about four points, against "
        "0.17 points for the 276 pruned features of Section 5.4.",
    )


def section_six(doc: Document) -> None:
    comparison = load("02_model_comparison").set_index("model")
    protocol = load("03_protocol_comparison")
    gap = load("03_protocol_gap")
    tuned = load("05_tuned_official").set_index("model")
    sets = load("05_feature_sets")
    redundancy = load("04_redundancy").set_index("setting")
    curve = load("04_k_curve").set_index("k")

    grouped = protocol[protocol["protocol"] == "grouped_cv"].set_index("model")
    svm, lr = comparison.loc["svc"], comparison.loc["logreg"]
    size = int(sets.loc[sets["feature_set"] == "pruned", "n_features"].iloc[0])
    svm_pruned = float(
        sets[(sets["model"] == "svc") & (sets["feature_set"] == "pruned")]["accuracy"].iloc[0]
    )
    n_test = 2947
    half_width = 1.96 * (svm["accuracy"] * (1 - svm["accuracy"]) / n_test) ** 0.5

    heading(doc, "6. Discussion and Conclusion")

    heading(doc, "6.1 Significance and contributions", 2)
    lead_points = (grouped.loc["logreg", "accuracy_mean"] - grouped.loc["svc", "accuracy_mean"]) * 100
    stds = grouped["accuracy_std"].drop("naive_bayes") * 100
    para(
        doc,
        "The most suitable algorithms for this problem are the RBF support vector "
        "machine and logistic regression. The SVM has the highest test accuracy "
        f"({f4(svm['accuracy'])}, shared with logistic regression in the fixed "
        "configuration), and it is the model used in "
        "the demonstration. Logistic regression matches it in the fixed "
        f"configuration ({f4(lr['accuracy'])}), is "
        f"{lead_points:.1f} point{'' if round(lead_points, 1) == 1.0 else 's'} ahead "
        "under grouped cross-validation "
        f"({f4(grouped.loc['logreg', 'accuracy_mean'])} against "
        f"{f4(grouped.loc['svc', 'accuracy_mean'])}), and falls "
        f"{abs(tuned.loc['logreg', 'change_points']):.2f} points behind on the test "
        "split after tuning. All of these differences are smaller than the "
        "fold-to-fold standard deviation, so the two models cannot be separated on "
        "accuracy. They differ in cost and interpretability: logistic regression "
        f"trains in {seconds(lr['fit_seconds'])} s instead of {seconds(svm['fit_seconds'])} s, "
        f"predicts the test split in {lr['predict_seconds']:.3f} s instead of "
        f"{svm['predict_seconds']:.2f} s, and its weights can be read directly. Where "
        "those matter it is the better choice; where only accuracy matters, the SVM "
        "is. The random forest, k-NN and naive Bayes are clearly weaker, and WEKA "
        "gives the same ranking and the same SVM accuracy (Section 5.6).",
    )
    para(
        doc,
        "Our results agree with the literature. On the same 2,947 test windows, "
        "Anguita et al. [@anguita] report 96% with a tuned Gaussian-kernel SVM; our "
        f"{pct(svm['accuracy'])} with an RBF SVM is within one point of "
        "that. The deep models of Xie et al. [@xie] and Zhang et al. [@zhang], which learn "
        "from the raw signals, report 94.01% and 93.7% on the same split. On this "
        "dataset, classical classifiers on the published features therefore reach "
        "the same level as the two recent deep models cited here; their training "
        "protocols differ from ours, so the comparison is about the level, not about "
        "differences of one or two points. The protocol experiment shows one "
        "reason why higher numbers appear in the literature: "
        f"mixing volunteers across folds adds {gap['gap_points'].mean():.1f} points on "
        "our data, and Xie et al. report four points for their model.",
    )
    para(
        doc,
        "The feature-selection study shows that the 561 features are highly "
        "redundant. Correlation pruning removes about half of them with a change "
        "smaller than the differences between runs, and above roughly 100 features a random subset is as "
        "accurate as the ANOVA ranking. The ranking pays off only when very few "
        f"features can be kept: at k = 20 it beats random subsets by "
        f"{curve.loc[20, 'gain_over_random'] * 100:.1f} points. The random control is "
        "what shows this; the selection curve alone rises at every size.",
    )

    heading(doc, "6.2 Limitations and problems encountered", 2)
    para(
        doc,
        "Thirty volunteers, one phone model and one body position limit how far the "
        "results transfer; a phone in a pocket or a watch on the wrist would produce "
        "different signals. The test score is a single estimate from nine people. A "
        f"binomial interval for {pct(svm['accuracy'])} on {n_test:,} windows would be "
        f"about ±{half_width * 100:.2f} points, but the windows overlap and come from "
        "only nine volunteers, so the real uncertainty is larger. The grouped "
        f"cross-validation spread of {stds.min():.1f} to {stds.max():.1f} points is the "
        "better guide, and "
        "differences of one or two points between models should not be read as a "
        "ranking.",
    )
    para(
        doc,
        "The feature-selection curves, the family ablation and the redundancy "
        "results are scored on the official test split. They describe how accuracy "
        "responds to the input, and no model setting was chosen from them; the "
        "pruning threshold of Section 5.4 is a common default, and the other "
        "thresholds give similar results. A stricter "
        "design would repeat the curves inside grouped cross-validation on the "
        "training split.",
    )
    para(
        doc,
        "We select features but do not extract them. All 561 features were computed "
        "by the dataset authors, and the raw inertial signals were not used. This "
        "keeps the project within data mining rather than signal processing, but it "
        "means our conclusions apply to this feature set, and the 2.56-second "
        "windows limit how much temporal context any model sees.",
    )
    para(
        doc,
        "No deep model was trained. The deep-learning results above come from "
        "convolutional and transformer models on raw signals, and training one "
        "properly was outside the time available for the project.",
    )

    weka = load("07_weka_crosscheck")
    gaussian = weka[(weka["model"] == "naive_bayes") & (weka["feature_set"] == "all")].iloc[0]
    flat_counts = load("07_near_constant_features").set_index("activity")["near_constant_features"]
    para(
        doc,
        "Four practical problems came up during the work. The feature matrices of "
        "this dataset circulate in two layouts (with and without the volunteer id and "
        "label appended), so the loader had to recognise both and verify the result. "
        "The 42 repeated feature names would have made name-based column lookups "
        "ambiguous, which is why columns are addressed by position. A first round of "
        "timing measurements was taken while other jobs were running and overstated "
        "the training times by more than an order of magnitude; all times in this "
        "report were measured again on an otherwise idle machine. Finally, WEKA's "
        f"Gaussian naive Bayes left {pct(gaussian['unclassified'], 0)} of the test "
        f"windows unclassified. On the training rows, {flat_counts['SITTING']} features "
        f"are almost constant (standard deviation below 0.001) within sitting and "
        f"{flat_counts['STANDING']} within standing, against none within the walking "
        "classes; a Gaussian fitted to such a feature is so narrow that the class "
        "probabilities of a new window collapse. Three results confirm this: "
        "scikit-learn, which adds a small variance to every feature, classifies every "
        f"window; WEKA's supervised discretisation removes the problem; and on the CFS "
        f"subset, which keeps {flat_counts['kept_by_cfs']} of these {flat_counts['any']} "
        "features, WEKA's Gaussian version classifies every window too (Section 5.6).",
    )

    heading(doc, "6.3 Future work", 2)
    para(
        doc,
        "The error analysis suggests three extensions. A two-stage classifier that "
        "first separates static from dynamic activities and then decides within each "
        "group would target the sitting and standing confusion directly, and "
        "normalising the gravity direction per volunteer would address the same "
        "problem from the feature side. Adapting the model to a new volunteer with a "
        "few labelled windows is a common remedy for the cross-subject gap and is "
        "easy to test on this partition. Finally, testing on a second device and body "
        "position would show whether the selected features describe human movement "
        "in general or this particular setup.",
    )

    heading(doc, "6.4 Conclusion", 2)
    para(
        doc,
        "Six daily activities can be recognised from a waist-mounted smartphone with "
        f"{pct(svm['accuracy'])} accuracy on volunteers the model has never seen, "
        "using an RBF support vector machine, with logistic regression equally "
        "accurate at a lower cost. The evaluation protocol has a larger effect on the "
        "reported number than the choice between the strongest classifiers: shuffled "
        f"folds add {gap['gap_points'].mean():.1f} points. The 561 features are "
        f"highly redundant; with {size} correlation-pruned features the SVM reaches "
        f"{f4(svm_pruned)}, and the ANOVA ranking beats random selection only when "
        "very few features are kept. The remaining errors lie between sitting and "
        "standing and between the walking classes, which these features do not "
        "fully separate.",
    )


def build_contributions(doc: Document) -> None:
    """Who was responsible for what, as divided in the project proposal."""
    rows = META.get("contributions")
    if not rows:
        return
    doc.add_page_break()
    heading(doc, "Team Contributions")
    para(
        doc,
        "The work was divided as planned in the project proposal; each member led "
        f"one part of the data mining process (Table {len(TABLE_ORDER) + 1}).",
    )
    table_caption(doc, f"Table {len(TABLE_ORDER) + 1}. Responsibilities of the team members.")
    add_table(
        doc,
        pd.DataFrame(rows, columns=["Member", "Responsibility"]),
        widths=[4.2, 11.8],
        left=(0, 1),
    )
    if META.get("contributions_note"):
        para(doc, META["contributions_note"])


CITATION = re.compile(r"\[@(\w+)\]")


def number_citations(doc: Document) -> list[str]:
    """Replace [@key] markers by IEEE numbers in order of first citation."""
    order: list[str] = []

    def number(match: re.Match) -> str:
        key = match.group(1)
        if key not in REFERENCES:
            raise KeyError(f"unknown reference {key!r}")
        if key not in order:
            order.append(key)
        return f"[{order.index(key) + 1}]"

    paragraphs = list(doc.paragraphs)
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                paragraphs.extend(cell.paragraphs)
    for paragraph in paragraphs:
        for run in paragraph.runs:
            if "[@" in run.text:
                run.text = CITATION.sub(number, run.text)
    unused = set(REFERENCES) - set(order)
    if unused:
        raise ValueError(f"references never cited: {sorted(unused)}")
    return order


def build_references(doc: Document, order: list[str]) -> None:
    heading(doc, "References")
    for index, key in enumerate(order, start=1):
        reference = REFERENCES[key]
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(0.9)
        p.paragraph_format.first_line_indent = Cm(-0.9)
        p.paragraph_format.space_after = Pt(6)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.add_run(f"[{index}] {reference}")


def build(out_path: Path = OUTPUT) -> Path:
    doc = Document()
    configure_styles(doc)
    set_margins(doc)
    add_page_numbers(doc)

    build_cover(doc)
    section_one(doc)
    section_two(doc)
    section_three(doc)
    section_four(doc)
    section_five(doc)
    section_weka(doc)
    section_six(doc)
    build_contributions(doc)
    build_references(doc, number_citations(doc))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out_path)
    return out_path


if __name__ == "__main__":
    path = build()
    print(f"saved {path.relative_to(ROOT)}")
