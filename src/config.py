"""Project-wide constants: paths, dataset identity and experiment settings."""

from pathlib import Path

SEED = 42

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
# The archive unpacks into a single folder with this exact name.
DATASET_DIR = RAW_DIR / "UCI HAR Dataset"
RESULTS_DIR = ROOT / "results"
TABLE_DIR = RESULTS_DIR / "tables"
FIGURE_DIR = RESULTS_DIR / "figures"
MODEL_DIR = RESULTS_DIR / "models"
CACHE_DIR = RESULTS_DIR / "cache"

DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/240/"
    "human+activity+recognition+using+smartphones.zip"
)
DATASET_DOI = "10.24432/C54S4K"
DATASET_NAME = "UCI HAR Dataset"

# Label codes are 1..6 in y_train.txt / y_test.txt.
ACTIVITIES = [
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
    "SITTING",
    "STANDING",
    "LAYING",
]

# The feature matrices hold 561 descriptors; some mirrors append the subject id
# and the label as two extra columns, which the loader strips.
N_FEATURES = 561
N_COLUMNS_SHIPPED = 563

# Evaluation protocol used for headline numbers.
CV_FOLDS = 5
K_VALUES = [20, 50, 100, 200, 400, 561]
RANDOM_K_REPEATS = 10

FEATURE_FAMILIES = {
    "time_domain": r"^t",
    "frequency_domain": r"^f",
    "accelerometer": r"Acc",
    "gyroscope": r"Gyro",
    "gravity": r"Gravity",
    "jerk": r"Jerk",
    "magnitude": r"Mag",
    "angle": r"^angle",
}
