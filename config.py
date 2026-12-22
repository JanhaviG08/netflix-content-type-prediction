"""Central configuration for the Netflix Content Type Prediction project.

Everything that other modules might want to change (paths, random seed,
feature groups, experiment definitions) lives here, so there are no
"magic values" scattered around the code base.
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------
# Paths (always relative to this file, never absolute)
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Optional override through an environment variable (see .env.example).
RAW_DATA_PATH = Path(os.environ.get("NETFLIX_DATA_PATH", DATA_DIR / "Dataset.csv"))
CLEAN_DATA_PATH = PROCESSED_DIR / "netflix_clean.csv"

# --------------------------------------------------------------------------
# Reproducibility / evaluation settings
# --------------------------------------------------------------------------
RANDOM_STATE = int(os.environ.get("NETFLIX_RANDOM_STATE", 42))
TEST_SIZE = 0.20
CV_FOLDS = 5
# The metric used to pick the "best" model. It is computed with
# cross-validation on the TRAINING data only, so the test set is never used
# to choose a model.
SELECTION_METRIC = "f1_macro"
SELECTION_METRIC_LABEL = "cross-validated macro F1-score (training data only)"

# --------------------------------------------------------------------------
# Dataset definition
# --------------------------------------------------------------------------
TARGET_COL = "type"
CLASS_NAMES = ["Movie", "TV Show"]              # index 0 / 1
CLASS_LABELS = {"Movie": 0, "TV Show": 1}       # "TV Show" is the positive class
ID_COL = "show_id"
TITLE_COL = "title"
RAW_COLUMNS = [
    "show_id", "type", "title", "director", "country",
    "date_added", "release_year", "rating", "duration", "listed_in",
]
# Raw input columns the model needs (used by the prediction code too).
MODEL_INPUT_COLUMNS = [
    "director", "country", "release_year", "rating",
    "listed_in", "date_added", "duration",
]

# Text values that mean "no information" and must become real missing values.
PLACEHOLDERS = {
    "", "not given", "unknown", "n/a", "na", "nan", "none", "null",
    "-", "--", "not available", "unavailable",
}
MIN_VALID_YEAR = 1900
MAX_VALID_YEAR = 2100

# --------------------------------------------------------------------------
# Engineered feature groups (created in preprocessing.engineer_features)
# --------------------------------------------------------------------------
CATEGORICAL_FEATURES = ["director_primary", "country_primary", "rating"]
NUMERIC_FEATURES = [
    "director_count", "has_director", "country_count",
    "release_year", "year_added", "month_added", "added_lag_years",
]
GENRE_FEATURES = ["listed_in"]                  # multi-label text (comma separated)
DURATION_FEATURES = ["duration_minutes", "duration_seasons"]

# Rare categories are grouped into one "infrequent" bucket. This limits
# overfitting to names that appear only once or twice (e.g. obscure directors).
MIN_CATEGORY_FREQUENCY = 10

# Columns that must NEVER be used as model inputs.
FORBIDDEN_FEATURES = ["type", "show_id", "title"]

# --------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------
_BASE = CATEGORICAL_FEATURES + NUMERIC_FEATURES

EXPERIMENTS = {
    "A": {
        "name": "Model A - metadata WITHOUT duration",
        "short": "A: no duration",
        "features": _BASE + GENRE_FEATURES,
        "description": (
            "Uses director, country, release year, rating, date added and genres, "
            "but NOT duration. Caution: in this dataset the genre labels contain "
            "words such as 'TV Shows' / 'Movies' and no genre appears in both "
            "classes, so genre is itself a strong proxy for the target."
        ),
    },
    "B": {
        "name": "Model B - metadata WITH duration",
        "short": "B: with duration",
        "features": _BASE + GENRE_FEATURES + DURATION_FEATURES,
        "description": (
            "Same as Model A plus duration ('90 min' vs '2 Seasons'). Duration is "
            "an almost perfect proxy for the target, so this task becomes trivial."
        ),
    },
    "C": {
        "name": "Model C - strict metadata (no duration, no genre)",
        "short": "C: strict (no duration, no genre)",
        "features": _BASE,
        "description": (
            "Extra experiment: removes BOTH leakage-prone proxies (duration and "
            "genre). This is the most honest estimate of how well plain "
            "descriptive metadata can predict the content type."
        ),
    },
}
EXPERIMENT_ORDER = ["A", "B", "C"]
# Experiment whose best model is also copied to models/best_model.joblib.
DEFAULT_EXPERIMENT = "A"

# Simpler models win ties when the selection metric is equal.
MODEL_SIMPLICITY_ORDER = [
    "Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting",
]
ALL_MODEL_NAMES = ["Dummy (baseline)"] + MODEL_SIMPLICITY_ORDER


def get_feature_columns(experiment_id: str) -> list[str]:
    """Return the list of engineered feature columns used by an experiment."""
    if experiment_id not in EXPERIMENTS:
        raise KeyError(f"Unknown experiment '{experiment_id}'. Choose from {list(EXPERIMENTS)}")
    return list(EXPERIMENTS[experiment_id]["features"])


def model_path(experiment_id: str) -> Path:
    """Path of the saved best model for an experiment."""
    return MODELS_DIR / f"best_model_{experiment_id}.joblib"


def results_path(experiment_id: str) -> Path:
    """Path of the saved JSON results for an experiment."""
    return REPORTS_DIR / f"results_{experiment_id}.json"
