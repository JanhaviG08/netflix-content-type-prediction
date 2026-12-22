"""Data loading, cleaning, feature engineering and the scikit-learn preprocessor.

Run this file directly to create the cleaned dataset and a preprocessing report:

    python preprocessing.py

Design rules followed here
--------------------------
* The original ``data/Dataset.csv`` is only READ, never modified.
* Placeholders such as "Not Given" become real missing values (NaN). Nothing
  is invented: missing values are either kept as "Unknown" (categories) or
  imputed with the TRAINING median (numbers) inside the sklearn Pipeline.
* Every step that LEARNS something from data (imputer medians, one-hot
  categories, scaler mean/std, genre vocabulary) lives inside the Pipeline so
  it is fitted on training data only.
"""
from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config

logger = logging.getLogger(__name__)

_DURATION_MIN_RE = re.compile(r"^\s*(\d+)\s*(?:min|mins|minute|minutes)\s*$", re.IGNORECASE)
_DURATION_SEASON_RE = re.compile(r"^\s*(\d+)\s*(?:season|seasons)\s*$", re.IGNORECASE)
_RATING_LOOKS_LIKE_DURATION = re.compile(r"^\d+\s*(?:min|mins|season|seasons)$", re.IGNORECASE)


class DataValidationError(ValueError):
    """Raised when the dataset is missing, malformed or unusable."""


# ==========================================================================
# 1. Loading
# ==========================================================================
def load_raw_data(path: str | Path | None = None) -> pd.DataFrame:
    """Load the original CSV exactly as stored (placeholders are kept).

    Only ``release_year`` is converted to a number. Raises ``FileNotFoundError``
    with a friendly message when the file is not where we expect it, and
    ``DataValidationError`` when required columns are missing.
    """
    csv_path = Path(path) if path is not None else config.RAW_DATA_PATH
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'. Copy Dataset.csv into the 'data' "
            "folder of the project (data/Dataset.csv)."
        )
    try:
        # dtype=str + keep_default_na=False keeps every cell exactly as written,
        # so *we* decide what counts as missing (see normalize_text_series).
        df = pd.read_csv(csv_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise DataValidationError(f"Could not read '{csv_path}' as a CSV file: {exc}") from exc

    df.columns = [str(c).strip() for c in df.columns]
    missing_cols = [c for c in config.RAW_COLUMNS if c not in df.columns]
    if missing_cols:
        raise DataValidationError(f"Dataset is missing required column(s): {missing_cols}")
    df = df[config.RAW_COLUMNS].copy()
    df["release_year"] = pd.to_numeric(df["release_year"], errors="coerce")
    return df


# ==========================================================================
# 2. Cleaning helpers
# ==========================================================================
def normalize_text_series(series: pd.Series) -> pd.Series:
    """Trim/collapse whitespace and convert placeholder strings to NaN."""
    def _clean(value):
        if not isinstance(value, str):
            return value
        value = re.sub(r"\s+", " ", value).strip()
        return np.nan if value.lower() in config.PLACEHOLDERS else value

    return series.astype(object).map(_clean).astype(object)


def _split_values(value) -> list[str]:
    """Split 'A, B,  C' into ['A', 'B', 'C'] (drops empties and duplicates)."""
    if not isinstance(value, str):
        return []
    seen: list[str] = []
    for part in value.split(","):
        part = part.strip()
        if part and part not in seen:
            seen.append(part)
    return seen


def _join_values(value) -> object:
    values = _split_values(value)
    return ", ".join(values) if values else np.nan


def split_genres(text) -> list[str]:
    """Tokenizer for the genre column: 'Dramas, Comedies' -> ['dramas', 'comedies'].

    Defined at module level (not as a lambda) so a saved model can be reloaded.
    """
    return [g.lower() for g in _split_values(text)]


def validate_target(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Keep only rows whose ``type`` is 'Movie' or 'TV Show' (case-insensitive).

    Returns the filtered frame (with canonical spelling) and a small report of
    what was removed so the removal is documented, never silent.
    """
    if config.TARGET_COL not in df.columns:
        raise DataValidationError(f"Target column '{config.TARGET_COL}' not found.")
    canonical = {"movie": "Movie", "tv show": "TV Show"}
    cleaned = df[config.TARGET_COL].astype(object).map(
        lambda v: re.sub(r"\s+", " ", v).strip().lower() if isinstance(v, str) else v
    )
    mapped = cleaned.map(canonical)
    invalid_mask = mapped.isna()
    removed_values = (
        df.loc[invalid_mask, config.TARGET_COL].astype(object).fillna("<missing>").value_counts().to_dict()
    )
    out = df.loc[~invalid_mask].copy()
    out[config.TARGET_COL] = mapped[~invalid_mask]
    if out.empty:
        raise DataValidationError("No rows with a valid target ('Movie' / 'TV Show') were found.")
    return out, {"removed_rows": int(invalid_mask.sum()), "removed_values": removed_values}


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize the raw text columns (used for training AND for prediction input)."""
    out = df.copy()
    for col in config.MODEL_INPUT_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
    for col in ["director", "country", "rating", "listed_in", "date_added", "duration"]:
        out[col] = normalize_text_series(out[col])
    if config.TITLE_COL in out.columns:
        out[config.TITLE_COL] = normalize_text_series(out[config.TITLE_COL])

    # Rating: upper-case, and treat values that are really durations ("74 min",
    # a known glitch in public Netflix data) as missing instead of a category.
    out["rating"] = out["rating"].map(lambda v: v.upper() if isinstance(v, str) else v)
    out["rating"] = out["rating"].map(
        lambda v: np.nan if isinstance(v, str) and _RATING_LOOKS_LIKE_DURATION.match(v) else v
    )
    # Multi-value fields: tidy comma separated lists.
    for col in ["director", "country", "listed_in"]:
        out[col] = out[col].map(_join_values).astype(object)

    year = pd.to_numeric(out["release_year"], errors="coerce")
    out["release_year"] = year.where((year >= config.MIN_VALID_YEAR) & (year <= config.MAX_VALID_YEAR))
    return out


def parse_duration(value) -> tuple[float, float]:
    """Return ``(minutes, seasons)``; one is NaN, or both NaN if unparseable."""
    if isinstance(value, str):
        m = _DURATION_MIN_RE.match(value)
        if m:
            return float(m.group(1)), np.nan
        s = _DURATION_SEASON_RE.match(value)
        if s:
            return np.nan, float(s.group(1))
    return np.nan, np.nan


def parse_dates(series: pd.Series) -> pd.Series:
    """Parse dates such as '9/25/2021' or '2021-09-25'; bad values become NaT."""
    return pd.to_datetime(series.astype(object), errors="coerce", format="mixed")


def _object_with_nan(series: pd.Series) -> pd.Series:
    return series.astype(object).where(series.notna(), np.nan)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn standardized raw columns into model features.

    The same function is used for the training data and for a single user
    request in the app, which guarantees training/prediction consistency.
    """
    df = df.reindex(columns=list(df.columns) + [c for c in config.MODEL_INPUT_COLUMNS if c not in df.columns])
    out = pd.DataFrame(index=df.index)

    directors = df["director"].map(_split_values)
    out["director_primary"] = _object_with_nan(directors.map(lambda l: l[0] if l else np.nan))
    out["director_count"] = directors.map(len).astype(float)
    out["has_director"] = (out["director_count"] > 0).astype(float)

    countries = df["country"].map(_split_values)
    out["country_primary"] = _object_with_nan(countries.map(lambda l: l[0] if l else np.nan))
    out["country_count"] = countries.map(len).astype(float)

    out["rating"] = _object_with_nan(df["rating"])

    out["release_year"] = pd.to_numeric(df["release_year"], errors="coerce").astype(float)
    added = parse_dates(df["date_added"])
    out["year_added"] = added.dt.year.astype(float)
    out["month_added"] = added.dt.month.astype(float)
    out["added_lag_years"] = out["year_added"] - out["release_year"]

    # Genres: comma separated text; empty string = "no genre information".
    out["listed_in"] = df["listed_in"].map(lambda v: v if isinstance(v, str) else "").astype(object)

    parsed = df["duration"].map(parse_duration)
    out["duration_minutes"] = parsed.map(lambda t: t[0]).astype(float)
    out["duration_seasons"] = parsed.map(lambda t: t[1]).astype(float)
    return out[config.CATEGORICAL_FEATURES + config.NUMERIC_FEATURES
               + config.GENRE_FEATURES + config.DURATION_FEATURES]


# ==========================================================================
# 3. Full dataset preparation
# ==========================================================================
def prepare_dataset(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, dict]:
    """Clean the raw frame and build features.

    Returns ``(X, y, clean_df, report)``:
      * X  - engineered feature table (all columns, before experiment selection)
      * y  - integer target (0 = Movie, 1 = TV Show)
      * clean_df - human readable cleaned table (for the app and processed CSV)
      * report - dictionary describing every cleaning step
    """
    report: dict = {"rows_raw": int(len(raw_df))}

    # Placeholder / missing statistics BEFORE cleaning (document, don't hide).
    placeholder_counts, missing_before = {}, {}
    for col in ["director", "country", "date_added", "rating", "duration", "listed_in"]:
        original = raw_df[col].astype(object)
        is_placeholder = original.map(
            lambda v: isinstance(v, str) and v.strip().lower() in config.PLACEHOLDERS
        )
        placeholder_counts[col] = int(is_placeholder.sum())
        missing_before[col] = int((is_placeholder | original.isna()).sum())
    report["placeholder_counts"] = placeholder_counts
    report["missing_before_cleaning"] = missing_before

    df, target_report = validate_target(raw_df)
    report["target_validation"] = target_report
    report["rows_after_target_validation"] = int(len(df))

    df = standardize_columns(df)

    # Duplicates: an exact duplicate = identical in every column except show_id.
    dup_cols = [c for c in df.columns if c != config.ID_COL]
    n_dup = int(df.duplicated(subset=dup_cols).sum())
    df = df.drop_duplicates(subset=dup_cols, keep="first").reset_index(drop=True)
    report["exact_duplicates_removed"] = n_dup
    report["duplicate_show_ids"] = int(df[config.ID_COL].duplicated().sum())
    same_title = df.groupby([config.TITLE_COL, "release_year"], dropna=True)[config.TARGET_COL].nunique()
    report["conflicting_title_year_pairs"] = int((same_title > 1).sum())
    report["rows_final"] = int(len(df))

    X = engineer_features(df)
    y = df[config.TARGET_COL].map(config.CLASS_LABELS).astype(int)

    clean_df = df.join(X.drop(columns=["release_year", "rating", "listed_in"]))
    clean_df["target_encoded"] = y

    report["missing_after_cleaning"] = {
        col: int(df[col].isna().sum()) for col in
        ["director", "country", "date_added", "rating", "duration", "listed_in", "release_year"]
    }
    report["unparseable_dates"] = int(
        (df["date_added"].notna() & X["year_added"].isna()).sum()
    )
    report["unparseable_durations"] = int(
        (df["duration"].notna() & X["duration_minutes"].isna() & X["duration_seasons"].isna()).sum()
    )
    report["class_distribution"] = {
        name: int((df[config.TARGET_COL] == name).sum()) for name in config.CLASS_NAMES
    }
    report["cardinality"] = {
        col: {"unique": int(df[col].nunique()), "unique_ratio": round(df[col].nunique() / len(df), 4)}
        for col in ["title", "director", "country", "rating", "listed_in"]
    }
    report["excluded_columns"] = {
        "show_id": "Row identifier - carries no information about content type.",
        "title": "Almost every title is unique (high cardinality): the model could only memorize it.",
        "type": "This is the target.",
        "date_added / director / country": "Used only through derived, low-cardinality features.",
    }
    report["feature_columns"] = list(X.columns)
    return X, y, clean_df, report


def make_split(X: pd.DataFrame, y: pd.Series, test_size: float | None = None,
               random_state: int | None = None):
    """Stratified train/test split with a fixed seed (same split for every model)."""
    return train_test_split(
        X, y,
        test_size=config.TEST_SIZE if test_size is None else test_size,
        random_state=config.RANDOM_STATE if random_state is None else random_state,
        stratify=y,
    )


# ==========================================================================
# 4. The scikit-learn preprocessor
# ==========================================================================
def build_preprocessor(feature_columns: list[str]) -> ColumnTransformer:
    """Create an UNFITTED ColumnTransformer for the given feature columns.

    * categorical -> impute "Unknown" -> one-hot (rare + unseen -> "infrequent" bucket)
    * numeric     -> median impute (+ missing flag) -> StandardScaler
    * genres      -> multi-hot bag of genres (CountVectorizer, binary)
    """
    cats = [c for c in config.CATEGORICAL_FEATURES if c in feature_columns]
    nums = [c for c in config.NUMERIC_FEATURES + config.DURATION_FEATURES if c in feature_columns]
    genre = [c for c in config.GENRE_FEATURES if c in feature_columns]
    if not (cats or nums or genre):
        raise ValueError("No usable feature columns were provided.")

    transformers = []
    if cats:
        transformers.append((
            "categorical",
            Pipeline([
                ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
                ("onehot", OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=config.MIN_CATEGORY_FREQUENCY,
                    sparse_output=True,
                )),
            ]),
            cats,
        ))
    if nums:
        transformers.append((
            "numeric",
            Pipeline([
                ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", StandardScaler()),
            ]),
            nums,
        ))
    if genre:
        # A plain string (not a list) is passed so CountVectorizer gets 1-D text.
        transformers.append((
            "genres",
            CountVectorizer(tokenizer=split_genres, token_pattern=None,
                            lowercase=False, binary=True),
            genre[0],
        ))
    return ColumnTransformer(transformers, remainder="drop")


# ==========================================================================
# 5. Reports and command line entry point
# ==========================================================================
def _report_to_markdown(report: dict, leakage: dict) -> str:
    lines = [
        "# Preprocessing report", "",
        f"- Raw rows: **{report['rows_raw']}**",
        f"- Rows removed for invalid target: **{report['target_validation']['removed_rows']}**",
        f"- Exact duplicate rows removed (ignoring show_id): **{report['exact_duplicates_removed']}**",
        f"- Duplicate show_id values after cleaning: **{report['duplicate_show_ids']}**",
        f"- Title+year pairs labelled with both classes: **{report['conflicting_title_year_pairs']}**",
        f"- Final rows: **{report['rows_final']}**", "",
        "## Class distribution", "",
    ]
    lines += [f"- {k}: {v}" for k, v in report["class_distribution"].items()]
    lines += ["", "## Missing values (placeholders such as 'Not Given' counted as missing)", "",
              "| Column | Placeholder text found | Missing before | Missing after |", "|---|---|---|---|"]
    for col, before in report["missing_before_cleaning"].items():
        after = report["missing_after_cleaning"].get(col, 0)
        lines.append(f"| {col} | {report['placeholder_counts'][col]} | {before} | {after} |")
    lines += ["", "## Cardinality (unique values)", "", "| Column | Unique | Ratio |", "|---|---|---|"]
    for col, c in report["cardinality"].items():
        lines.append(f"| {col} | {c['unique']} | {c['unique_ratio']} |")
    lines += ["", "## Excluded columns", ""]
    lines += [f"- **{k}**: {v}" for k, v in report["excluded_columns"].items()]
    lines += ["", "## Data-leakage investigation", ""]
    lines += [f"- {line}" for line in leakage["summary_lines"]]
    lines += ["", "## Engineered features", "", ", ".join(report["feature_columns"]), ""]
    return "\n".join(lines)


def run_preprocessing(save: bool = True, path: str | Path | None = None) -> dict:
    """Load -> clean -> save processed CSV and reports. Returns the report dict."""
    import evaluation  # local import keeps this module light for the app

    raw = load_raw_data(path)
    _, _, clean_df, report = prepare_dataset(raw)
    leakage = evaluation.leakage_analysis(clean_df)
    report["leakage"] = leakage
    if save:
        config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        clean_df.to_csv(config.CLEAN_DATA_PATH, index=False, encoding="utf-8")
        (config.REPORTS_DIR / "preprocessing_report.json").write_text(
            json.dumps(report, indent=2, default=str), encoding="utf-8")
        (config.REPORTS_DIR / "leakage_report.json").write_text(
            json.dumps(leakage, indent=2, default=str), encoding="utf-8")
        (config.REPORTS_DIR / "preprocessing_report.md").write_text(
            _report_to_markdown(report, leakage), encoding="utf-8")
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        report = run_preprocessing(save=True)
    except (FileNotFoundError, DataValidationError) as exc:
        logger.error("%s", exc)
        raise SystemExit(1) from exc
    print("Preprocessing finished.")
    print(f"  Raw rows            : {report['rows_raw']}")
    print(f"  Invalid targets     : {report['target_validation']['removed_rows']}")
    print(f"  Duplicates removed  : {report['exact_duplicates_removed']}")
    print(f"  Final rows          : {report['rows_final']}")
    print(f"  Class distribution  : {report['class_distribution']}")
    print(f"  Clean data saved to : {config.CLEAN_DATA_PATH}")
    print(f"  Reports saved in    : {config.REPORTS_DIR}")
    print("Leakage findings:")
    for line in report["leakage"]["summary_lines"]:
        print("  - " + line)


if __name__ == "__main__":
    main()
