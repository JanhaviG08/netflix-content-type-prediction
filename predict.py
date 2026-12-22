"""Make predictions for new titles with a saved model.

Example (Python):
    from predict import load_experiment_model, predict_one
    artifact = load_experiment_model("A")
    predict_one({"country": "India", "release_year": 2019, "listed_in": "Dramas"}, artifact)

Command line:
    python predict.py --experiment A --country India --year 2019 --genre "Dramas, International Movies"
"""
from __future__ import annotations

import argparse
import datetime as dt
import math
from typing import Mapping

import numpy as np
import pandas as pd

import config
import model_io
import preprocessing


class InputValidationError(ValueError):
    """Raised when user input cannot be interpreted (message is user friendly)."""


EXAMPLES = {
    "Movie-like: US drama, 105 min": {
        "director": "Steven Spielberg", "country": "United States", "release_year": 2019,
        "rating": "PG-13", "listed_in": "Dramas, Independent Movies",
        "date_added": "2020-03-15", "duration": "105 min"},
    "TV-like: UK crime series, 3 seasons": {
        "director": "", "country": "United Kingdom", "release_year": 2018,
        "rating": "TV-MA", "listed_in": "British TV Shows, Crime TV Shows, TV Dramas",
        "date_added": "2019-06-01", "duration": "3 Seasons"},
    "Anime-style series (no duration)": {
        "director": "", "country": "Japan", "release_year": 2020,
        "rating": "TV-14", "listed_in": "Anime Series, International TV Shows",
        "date_added": "2021-01-10", "duration": ""},
    "Unseen categories (country/genre/director)": {
        "director": "Zyx Nonexistent", "country": "Atlantis", "release_year": 2021,
        "rating": "TV-MA", "listed_in": "Quantum Cooking Shows", "date_added": "2021-05-05", "duration": ""},
    "Incomplete input (only year + country)": {
        "director": "", "country": "India", "release_year": 2017,
        "rating": "", "listed_in": "", "date_added": "", "duration": ""},
}


def load_experiment_model(experiment_id: str = config.DEFAULT_EXPERIMENT) -> dict:
    """Load the saved best model of an experiment (raises ModelLoadError if missing)."""
    return model_io.load_model_artifact(config.model_path(experiment_id))


def _blank(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value)) or (
        isinstance(value, str) and not value.strip())


def validate_input(raw: Mapping) -> dict:
    """Check and tidy user input. Blank fields are allowed (treated as missing).

    Raises InputValidationError for impossible values or completely empty input.
    """
    if not isinstance(raw, Mapping):
        raise InputValidationError("Input must be a dictionary of field names to values.")
    clean: dict = {}
    for field in ("director", "country", "rating", "listed_in"):
        value = raw.get(field)
        clean[field] = None if _blank(value) else str(value).strip()

    year = raw.get("release_year")
    if _blank(year):
        clean["release_year"] = None
    else:
        try:
            year_num = int(float(year))
        except (TypeError, ValueError) as exc:
            raise InputValidationError(f"Release year '{year}' is not a number.") from exc
        max_year = dt.date.today().year + 5
        if not (config.MIN_VALID_YEAR <= year_num <= max_year):
            raise InputValidationError(
                f"Release year must be between {config.MIN_VALID_YEAR} and {max_year} (got {year_num}).")
        clean["release_year"] = year_num

    date_value = raw.get("date_added")
    if _blank(date_value):
        clean["date_added"] = None
    else:
        parsed = pd.to_datetime(str(date_value), errors="coerce", format="mixed")
        if pd.isna(parsed):
            raise InputValidationError(f"Date added '{date_value}' is not a valid date (try YYYY-MM-DD).")
        clean["date_added"] = parsed.strftime("%Y-%m-%d")

    duration = raw.get("duration")
    if _blank(duration):
        clean["duration"] = None
    else:
        minutes, seasons = preprocessing.parse_duration(str(duration))
        if np.isnan(minutes) and np.isnan(seasons):
            raise InputValidationError(
                f"Duration '{duration}' not understood. Use e.g. '90 min' or '2 Seasons', or leave it blank.")
        clean["duration"] = f"{int(minutes)} min" if not np.isnan(minutes) else f"{int(seasons)} Seasons"

    if all(v is None for v in clean.values()):
        raise InputValidationError("Please provide at least one piece of information.")
    return clean


def _unseen_warnings(features: pd.DataFrame, artifact: dict) -> list[str]:
    known = artifact.get("known_categories", {})
    row = features.iloc[0]
    warnings = []
    for col, label in (("country_primary", "Country"), ("rating", "Rating"), ("director_primary", "Director")):
        value = row[col]
        if isinstance(value, str) and known.get(col) and value not in known[col]:
            warnings.append(f"{label} '{value}' was not seen in training data; the model treats it as an unfamiliar value.")
    if "listed_in" in artifact["feature_columns"] and known.get("genres"):
        unseen = [g for g in preprocessing.split_genres(row["listed_in"]) if g not in known["genres"]]
        if unseen:
            warnings.append(f"Genre(s) not seen in training data are ignored: {', '.join(unseen)}.")
    return warnings


def predict_one(raw: Mapping, artifact: dict) -> dict:
    """Predict the content type of ONE title. Returns label, probabilities and notes."""
    clean = validate_input(raw)
    frame = pd.DataFrame([{**{c: np.nan for c in config.MODEL_INPUT_COLUMNS},
                           **{k: (np.nan if v is None else v) for k, v in clean.items()}}])
    features = preprocessing.engineer_features(preprocessing.standardize_columns(frame))
    cols = artifact["feature_columns"]
    pipeline = artifact["pipeline"]

    warnings = _unseen_warnings(features, artifact)
    uses_duration = any(c in cols for c in config.DURATION_FEATURES)
    if clean["duration"] and not uses_duration:
        warnings.append("Duration was provided but this model does not use duration, so it was ignored.")
    if uses_duration and not clean["duration"]:
        warnings.append("This model expects duration but none was given; a typical (median) value is assumed, "
                        "so the prediction is much less reliable.")
    missing = [k for k, v in clean.items() if v is None and k in ("director", "country", "rating", "listed_in",
                                                                  "release_year", "date_added")]
    if missing:
        warnings.append("Missing fields treated as 'unknown': " + ", ".join(missing) + ".")

    pred = int(pipeline.predict(features[cols])[0])
    result = {
        "label": config.CLASS_NAMES[pred],
        "model_name": artifact["model_name"],
        "experiment_id": artifact["experiment_id"],
        "experiment_name": artifact.get("experiment_name", artifact["experiment_id"]),
        "probabilities": None,
        "warnings": warnings,
        "cleaned_input": clean,
    }
    if hasattr(pipeline, "predict_proba"):
        proba = pipeline.predict_proba(features[cols])[0]
        result["probabilities"] = {config.CLASS_NAMES[i]: float(p) for i, p in enumerate(proba)}
    return result


def predict_batch(df: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    """Predict many titles at once (df uses the raw column names)."""
    if df is None or df.empty:
        raise InputValidationError("The input table is empty.")
    standardized = preprocessing.standardize_columns(df.reset_index(drop=True))
    features = preprocessing.engineer_features(standardized)
    cols = artifact["feature_columns"]
    pipeline = artifact["pipeline"]
    out = pd.DataFrame({"prediction": [config.CLASS_NAMES[i] for i in pipeline.predict(features[cols])]})
    if hasattr(pipeline, "predict_proba"):
        out["prob_tv_show"] = pipeline.predict_proba(features[cols])[:, 1]
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Predict Movie vs TV Show from metadata.")
    p.add_argument("--experiment", default=config.DEFAULT_EXPERIMENT, choices=config.EXPERIMENT_ORDER)
    p.add_argument("--director", default="")
    p.add_argument("--country", default="")
    p.add_argument("--year", default="")
    p.add_argument("--rating", default="")
    p.add_argument("--genre", default="", help="Comma separated genres")
    p.add_argument("--date-added", default="")
    p.add_argument("--duration", default="", help="e.g. '90 min' or '2 Seasons'")
    a = p.parse_args(argv)
    try:
        artifact = load_experiment_model(a.experiment)
        result = predict_one({
            "director": a.director, "country": a.country, "release_year": a.year, "rating": a.rating,
            "listed_in": a.genre, "date_added": a.date_added, "duration": a.duration}, artifact)
    except (model_io.ModelLoadError, InputValidationError) as exc:
        print(f"Error: {exc}")
        raise SystemExit(1) from exc
    print(f"Model     : {result['model_name']} ({result['experiment_name']})")
    print(f"Prediction: {result['label']}")
    if result["probabilities"]:
        for name, prob in result["probabilities"].items():
            print(f"  P({name}) = {prob:.3f}")
    for w in result["warnings"]:
        print(f"  Note: {w}")
    print("(Probabilities are model estimates, not guaranteed outcomes.)")


if __name__ == "__main__":
    main()
