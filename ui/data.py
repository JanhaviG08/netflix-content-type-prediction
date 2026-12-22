"""Cached data/model loaders shared by all Streamlit pages."""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

import config
import model_io
import preprocessing


@st.cache_data(show_spinner=False)
def load_raw() -> pd.DataFrame:
    """Original dataset (placeholders kept) - raises FileNotFoundError if missing."""
    return preprocessing.load_raw_data()


@st.cache_data(show_spinner="Preparing dataset...")
def load_prepared():
    """(X, y, clean_df, report) from the raw data."""
    return preprocessing.prepare_dataset(load_raw())


@st.cache_data(show_spinner=False)
def get_split():
    """The one fixed stratified split used everywhere in the app."""
    X, y, _, _ = load_prepared()
    return preprocessing.make_split(X, y)


def _mtime(path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner=False)
def _read_json(path_str: str, mtime: float):
    from pathlib import Path
    return json.loads(Path(path_str).read_text(encoding="utf-8"))


def load_saved_results(experiment_id: str) -> dict | None:
    """Results written by train.py (None if train.py has not been run yet)."""
    path = config.results_path(experiment_id)
    return _read_json(str(path), _mtime(path)) if path.exists() else None


@st.cache_data(show_spinner=False)
def _read_csv(path_str: str, mtime: float):
    return pd.read_csv(path_str)


def load_importance(kind: str, experiment_id: str) -> pd.DataFrame | None:
    """kind = 'native' or 'permutation'."""
    path = config.REPORTS_DIR / f"importance_{kind}_{experiment_id}.csv"
    return _read_csv(str(path), _mtime(path)) if path.exists() else None


def load_leakage() -> dict | None:
    path = config.REPORTS_DIR / "leakage_report.json"
    return _read_json(str(path), _mtime(path)) if path.exists() else None


@st.cache_resource(show_spinner="Loading model...")
def load_artifact(experiment_id: str, mtime: float):
    return model_io.load_model_artifact(config.model_path(experiment_id))


def get_artifact(experiment_id: str) -> dict:
    """Load a saved model (cached until the file changes)."""
    return load_artifact(experiment_id, _mtime(config.model_path(experiment_id)))
