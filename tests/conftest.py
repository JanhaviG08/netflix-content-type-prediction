"""Shared fixtures. Tests use the real dataset, but a small stratified sample for speed."""
from __future__ import annotations

import pandas as pd
import pytest

import config
import preprocessing


@pytest.fixture(scope="session")
def raw_df():
    return preprocessing.load_raw_data(config.RAW_DATA_PATH)


@pytest.fixture(scope="session")
def small_raw(raw_df):
    """~1,500 rows keeping the original class balance."""
    parts = [raw_df[raw_df["type"] == t].sample(frac=1500 / len(raw_df), random_state=0)
             for t in raw_df["type"].unique()]
    return pd.concat(parts).sample(frac=1, random_state=0).reset_index(drop=True)


@pytest.fixture(scope="session")
def prepared(small_raw):
    return preprocessing.prepare_dataset(small_raw)  # X, y, clean_df, report


@pytest.fixture(scope="session")
def split(prepared):
    X, y, _, _ = prepared
    return preprocessing.make_split(X, y)


@pytest.fixture(scope="session")
def trained_c(split):
    """Fast Experiment-C training of three models (session-wide, runs once)."""
    import train
    X_train, X_test, y_train, y_test = split
    results, fitted = train.train_experiment(
        X_train, X_test, y_train, y_test, "C",
        model_names=["Dummy (baseline)", "Logistic Regression", "Decision Tree"], cv_folds=2, fast=True)
    return results, fitted


@pytest.fixture(scope="session")
def trained_a(split):
    import train
    X_train, X_test, y_train, y_test = split
    results, fitted = train.train_experiment(
        X_train, X_test, y_train, y_test, "B",
        model_names=["Logistic Regression"], cv_folds=2, fast=True)
    return results, fitted
