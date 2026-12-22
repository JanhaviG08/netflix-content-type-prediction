"""Dataset loading, target validation, missing values, duplicates."""
import numpy as np
import pandas as pd
import pytest

import config
import preprocessing


def test_dataset_loads_with_expected_columns(raw_df):
    assert list(raw_df.columns) == config.RAW_COLUMNS
    assert len(raw_df) > 8000
    assert raw_df["release_year"].dtype.kind in "if"


def test_original_file_is_not_modified(tmp_path):
    before = config.RAW_DATA_PATH.read_bytes()
    preprocessing.run_preprocessing(save=False)
    assert config.RAW_DATA_PATH.read_bytes() == before


def test_missing_file_gives_friendly_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="data"):
        preprocessing.load_raw_data(tmp_path / "nope.csv")


def test_missing_columns_are_rejected(tmp_path):
    bad = tmp_path / "bad.csv"
    pd.DataFrame({"type": ["Movie"], "title": ["x"]}).to_csv(bad, index=False)
    with pytest.raises(preprocessing.DataValidationError, match="missing required"):
        preprocessing.load_raw_data(bad)


def test_target_validation_removes_invalid_rows(small_raw):
    dirty = small_raw.head(10).copy()
    dirty.loc[dirty.index[0], "type"] = "Documentary"
    dirty.loc[dirty.index[1], "type"] = ""
    dirty.loc[dirty.index[2], "type"] = " movie "
    out, report = preprocessing.validate_target(dirty)
    assert report["removed_rows"] == 2
    assert set(out["type"]) <= set(config.CLASS_NAMES)
    assert "Movie" in out["type"].values  # " movie " canonicalised


def test_target_validation_all_invalid_raises(small_raw):
    bad = small_raw.head(3).copy()
    bad["type"] = "Other"
    with pytest.raises(preprocessing.DataValidationError):
        preprocessing.validate_target(bad)


def test_placeholders_become_missing():
    s = pd.Series(["Not Given", "  India ", "unknown", "", "N/A", "Spain  ", None])
    out = preprocessing.normalize_text_series(s)
    assert out.isna().tolist() == [True, False, True, True, True, False, True]
    assert out.dropna().tolist() == ["India", "Spain"]


def test_no_placeholder_text_left_after_cleaning(prepared):
    _, _, clean, _ = prepared
    for col in ["director", "country", "rating"]:
        assert not clean[col].dropna().str.lower().isin(config.PLACEHOLDERS).any()


def test_exact_duplicates_are_removed_but_documented(small_raw):
    doubled = pd.concat([small_raw, small_raw.head(5).assign(show_id=lambda d: d["show_id"] + "_dup")],
                        ignore_index=True)
    _, _, clean, report = preprocessing.prepare_dataset(doubled)
    assert report["exact_duplicates_removed"] >= 5
    assert report["rows_final"] == len(clean)


def test_rating_that_is_really_a_duration_becomes_missing(small_raw):
    row = small_raw.head(2).copy()
    row.iloc[0, row.columns.get_loc("rating")] = "74 min"
    std = preprocessing.standardize_columns(row)
    assert pd.isna(std["rating"].iloc[0])
