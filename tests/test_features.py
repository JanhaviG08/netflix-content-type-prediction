"""Feature selection, engineering, encoding, preprocessing pipeline and split."""
import numpy as np
import pandas as pd
import pytest

import config
import preprocessing


def test_target_and_ids_never_in_features():
    for exp in config.EXPERIMENT_ORDER:
        cols = config.get_feature_columns(exp)
        for banned in config.FORBIDDEN_FEATURES:
            assert banned not in cols


def test_experiments_differ_as_designed():
    a, b, c = (set(config.get_feature_columns(e)) for e in "ABC")
    assert not a & set(config.DURATION_FEATURES)
    assert set(config.DURATION_FEATURES) <= b
    assert not c & set(config.GENRE_FEATURES) and not c & set(config.DURATION_FEATURES)
    assert a < b and c < a


def test_unknown_experiment_raises():
    with pytest.raises(KeyError):
        config.get_feature_columns("Z")


def test_engineered_features(prepared):
    X, y, clean, _ = prepared
    assert len(X) == len(y) == len(clean)
    assert "type" not in X.columns and "show_id" not in X.columns and "title" not in X.columns
    assert set(y.unique()) <= {0, 1}
    assert X["has_director"].isin([0.0, 1.0]).all()
    assert (X["duration_minutes"].notna() ^ X["duration_seasons"].notna()).all()


def test_duration_and_date_parsing():
    assert preprocessing.parse_duration("90 min")[0] == 90
    assert preprocessing.parse_duration("2 Seasons")[1] == 2
    assert preprocessing.parse_duration("1 Season")[1] == 1
    assert all(np.isnan(v) for v in preprocessing.parse_duration("soon"))
    parsed = preprocessing.parse_dates(pd.Series(["9/25/2021", "2021-09-25", "garbage"]))
    assert parsed.iloc[0] == parsed.iloc[1] and pd.isna(parsed.iloc[2])


def test_multi_value_helpers():
    assert preprocessing._split_values("A, B,  A, ,C") == ["A", "B", "C"]
    assert preprocessing.split_genres("Dramas, Comedies") == ["dramas", "comedies"]
    assert preprocessing.split_genres(np.nan) == []


@pytest.mark.parametrize("exp", ["A", "B", "C"])
def test_preprocessor_output_is_numeric_and_finite(split, exp):
    X_train, X_test, _, _ = split
    cols = config.get_feature_columns(exp)
    pre = preprocessing.build_preprocessor(cols)
    train_out = pre.fit_transform(X_train[cols])
    test_out = pre.transform(X_test[cols])
    assert train_out.shape[0] == len(X_train) and test_out.shape[0] == len(X_test)
    assert train_out.shape[1] == test_out.shape[1]
    dense = train_out.toarray() if hasattr(train_out, "toarray") else train_out
    assert np.isfinite(dense).all()


def test_categorical_encoding_and_unseen_categories(split):
    X_train, _, _, _ = split
    cols = config.CATEGORICAL_FEATURES
    pre = preprocessing.build_preprocessor(cols)
    pre.fit(X_train[cols])
    unseen = pd.DataFrame({"director_primary": ["Totally Unseen Person"], "country_primary": ["Atlantis"],
                           "rating": ["XX-99"]})
    out = pre.transform(unseen)  # must not raise
    assert out.shape[0] == 1
    names = pre.get_feature_names_out()
    assert any("country_primary" in n for n in names)


def test_genre_encoding_is_multi_hot(split):
    X_train, _, _, _ = split
    pre = preprocessing.build_preprocessor(["listed_in"])
    pre.fit(X_train[["listed_in"]])
    out = pre.transform(pd.DataFrame({"listed_in": ["Dramas, Comedies, Nonexistent Genre", ""]}))
    dense = out.toarray()
    assert dense[0].sum() >= 1 and dense[1].sum() == 0  # unseen genre ignored, blank -> all zeros


def test_preprocessor_learns_only_from_training_data(split):
    """Scaler statistics must equal the TRAIN statistics (not train+test)."""
    X_train, X_test, _, _ = split
    cols = ["release_year"]
    pre = preprocessing.build_preprocessor(cols).fit(X_train[cols])
    scaler = pre.named_transformers_["numeric"].named_steps["scale"]
    assert scaler.mean_[0] == pytest.approx(X_train["release_year"].mean(), rel=1e-6)
    assert scaler.mean_[0] != pytest.approx(pd.concat([X_train, X_test])["release_year"].mean(), abs=1e-12)


def test_empty_feature_list_raises():
    with pytest.raises(ValueError):
        preprocessing.build_preprocessor([])


def test_split_is_stratified_disjoint_and_reproducible(prepared):
    X, y, _, _ = prepared
    X_tr, X_te, y_tr, y_te = preprocessing.make_split(X, y)
    X_tr2, _, _, _ = preprocessing.make_split(X, y)
    assert set(X_tr.index).isdisjoint(X_te.index)
    assert len(X_tr) + len(X_te) == len(X)
    assert abs(y_tr.mean() - y_te.mean()) < 0.01
    assert abs(len(X_te) / len(X) - config.TEST_SIZE) < 0.01
    assert list(X_tr.index) == list(X_tr2.index)
