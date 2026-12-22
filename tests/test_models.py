"""Training, evaluation metrics, saving/loading, prediction, invalid input."""
import json

import numpy as np
import pandas as pd
import pytest

import config
import evaluation
import model_io
import predict
import train


def test_model_registry_contains_required_models():
    names = set(train.get_models())
    assert {"Dummy (baseline)", "Logistic Regression", "Decision Tree",
            "Random Forest", "Gradient Boosting"} <= names


def test_training_produces_real_metrics(trained_c):
    results, fitted = trained_c
    assert set(results["models"]) == set(fitted)
    for res in results["models"].values():
        assert 0 <= res["test"]["accuracy"] <= 1
        assert np.array(res["confusion_matrix"]).sum() == results["n_test"]
    json.dumps(results)  # must be JSON serialisable
    dummy = results["models"]["Dummy (baseline)"]["test"]
    assert dummy["recall"] == 0.0 and dummy["roc_auc"] == pytest.approx(0.5)
    assert results["models"]["Logistic Regression"]["test"]["accuracy"] > dummy["accuracy"]


def test_best_model_never_dummy_and_uses_cv(trained_c):
    results, _ = trained_c
    assert results["best_model"] in {"Logistic Regression", "Decision Tree"}
    assert results["selection_metric"] == "f1_macro"


def test_duration_experiment_is_near_perfect(trained_a):
    results, _ = trained_a
    assert results["models"]["Logistic Regression"]["test"]["accuracy"] > 0.99


def test_unknown_model_name_raises(split):
    X_train, X_test, y_train, y_test = split
    with pytest.raises(ValueError, match="Unknown model"):
        train.train_experiment(X_train, X_test, y_train, y_test, "C", model_names=["Magic"], cv_folds=2)


def test_metric_functions_on_known_values():
    y_true = np.array([0, 0, 0, 1, 1, 1, 1, 0])
    y_pred = np.array([0, 0, 1, 1, 1, 0, 1, 0])
    y_prob = np.array([.1, .2, .6, .9, .8, .4, .7, .3])
    m = evaluation.compute_metrics(y_true, y_pred, y_prob)
    assert m["accuracy"] == pytest.approx(6 / 8)
    assert m["precision"] == pytest.approx(3 / 4)
    assert m["recall"] == pytest.approx(3 / 4)
    assert m["f1"] == pytest.approx(0.75)
    # 15 of the 16 (positive, negative) pairs are ranked correctly -> AUC = 15/16
    assert m["roc_auc"] == pytest.approx(15 / 16)
    assert evaluation.confusion_matrix_list(y_true, y_pred) == [[3, 1], [1, 3]]
    report = evaluation.classification_report_dict(y_true, y_pred)
    assert set(config.CLASS_NAMES) <= set(report)


def test_metrics_single_class_has_no_auc():
    m = evaluation.compute_metrics([0, 0], [0, 0], [0.1, 0.2])
    assert m["roc_auc"] is None


def test_select_best_model_tie_prefers_simpler():
    cv = {"f1_macro": {"mean": 1.0, "std": 0.0}}
    fake = {"Random Forest": {"cv": cv}, "Logistic Regression": {"cv": cv}, "Dummy (baseline)": {"cv": cv}}
    assert evaluation.select_best_model(fake) == "Logistic Regression"


def test_save_and_reload_model_roundtrip(trained_c, split, tmp_path):
    results, fitted = trained_c
    name = results["best_model"]
    X_train, X_test, _, _ = split
    cols = config.get_feature_columns("C")
    path = model_io.save_model_artifact(fitted[name], tmp_path / "m.joblib", {
        "model_name": name, "experiment_id": "C", "feature_columns": cols,
        "known_categories": train._known_categories(X_train)})
    loaded = model_io.load_model_artifact(path)
    before = fitted[name].predict_proba(X_test[cols])
    after = loaded["pipeline"].predict_proba(X_test[cols])
    np.testing.assert_allclose(before, after)
    assert loaded["model_name"] == name


def test_load_missing_or_corrupt_model(tmp_path):
    with pytest.raises(model_io.ModelLoadError, match="train.py"):
        model_io.load_model_artifact(tmp_path / "absent.joblib")
    bad = tmp_path / "bad.joblib"
    bad.write_bytes(b"not a model")
    with pytest.raises(model_io.ModelLoadError):
        model_io.load_model_artifact(bad)


@pytest.fixture()
def artifact_c(trained_c, split, tmp_path):
    results, fitted = trained_c
    X_train, _, _, _ = split
    name = results["best_model"]
    path = model_io.save_model_artifact(fitted[name], tmp_path / "c.joblib", {
        "model_name": name, "experiment_id": "C", "experiment_name": "Model C",
        "feature_columns": config.get_feature_columns("C"),
        "known_categories": train._known_categories(X_train)})
    return model_io.load_model_artifact(path)


def test_prediction_output_structure(artifact_c):
    out = predict.predict_one({"country": "India", "release_year": 2019, "rating": "TV-14",
                               "listed_in": "Dramas", "director": "Someone"}, artifact_c)
    assert out["label"] in config.CLASS_NAMES
    assert sum(out["probabilities"].values()) == pytest.approx(1.0)
    assert out["model_name"] == artifact_c["model_name"]


def test_unseen_categories_are_handled_with_warnings(artifact_c):
    out = predict.predict_one({"country": "Atlantis", "director": "Zyx Unseen", "rating": "ZZ",
                               "listed_in": "Quantum Cooking", "release_year": 2020}, artifact_c)
    assert out["label"] in config.CLASS_NAMES
    text = " ".join(out["warnings"])
    assert "Atlantis" in text and "Zyx Unseen" in text


def test_incomplete_input_is_accepted(artifact_c):
    out = predict.predict_one({"country": "India"}, artifact_c)
    assert out["label"] in config.CLASS_NAMES
    assert any("Missing fields" in w for w in out["warnings"])


def test_duration_ignored_by_model_without_duration(artifact_c):
    out = predict.predict_one({"country": "India", "duration": "90 min"}, artifact_c)
    assert any("ignored" in w for w in out["warnings"])


@pytest.mark.parametrize("bad", [
    {}, {"country": "", "release_year": ""}, {"release_year": "abc"}, {"release_year": 1500},
    {"release_year": 2020, "date_added": "not a date"}, {"release_year": 2020, "duration": "ninety"},
])
def test_invalid_input_raises_friendly_error(bad, artifact_c):
    with pytest.raises(predict.InputValidationError):
        predict.predict_one(bad, artifact_c)


def test_non_mapping_input_rejected(artifact_c):
    with pytest.raises(predict.InputValidationError):
        predict.predict_one("India", artifact_c)


def test_batch_prediction(artifact_c):
    df = pd.DataFrame({"country": ["India", "Japan"], "release_year": [2019, 2020], "rating": ["TV-14", "TV-MA"]})
    out = predict.predict_batch(df, artifact_c)
    assert list(out.columns) == ["prediction", "prob_tv_show"] and len(out) == 2
    with pytest.raises(predict.InputValidationError):
        predict.predict_batch(pd.DataFrame(), artifact_c)


def test_all_examples_are_valid():
    for name, ex in predict.EXAMPLES.items():
        predict.validate_input(ex)


def test_feature_importance_for_native_and_non_native(trained_c, split):
    results, fitted = trained_c
    X_train, X_test, y_train, y_test = split
    cols = config.get_feature_columns("C")
    assert evaluation.native_importance(fitted["Dummy (baseline)"]) is None
    assert evaluation.native_importance(fitted["Decision Tree"]) is not None
    perm = evaluation.grouped_permutation_importance(fitted["Logistic Regression"], X_test[cols], y_test, n_repeats=2)
    assert set(perm["feature"]) == set(cols)


def test_leakage_analysis_reports_proxies(prepared):
    _, _, clean, _ = prepared
    leak = evaluation.leakage_analysis(clean)
    assert leak["genres_in_both_classes"] == 0
    assert leak["duration_rule_accuracy"] == pytest.approx(1.0)
    assert leak["director_missing_rate"]["TV Show"] > leak["director_missing_rate"]["Movie"]
