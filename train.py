"""Train, compare, evaluate and save the classification models.

Usage (from the project folder):

    python train.py                  # all experiments (A, B, C), all models
    python train.py --quick          # smaller forests, 3-fold CV (fast smoke run)
    python train.py --experiments A B --cv-folds 3
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from typing import Callable

import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

import config
import evaluation
import model_io
import preprocessing

logger = logging.getLogger(__name__)


# ==========================================================================
# Model registry
# ==========================================================================
def get_models(random_state: int = config.RANDOM_STATE, fast: bool = False) -> dict:
    """Return the (unfitted) classifiers to compare. ``fast=True`` shrinks the ensembles."""
    n_trees = 40 if fast else 200
    n_boost = 40 if fast else 100
    return {
        "Dummy (baseline)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, min_samples_leaf=5, random_state=random_state),
        "Random Forest": RandomForestClassifier(
            n_estimators=n_trees, min_samples_leaf=2, n_jobs=-1, random_state=random_state),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=n_boost, random_state=random_state),
    }


def build_pipeline(experiment_id: str, estimator) -> Pipeline:
    """preprocessing + classifier in ONE pipeline (so fitting is leak-free)."""
    cols = config.get_feature_columns(experiment_id)
    return Pipeline([
        ("preprocess", preprocessing.build_preprocessor(cols)),
        ("model", clone(estimator)),
    ])


def _known_categories(X_train: pd.DataFrame) -> dict:
    """Values seen in training data (used to warn about unseen input)."""
    genres = sorted({g for s in X_train["listed_in"] for g in preprocessing.split_genres(s)})
    return {
        "country_primary": sorted(X_train["country_primary"].dropna().unique().tolist()),
        "rating": sorted(X_train["rating"].dropna().unique().tolist()),
        "director_primary": sorted(X_train["director_primary"].dropna().unique().tolist()),
        "genres": genres,
    }


# ==========================================================================
# Training one experiment
# ==========================================================================
def train_experiment(
    X_train: pd.DataFrame, X_test: pd.DataFrame, y_train: pd.Series, y_test: pd.Series,
    experiment_id: str, model_names: list[str] | None = None,
    cv_folds: int = config.CV_FOLDS, fast: bool = False,
    progress: Callable[[str, float], None] | None = None,
) -> tuple[dict, dict]:
    """Cross-validate, fit and evaluate every selected model for one experiment.

    Returns ``(results, fitted_pipelines)``. ``results`` is JSON-serialisable
    and contains only numbers produced by real model runs.
    """
    cols = config.get_feature_columns(experiment_id)
    catalogue = get_models(fast=fast)
    names = model_names or list(catalogue)
    unknown = [n for n in names if n not in catalogue]
    if unknown:
        raise ValueError(f"Unknown model name(s): {unknown}. Available: {list(catalogue)}")

    results = {
        "experiment_id": experiment_id,
        "experiment_name": config.EXPERIMENTS[experiment_id]["name"],
        "features": cols,
        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "class_counts_train": {n: int((y_train == i).sum()) for n, i in config.CLASS_LABELS.items()},
        "class_counts_test": {n: int((y_test == i).sum()) for n, i in config.CLASS_LABELS.items()},
        "cv_folds": cv_folds, "random_state": config.RANDOM_STATE,
        "selection_metric": config.SELECTION_METRIC,
        "selection_metric_label": config.SELECTION_METRIC_LABEL,
        "models": {},
    }
    fitted: dict = {}
    for i, name in enumerate(names):
        if progress:
            progress(f"Training {name} ({config.EXPERIMENTS[experiment_id]['short']})", i / len(names))
        pipe = build_pipeline(experiment_id, catalogue[name])
        cv = evaluation.cross_validate_pipeline(pipe, X_train[cols], y_train, folds=cv_folds)
        start = time.perf_counter()
        pipe.fit(X_train[cols], y_train)
        fit_seconds = time.perf_counter() - start
        y_pred = pipe.predict(X_test[cols])
        y_proba = pipe.predict_proba(X_test[cols])[:, 1] if hasattr(pipe, "predict_proba") else None
        results["models"][name] = {
            "test": evaluation.compute_metrics(y_test, y_pred, y_proba),
            "cv": cv,
            "confusion_matrix": evaluation.confusion_matrix_list(y_test, y_pred),
            "classification_report": evaluation.classification_report_dict(y_test, y_pred),
            "roc": evaluation.roc_points(y_test, y_proba),
            "fit_seconds": round(fit_seconds, 3),
        }
        fitted[name] = pipe
        logger.info("[%s] %-20s test acc=%.4f f1_macro=%.4f | cv f1_macro=%.4f",
                    experiment_id, name, results["models"][name]["test"]["accuracy"],
                    results["models"][name]["test"]["f1_macro"], cv["f1_macro"]["mean"])
    if progress:
        progress("Done", 1.0)
    results["best_model"] = (evaluation.select_best_model(results["models"])
                             if any(not n.startswith("Dummy") for n in names) else None)
    return results, fitted


def explain_best_model(pipeline, X_test, y_test, experiment_id: str, n_repeats: int = 5) -> dict:
    """Native + permutation importance of one fitted pipeline."""
    cols = config.get_feature_columns(experiment_id)
    return {
        "native": evaluation.native_importance(pipeline),
        "permutation": evaluation.grouped_permutation_importance(
            pipeline, X_test[cols], y_test, n_repeats=n_repeats),
    }


# ==========================================================================
# Persisting outputs
# ==========================================================================
def save_experiment_outputs(results: dict, fitted: dict, X_train, X_test, y_test, experiment_id: str) -> None:
    """Write JSON results, figures, importance tables and the best model file."""
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best = results["best_model"]

    if best:
        explanation = explain_best_model(fitted[best], X_test, y_test, experiment_id)
        if explanation["native"] is not None:
            explanation["native"].to_csv(config.REPORTS_DIR / f"importance_native_{experiment_id}.csv", index=False)
        explanation["permutation"].to_csv(
            config.REPORTS_DIR / f"importance_permutation_{experiment_id}.csv", index=False)
        metadata = {
            "model_name": best, "experiment_id": experiment_id,
            "experiment_name": config.EXPERIMENTS[experiment_id]["name"],
            "feature_columns": config.get_feature_columns(experiment_id),
            "class_names": config.CLASS_NAMES,
            "known_categories": _known_categories(X_train),
            "test_metrics": results["models"][best]["test"],
            "cv_metrics": results["models"][best]["cv"],
            "random_state": config.RANDOM_STATE,
        }
        path = model_io.save_model_artifact(fitted[best], config.model_path(experiment_id), metadata)
        logger.info("Saved best model for experiment %s (%s) -> %s", experiment_id, best, path.name)
        if experiment_id == config.DEFAULT_EXPERIMENT:
            model_io.save_model_artifact(fitted[best], config.MODELS_DIR / "best_model.joblib", metadata)

    (config.results_path(experiment_id)).write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Figures
    import matplotlib.pyplot as plt
    table = evaluation.build_comparison_table(results)
    short = config.EXPERIMENTS[experiment_id]["short"]
    figs = {
        f"accuracy_{experiment_id}.png": evaluation.plot_metric_bars(table, "Accuracy", f"Accuracy - {short}"),
        f"prf_{experiment_id}.png": evaluation.plot_prf_comparison(table, f"Precision/Recall/F1 - {short}"),
        f"roc_{experiment_id}.png": evaluation.plot_roc_curves(results, f"ROC curves - {short}"),
    }
    for name, res in results["models"].items():
        safe = name.replace(" ", "_").replace("(", "").replace(")", "")
        figs[f"cm_{experiment_id}_{safe}.png"] = evaluation.plot_confusion_matrix(
            res["confusion_matrix"], f"{name}\n{short}")
    for fname, fig in figs.items():
        fig.savefig(config.FIGURES_DIR / fname, dpi=110, facecolor=fig.get_facecolor())
        plt.close(fig)


def write_summary(all_results: dict) -> pd.DataFrame:
    """Write the cross-experiment comparison CSV and a human readable summary."""
    frames = []
    for exp_id, res in all_results.items():
        t = evaluation.build_comparison_table(res)
        t.insert(0, "Experiment", config.EXPERIMENTS[exp_id]["short"])
        t.insert(1, "Best by CV F1 (macro)", t["Model"] == res["best_model"])
        frames.append(t)
    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(config.REPORTS_DIR / "model_comparison.csv", index=False)

    lines = ["# Evaluation summary (generated by train.py)", "",
             f"Selection rule: best model = highest {config.SELECTION_METRIC_LABEL}; "
             "ties -> lower std, then simpler model.", ""]
    for exp_id, res in all_results.items():
        lines += [f"## {res['experiment_name']}", "",
                  f"Train rows: {res['n_train']}, test rows: {res['n_test']}, CV folds: {res['cv_folds']}, "
                  f"random_state: {res['random_state']}", "",
                  f"Best model: **{res['best_model']}**", "",
                  evaluation.build_comparison_table(res).round(4).to_markdown(index=False)
                  if _has_tabulate() else evaluation.build_comparison_table(res).round(4).to_string(index=False), ""]
    (config.REPORTS_DIR / "evaluation_summary.md").write_text("\n".join(lines), encoding="utf-8")
    return combined


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


# ==========================================================================
# CLI
# ==========================================================================
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train and compare Netflix content-type classifiers.")
    p.add_argument("--experiments", nargs="+", default=config.EXPERIMENT_ORDER,
                   choices=config.EXPERIMENT_ORDER, help="Which experiments to run (default: all)")
    p.add_argument("--models", nargs="+", default=None, help="Subset of model names (quote names with spaces)")
    p.add_argument("--cv-folds", type=int, default=config.CV_FOLDS)
    p.add_argument("--quick", action="store_true", help="Smaller ensembles and 3-fold CV for a fast run")
    return p.parse_args(argv)


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    cv_folds = 3 if args.quick else args.cv_folds
    try:
        raw = preprocessing.load_raw_data()
        X, y, clean_df, report = preprocessing.prepare_dataset(raw)
    except (FileNotFoundError, preprocessing.DataValidationError) as exc:
        logger.error("%s", exc)
        raise SystemExit(1) from exc

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(config.CLEAN_DATA_PATH, index=False, encoding="utf-8")
    X_train, X_test, y_train, y_test = preprocessing.make_split(X, y)
    logger.info("Rows: %d train / %d test (stratified, random_state=%d)", len(X_train), len(X_test), config.RANDOM_STATE)

    all_results = {}
    for exp_id in args.experiments:
        logger.info("=== %s ===", config.EXPERIMENTS[exp_id]["name"])
        results, fitted = train_experiment(X_train, X_test, y_train, y_test, exp_id,
                                           model_names=args.models, cv_folds=cv_folds, fast=args.quick)
        save_experiment_outputs(results, fitted, X_train, X_test, y_test, exp_id)
        all_results[exp_id] = results

    combined = write_summary(all_results)
    show = combined.drop(columns=["Fit time (s)"]).round(4)
    print("\nMODEL COMPARISON (test-set metrics; TV Show = positive class)")
    print(show.to_string(index=False))
    for exp_id, res in all_results.items():
        print(f"Best model for {config.EXPERIMENTS[exp_id]['short']}: {res['best_model']} "
              f"(chosen by {config.SELECTION_METRIC_LABEL})")
    print(f"\nSaved models  -> {config.MODELS_DIR}")
    print(f"Saved reports -> {config.REPORTS_DIR}")


if __name__ == "__main__":
    main()
