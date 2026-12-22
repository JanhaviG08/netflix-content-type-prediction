"""Metrics, cross-validation, explainability, leakage analysis and plots."""
from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")  # no GUI window needed (works in tests, CLI and Streamlit)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score, make_scorer, precision_score, recall_score,
    roc_auc_score, roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate  # noqa: E402

import config  # noqa: E402

logger = logging.getLogger(__name__)

# zero_division=0 keeps the Dummy baseline (which never predicts "TV Show")
# from printing warnings: its precision/recall/F1 are simply 0.
CV_SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, pos_label=1, zero_division=0),
    "recall": make_scorer(recall_score, pos_label=1, zero_division=0),
    "f1": make_scorer(f1_score, pos_label=1, zero_division=0),
    "f1_macro": make_scorer(f1_score, average="macro", zero_division=0),
    "roc_auc": "roc_auc",
}
METRIC_LABELS = {
    "accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy",
    "precision": "Precision (TV Show)", "recall": "Recall (TV Show)",
    "f1": "F1 (TV Show)", "f1_macro": "F1 (macro)", "roc_auc": "ROC-AUC",
}
DARK = {
    "figure.facecolor": "#0E1117", "axes.facecolor": "#161B26",
    "axes.edgecolor": "#2A3142", "axes.labelcolor": "#E6EAF2",
    "text.color": "#E6EAF2", "xtick.color": "#AEB6C8", "ytick.color": "#AEB6C8",
    "grid.color": "#2A3142", "legend.facecolor": "#161B26", "legend.edgecolor": "#2A3142",
}
PALETTE = ["#22D3EE", "#A78BFA", "#F59E0B", "#34D399", "#F472B6", "#60A5FA"]


# ==========================================================================
# Metrics
# ==========================================================================
def compute_metrics(y_true, y_pred, y_proba=None) -> dict:
    """Standard binary metrics. 'TV Show' (label 1) is the positive class.

    ``roc_auc`` is None when probabilities are missing or only one class is present.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": None,
    }
    if y_proba is not None and len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
    return metrics


def confusion_matrix_list(y_true, y_pred) -> list[list[int]]:
    """2x2 matrix [[TN, FP], [FN, TP]] as plain Python ints (JSON friendly)."""
    return confusion_matrix(y_true, y_pred, labels=[0, 1]).astype(int).tolist()


def classification_report_dict(y_true, y_pred) -> dict:
    return classification_report(
        y_true, y_pred, labels=[0, 1], target_names=config.CLASS_NAMES,
        output_dict=True, zero_division=0,
    )


def roc_points(y_true, y_proba, max_points: int = 200) -> dict | None:
    """ROC curve coordinates (down-sampled so JSON files stay small)."""
    if y_proba is None or len(np.unique(y_true)) < 2:
        return None
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    if len(fpr) > max_points:
        idx = np.unique(np.linspace(0, len(fpr) - 1, max_points).astype(int))
        fpr, tpr = fpr[idx], tpr[idx]
    return {"fpr": np.round(fpr, 4).tolist(), "tpr": np.round(tpr, 4).tolist()}


def cross_validate_pipeline(pipeline, X, y, folds: int = config.CV_FOLDS,
                            random_state: int = config.RANDOM_STATE) -> dict:
    """Stratified k-fold CV on the TRAINING data. The whole pipeline is re-fitted
    inside every fold, so preprocessing never sees the validation fold."""
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_state)
    scores = cross_validate(pipeline, X, y, cv=cv, scoring=CV_SCORING, error_score="raise")
    return {
        name: {"mean": float(np.mean(scores[f"test_{name}"])),
               "std": float(np.std(scores[f"test_{name}"]))}
        for name in CV_SCORING
    }


def select_best_model(model_results: dict, metric: str = config.SELECTION_METRIC) -> str:
    """Pick the best model by mean CV score of ``metric``.

    Ties are broken by (1) lower CV standard deviation, then (2) the simpler
    model. The Dummy baseline is never chosen.
    """
    candidates = [n for n in model_results if not n.startswith("Dummy")]
    if not candidates:
        raise ValueError("No trainable models to choose from.")

    def rank(name: str):
        cv = model_results[name]["cv"][metric]
        simplicity = (config.MODEL_SIMPLICITY_ORDER.index(name)
                      if name in config.MODEL_SIMPLICITY_ORDER else 99)
        return (-round(cv["mean"], 6), round(cv["std"], 6), simplicity)

    return sorted(candidates, key=rank)[0]


def build_comparison_table(results: dict) -> pd.DataFrame:
    """Flatten one experiment's results into a tidy comparison table."""
    rows = []
    for name, res in results["models"].items():
        t, cv = res["test"], res["cv"]
        rows.append({
            "Model": name,
            "Accuracy": t["accuracy"], "Precision": t["precision"], "Recall": t["recall"],
            "F1": t["f1"], "F1 (macro)": t["f1_macro"], "ROC-AUC": t["roc_auc"],
            "CV F1 (macro) mean": cv["f1_macro"]["mean"], "CV F1 (macro) std": cv["f1_macro"]["std"],
            "CV accuracy mean": cv["accuracy"]["mean"],
            "Fit time (s)": res.get("fit_seconds"),
        })
    return pd.DataFrame(rows)


# ==========================================================================
# Explainability
# ==========================================================================
def native_importance(pipeline) -> pd.DataFrame | None:
    """Built-in importance: feature_importances_ (trees) or |coef_| (linear).
    Returns None for models that have neither (e.g. DummyClassifier)."""
    model = pipeline.named_steps["model"]
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    if hasattr(model, "feature_importances_"):
        values, kind = np.asarray(model.feature_importances_), "feature_importances_"
    elif hasattr(model, "coef_"):
        values, kind = np.abs(np.ravel(model.coef_)), "|coefficient|"
    else:
        return None
    df = pd.DataFrame({"feature": names, "importance": values, "kind": kind})
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


def grouped_permutation_importance(pipeline, X_test, y_test, n_repeats: int = 5,
                                   random_state: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Model-agnostic importance on the ORIGINAL columns: shuffle one input
    column at a time and measure how much macro-F1 drops (test data)."""
    result = permutation_importance(
        pipeline, X_test, y_test, scoring="f1_macro",
        n_repeats=n_repeats, random_state=random_state, n_jobs=1,
    )
    df = pd.DataFrame({
        "feature": list(X_test.columns),
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    })
    return df.sort_values("importance_mean", ascending=False).reset_index(drop=True)


# ==========================================================================
# Leakage analysis
# ==========================================================================
def leakage_analysis(clean_df: pd.DataFrame) -> dict:
    """Quantify how much 'free' information about the target hides in the
    genre labels and in the duration text."""
    t = clean_df
    out: dict = {}

    # --- genres ---------------------------------------------------------
    pairs = t[[config.TARGET_COL, "listed_in"]].copy()
    pairs["genre"] = pairs["listed_in"].map(
        lambda s: [g.strip() for g in s.split(",") if g.strip()] if isinstance(s, str) else [])
    pairs = pairs.explode("genre").dropna(subset=["genre"]).reset_index(drop=True)
    table = pd.crosstab(pairs["genre"], pairs[config.TARGET_COL]).reindex(columns=config.CLASS_NAMES, fill_value=0)
    in_both = int(((table > 0).all(axis=1)).sum())
    out["genres_total"] = int(len(table))
    out["genres_in_both_classes"] = in_both
    out["genres_only_movie"] = int(((table["Movie"] > 0) & (table["TV Show"] == 0)).sum())
    out["genres_only_tv_show"] = int(((table["TV Show"] > 0) & (table["Movie"] == 0)).sum())

    lookup = table.to_dict("index")

    def vote(s):
        if not isinstance(s, str) or not s.strip():
            return None
        m = sum(lookup.get(g.strip(), {}).get("Movie", 0) for g in s.split(","))
        v = sum(lookup.get(g.strip(), {}).get("TV Show", 0) for g in s.split(","))
        return None if m == v == 0 else ("Movie" if m >= v else "TV Show")

    votes = t["listed_in"].map(vote)
    has_vote = votes.notna()
    out["genre_rule_rows"] = int(has_vote.sum())
    out["genre_rule_accuracy"] = (
        float((votes[has_vote] == t.loc[has_vote, config.TARGET_COL]).mean()) if has_vote.any() else None)

    # --- duration -------------------------------------------------------
    minutes, seasons = t["duration_minutes"].notna(), t["duration_seasons"].notna()
    parsed = minutes | seasons
    rule = np.where(minutes, "Movie", "TV Show")
    out["duration_rule_rows"] = int(parsed.sum())
    out["duration_rule_accuracy"] = (
        float((pd.Series(rule, index=t.index)[parsed] == t.loc[parsed, config.TARGET_COL]).mean())
        if parsed.any() else None)

    # --- missing director (a "missingness" proxy) -------------------------
    missing_dir = t["director"].isna()
    rates = missing_dir.groupby(t[config.TARGET_COL]).mean()
    out["director_missing_rate"] = {k: float(rates.get(k, float("nan"))) for k in config.CLASS_NAMES}

    # --- majority baseline ----------------------------------------------
    out["majority_class_share"] = float(t[config.TARGET_COL].value_counts(normalize=True).max())

    lines = []
    if out["genres_total"]:
        lines.append(
            f"{out['genres_total'] - in_both} of {out['genres_total']} genre labels appear in only ONE class "
            f"({out['genres_only_movie']} Movie-only, {out['genres_only_tv_show']} TV-Show-only); "
            f"{in_both} appear in both. Genre is therefore a strong proxy for the target.")
    if out["genre_rule_accuracy"] is not None:
        lines.append(
            f"A trivial 'look up the genre' rule is right for {out['genre_rule_accuracy']:.2%} of the "
            f"{out['genre_rule_rows']} rows that have a genre.")
    if out["duration_rule_accuracy"] is not None:
        lines.append(
            f"The rule 'minutes => Movie, seasons => TV Show' is right for {out['duration_rule_accuracy']:.2%} "
            f"of the {out['duration_rule_rows']} rows with a parseable duration.")
    dm = out["director_missing_rate"]
    lines.append(
        f"Director is missing for {dm['Movie']:.1%} of Movies but {dm['TV Show']:.1%} of TV Shows, so even "
        "'is the director known?' carries information about the target (a dataset artifact, not a real rule).")
    lines.append(f"Always guessing the majority class would already give {out['majority_class_share']:.2%} accuracy.")
    out["summary_lines"] = lines
    return out


# ==========================================================================
# Plots (all return a matplotlib Figure; the caller shows/saves/closes it)
# ==========================================================================
def plot_metric_bars(table: pd.DataFrame, metric: str = "Accuracy", title: str | None = None):
    with plt.rc_context(DARK):
        fig, ax = plt.subplots(figsize=(7, 3.8))
        data = table.sort_values(metric, ascending=True)
        bars = ax.barh(data["Model"], data[metric], color=PALETTE[0])
        ax.set_xlim(0, 1.08)
        ax.set_xlabel(metric)
        ax.set_title(title or f"{metric} by model (test set)")
        for bar, val in zip(bars, data[metric]):
            ax.text(val + 0.01, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=9)
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
    return fig


def plot_prf_comparison(table: pd.DataFrame, title: str = "Precision / Recall / F1 (TV Show = positive class)"):
    with plt.rc_context(DARK):
        fig, ax = plt.subplots(figsize=(8, 4))
        metrics = ["Precision", "Recall", "F1"]
        x = np.arange(len(table))
        width = 0.26
        for i, m in enumerate(metrics):
            ax.bar(x + (i - 1) * width, table[m], width, label=m, color=PALETTE[i])
        ax.set_xticks(x)
        ax.set_xticklabels(table["Model"], rotation=20, ha="right")
        ax.set_ylim(0, 1.1)
        ax.set_title(title)
        ax.legend(loc="lower right")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
    return fig


def plot_confusion_matrix(cm, title: str = "Confusion matrix"):
    cm = np.asarray(cm)
    with plt.rc_context(DARK):
        fig, ax = plt.subplots(figsize=(4.2, 3.8))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(config.CLASS_NAMES)
        ax.set_yticklabels(config.CLASS_NAMES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(title, fontsize=10)
        peak = cm.max() if cm.size else 1
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=14,
                        color="white" if cm[i, j] < peak * 0.6 else "#0E1117")
        fig.tight_layout()
    return fig


def plot_roc_curves(results: dict, title: str = "ROC curves (test set)"):
    with plt.rc_context(DARK):
        fig, ax = plt.subplots(figsize=(5.6, 4.4))
        ax.plot([0, 1], [0, 1], "--", color="#6B7280", label="Chance")
        for i, (name, res) in enumerate(results["models"].items()):
            roc = res.get("roc")
            if not roc:
                continue
            auc = res["test"]["roc_auc"]
            ax.plot(roc["fpr"], roc["tpr"], color=PALETTE[i % len(PALETTE)], label=f"{name} (AUC={auc:.3f})")
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("True positive rate")
        ax.set_title(title)
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(alpha=0.3)
        fig.tight_layout()
    return fig


def plot_class_distribution(counts: dict, title: str = "Class distribution"):
    with plt.rc_context(DARK):
        fig, ax = plt.subplots(figsize=(4.6, 3.6))
        bars = ax.bar(list(counts.keys()), list(counts.values()), color=PALETTE[:len(counts)])
        total = sum(counts.values()) or 1
        for bar, val in zip(bars, counts.values()):
            ax.text(bar.get_x() + bar.get_width() / 2, val, f"{val}\n({val / total:.1%})",
                    ha="center", va="bottom", fontsize=9)
        ax.set_ylim(0, max(counts.values()) * 1.2 if counts else 1)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
    return fig


def plot_missing_values(missing: pd.Series, total_rows: int, title: str = "Missing values per column"):
    with plt.rc_context(DARK):
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        data = missing.sort_values()
        ax.barh(data.index, data.values / max(total_rows, 1) * 100, color=PALETTE[2])
        ax.set_xlabel("% of rows missing")
        ax.set_title(title)
        for i, (idx, v) in enumerate(data.items()):
            ax.text(v / max(total_rows, 1) * 100 + 0.5, i, f"{int(v)}", va="center", fontsize=8)
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
    return fig


def plot_importance(df: pd.DataFrame, value_col: str, label_col: str = "feature",
                    title: str = "Feature importance", top: int = 15):
    data = df.head(top).iloc[::-1]
    with plt.rc_context(DARK):
        fig, ax = plt.subplots(figsize=(7, max(3, 0.32 * len(data) + 1)))
        ax.barh(data[label_col], data[value_col], color=PALETTE[1])
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
    return fig


def plot_experiment_comparison(summary: pd.DataFrame, metric: str = "F1 (macro)"):
    """Bar chart of the best model of each experiment (duration impact)."""
    with plt.rc_context(DARK):
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        bars = ax.bar(summary["Experiment"], summary[metric], color=PALETTE[:len(summary)])
        ax.set_ylim(0, 1.1)
        ax.set_ylabel(metric)
        ax.set_title(f"{metric}: best model of each experiment (test set)")
        for bar, val in zip(bars, summary[metric]):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.01, f"{val:.3f}", ha="center", fontsize=10)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
    return fig
