"""C. Model training and comparison."""
from __future__ import annotations

import copy

import pandas as pd
import streamlit as st

import config
import evaluation
import train
from ui import data, styles


def _filter_models(results: dict, names: list[str]) -> dict:
    """Return a copy of saved results restricted to the selected models."""
    sub = copy.deepcopy(results)
    sub["models"] = {n: r for n, r in sub["models"].items() if n in names}
    sub["best_model"] = (evaluation.select_best_model(sub["models"])
                         if any(not n.startswith("Dummy") for n in sub["models"]) else None)
    return sub


def show_results(results: dict) -> None:
    table = evaluation.build_comparison_table(results)
    best = results["best_model"]
    if best:
        cv = results["models"][best]["cv"]["f1_macro"]
        styles.note(f"Best model: {best} - selected by {results['selection_metric_label']} "
                    f"(CV macro F1 = {cv['mean']:.4f} +/- {cv['std']:.4f}). "
                    "The test set was NOT used to choose it.")
    else:
        st.info("Only the baseline was selected - choose at least one real model to rank models.")

    st.subheader("Performance table (test set)")
    fmt = {c: "{:.4f}" for c in table.columns if c not in ("Model", "Fit time (s)")}
    fmt["Fit time (s)"] = "{:.2f}"
    st.dataframe(table.style.format(fmt, na_rep="-"), hide_index=True)
    st.caption("TV Show is the positive class for precision, recall and F1. 'F1 (macro)' averages the F1 of both "
               "classes equally. CV columns come from cross-validation on the training data only.")

    tab_acc, tab_prf, tab_cm, tab_roc, tab_cv = st.tabs(
        ["Accuracy", "Precision / Recall / F1", "Confusion matrices", "ROC curves", "Cross-validation"])
    with tab_acc:
        styles.show_fig(evaluation.plot_metric_bars(table, "Accuracy"))
    with tab_prf:
        styles.show_fig(evaluation.plot_prf_comparison(table))
    with tab_cm:
        names = list(results["models"])
        cols = st.columns(3)
        for i, name in enumerate(names):
            with cols[i % 3]:
                styles.show_fig(evaluation.plot_confusion_matrix(results["models"][name]["confusion_matrix"], name))
        st.caption("Rows = actual class, columns = predicted class. Top-right = Movies wrongly called TV Show; "
                   "bottom-left = TV Shows that were missed.")
    with tab_roc:
        styles.show_fig(evaluation.plot_roc_curves(results))
        st.caption("ROC-AUC: 0.5 = random guessing, 1.0 = perfect ranking of TV Shows above Movies.")
    with tab_cv:
        rows = []
        for name, res in results["models"].items():
            row = {"Model": name}
            for m in ("accuracy", "precision", "recall", "f1", "f1_macro", "roc_auc"):
                row[evaluation.METRIC_LABELS[m]] = f"{res['cv'][m]['mean']:.4f} +/- {res['cv'][m]['std']:.4f}"
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption(f"{results['cv_folds']}-fold stratified cross-validation on {results['n_train']} training rows "
                   "(mean +/- standard deviation across folds).")


def render() -> None:
    st.title("Model Training & Comparison")
    exp_id = st.selectbox(
        "Experiment (feature set)", config.EXPERIMENT_ORDER,
        format_func=lambda e: config.EXPERIMENTS[e]["name"])
    styles.note(config.EXPERIMENTS[exp_id]["description"], warn=exp_id in ("A", "B"))

    c1, c2, c3 = st.columns([3, 1, 1])
    with c1:
        selected = st.multiselect("Models to include", config.ALL_MODEL_NAMES, default=config.ALL_MODEL_NAMES)
    with c2:
        folds = st.slider("CV folds", 2, 5, 3)
    with c3:
        fast = st.checkbox("Fast mode", value=False, help="Smaller forests/boosting - quicker, slightly different scores.")
    go = st.button("Train selected models", type="primary")

    store = st.session_state.setdefault("trained_results", {})
    key = (exp_id, tuple(selected), folds, fast)

    if go:
        if not selected:
            st.error("Select at least one model.")
        else:
            X_train, X_test, y_train, y_test = data.get_split()
            bar = st.progress(0.0, text="Starting...")
            results, _ = train.train_experiment(
                X_train, X_test, y_train, y_test, exp_id, model_names=selected, cv_folds=folds, fast=fast,
                progress=lambda msg, frac: bar.progress(min(frac, 1.0), text=msg))
            bar.empty()
            store[key] = results
            st.success("Training finished. Results are kept while you move between pages "
                       "(nothing is retrained unless you press the button again).")

    if key in store:
        st.caption("Source: models trained in this session with the settings above.")
        show_results(store[key])
        return
    saved = data.load_saved_results(exp_id)
    if saved and selected:
        shown = _filter_models(saved, selected)
        if shown["models"]:
            st.caption(f"Source: saved results from `python train.py` (CV folds = {saved['cv_folds']}). "
                       "Press 'Train selected models' to run your own configuration.")
            show_results(shown)
            return
    st.info("No saved results found. Press **Train selected models** or run `python train.py`.")
