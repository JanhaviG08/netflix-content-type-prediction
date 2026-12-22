"""A. Home dashboard."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import config
import evaluation
import preprocessing
from ui import data, styles


def render() -> None:
    styles.hero("Netflix Content Type Prediction",
                "Can descriptive metadata tell us whether a Netflix title is a Movie or a TV Show? "
                "An end-to-end machine learning internship project (Auspify Technologies).")
    styles.note("Independent academic project - not an official Netflix product and not affiliated with Netflix.")
    st.write("")

    raw = data.load_raw()
    _, _, clean, report = data.load_prepared()
    counts = report["class_distribution"]
    total = report["rows_final"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        styles.kpi("Records (raw)", f"{len(raw):,}", "rows in Dataset.csv")
    with c2:
        styles.kpi("Records (cleaned)", f"{total:,}", f"{report['exact_duplicates_removed']} duplicate(s) removed")
    with c3:
        styles.kpi("Movies", f"{counts['Movie']:,}", f"{counts['Movie'] / total:.1%} of data")
    with c4:
        styles.kpi("TV Shows", f"{counts['TV Show']:,}", f"{counts['TV Show'] / total:.1%} of data")

    st.write("")
    left, right = st.columns(2)
    with left:
        st.subheader("Class distribution")
        fig = evaluation.plot_class_distribution(counts)
        styles.show_fig(fig)
        st.caption("The classes are imbalanced (about 70/30), so accuracy alone can be misleading - "
                   "always guessing 'Movie' is already right ~70% of the time.")
    with right:
        st.subheader("Missing-value summary")
        missing = pd.Series(report["missing_before_cleaning"])
        fig = evaluation.plot_missing_values(missing, len(raw), "Missing or 'Not Given' values (raw data)")
        styles.show_fig(fig)
        st.caption("Placeholders such as 'Not Given' are counted as missing and are never invented.")

    st.subheader("Model overview")
    saved = {e: data.load_saved_results(e) for e in config.EXPERIMENT_ORDER}
    if not any(saved.values()):
        styles.note("No trained models found yet. Run  python train.py  in the project folder, "
                    "or train inside the app on the 'Model Training & Comparison' page.", warn=True)
    rows = []
    for exp_id, res in saved.items():
        if not res:
            continue
        best = res["best_model"]
        t = res["models"][best]["test"]
        rows.append({"Experiment": config.EXPERIMENTS[exp_id]["short"], "Best model": best,
                     "Accuracy": t["accuracy"], "F1 (macro)": t["f1_macro"],
                     "ROC-AUC": t["roc_auc"], "Uses duration": "Yes" if exp_id == "B" else "No",
                     "Uses genre": "No" if exp_id == "C" else "Yes"})
    if rows:
        st.dataframe(pd.DataFrame(rows).style.format({"Accuracy": "{:.4f}", "F1 (macro)": "{:.4f}", "ROC-AUC": "{:.4f}"}),
                     hide_index=True)
        st.caption(f"Test-set results from the last `python train.py` run. 'Best model' = highest "
                   f"{config.SELECTION_METRIC_LABEL}.")
    st.markdown(
        "**Algorithms compared:** Dummy baseline, Logistic Regression, Decision Tree, Random Forest, "
        "Gradient Boosting.  \n"
        "**Experiments:** A (no duration), B (with duration), C (extra: no duration and no genre).  \n"
        "**Why three?** Duration (`90 min` vs `2 Seasons`) and the genre labels are near-perfect "
        "giveaways of the target, so A and B look almost perfect. C shows what remains when those "
        "giveaways are removed.")
