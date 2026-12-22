"""E. Model insights."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import config
import evaluation
from ui import data, styles


def _best_summary() -> pd.DataFrame:
    rows = []
    for exp_id in config.EXPERIMENT_ORDER:
        res = data.load_saved_results(exp_id)
        if not res or not res.get("best_model"):
            continue
        best = res["best_model"]
        t = res["models"][best]["test"]
        rows.append({"Experiment": config.EXPERIMENTS[exp_id]["short"], "Best model": best,
                     "Accuracy": t["accuracy"], "Precision": t["precision"], "Recall": t["recall"],
                     "F1": t["f1"], "F1 (macro)": t["f1_macro"], "ROC-AUC": t["roc_auc"]})
    return pd.DataFrame(rows)


def render() -> None:
    st.title("Model Insights")
    exp_id = st.selectbox("Experiment", config.EXPERIMENT_ORDER,
                          format_func=lambda e: config.EXPERIMENTS[e]["name"])
    results = data.load_saved_results(exp_id)
    if not results:
        st.warning("No saved results yet. Run `python train.py` in the project folder first.")
        return

    tab_perf, tab_imp, tab_dur, tab_lim = st.tabs(
        ["Performance", "Feature importance", "Duration impact", "Limitations & interpretation"])

    with tab_perf:
        names = list(results["models"])
        default = names.index(results["best_model"]) if results["best_model"] in names else 0
        model = st.selectbox("Model", names, index=default)
        res = results["models"][model]
        c1, c2 = st.columns([1, 1])
        with c1:
            styles.show_fig(evaluation.plot_confusion_matrix(res["confusion_matrix"], f"{model}"))
        with c2:
            report = pd.DataFrame(res["classification_report"]).T
            st.write("**Classification report (test set)**")
            st.dataframe(report.style.format("{:.3f}"))
            st.caption("precision = of the titles predicted as a class, how many really are; recall = of the real "
                       "titles of a class, how many were found; f1 = balance of the two; support = number of titles.")
        st.write("**Model comparison**")
        table = evaluation.build_comparison_table(results)
        styles.show_fig(evaluation.plot_prf_comparison(table))

    with tab_imp:
        native = data.load_importance("native", exp_id)
        perm = data.load_importance("permutation", exp_id)
        st.caption(f"Importance is computed for the best model of this experiment: **{results['best_model']}**.")
        if perm is not None:
            st.write("**Permutation importance (works for any model)** - how much macro-F1 drops on the test set "
                     "when one input column is shuffled.")
            styles.show_fig(evaluation.plot_importance(perm, "importance_mean", title="Permutation importance (drop in macro F1)"))
        if native is not None:
            kind = native["kind"].iloc[0]
            st.write(f"**Native importance ({kind})** - per encoded feature, after one-hot / scaling.")
            styles.show_fig(evaluation.plot_importance(native, "importance", title=f"Native importance ({kind})"))
        else:
            st.info("The best model has no native importance; permutation importance above is used instead.")
        st.caption("Importance describes what the model relies on, not what causes a title to be a Movie or TV Show.")

    with tab_dur:
        summary = _best_summary()
        if len(summary) < 2:
            st.info("Train at least two experiments (python train.py) to compare them.")
        else:
            st.write("**Best model of each experiment (test set)**")
            st.dataframe(summary.style.format({c: "{:.4f}" for c in summary.columns[2:]}), hide_index=True)
            styles.show_fig(evaluation.plot_experiment_comparison(summary))
            by = {r["Experiment"][0]: r for r in summary.to_dict("records")}
            if "A" in by and "B" in by:
                st.markdown(f"- Adding **duration** (A to B) changes macro-F1 from **{by['A']['F1 (macro)']:.4f}** "
                            f"to **{by['B']['F1 (macro)']:.4f}**. Duration is a direct proxy for the target "
                            "('90 min' = Movie, '2 Seasons' = TV Show).")
            if "A" in by and "C" in by:
                st.markdown(f"- Removing **genre** as well (A to C) changes macro-F1 from **{by['A']['F1 (macro)']:.4f}** "
                            f"to **{by['C']['F1 (macro)']:.4f}**. Genre labels such as 'TV Dramas' or 'International Movies' "
                            "also leak the answer.")
            if "C" in by:
                st.markdown(f"- Model C is the most honest test of 'plain' metadata: macro-F1 **{by['C']['F1 (macro)']:.4f}**.")
        leak = data.load_leakage()
        if leak:
            st.write("**Leakage investigation (from the data itself)**")
            for line in leak["summary_lines"]:
                st.markdown(f"- {line}")

    with tab_lim:
        st.markdown("""
- **Near-perfect scores are not magic.** In Models A and B the target is almost written into the input
  (genre names, duration units). High accuracy there says little about real-world skill.
- **Model C still scores well mainly because of the director field**: most TV Shows in this dataset have no
  director listed, while almost all Movies do. That is a data-collection pattern, not a rule of Netflix.
- **One snapshot of the catalogue.** The data is a single export; new titles or a different region may behave differently.
- **Rare and unseen values** (directors, countries, genres) are grouped or ignored, so predictions for them rely on the other fields.
- **Probabilities are estimates** produced by the model and are not calibrated guarantees.
- **Correlation, not causation.** Feature importance shows what the model uses, not why a title is a Movie or a TV Show.
- **Test set size** (1,758 rows) means tiny differences between models (for example 0.1%) are not meaningful.
""")
