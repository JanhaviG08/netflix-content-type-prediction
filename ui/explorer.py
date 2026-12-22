"""B. Data explorer."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import config
import evaluation
import preprocessing
from ui import data, styles


def render() -> None:
    st.title("Data Explorer")
    raw = data.load_raw()
    view = raw.copy()
    view["director"] = view["director"]  # original values (placeholders visible on purpose)

    with st.sidebar.expander("Data filters", expanded=True):
        types = st.multiselect("Type", config.CLASS_NAMES, default=config.CLASS_NAMES)
        top_countries = view["country"].value_counts().head(40).index.tolist()
        countries = st.multiselect("Country (top 40)", top_countries)
        ratings = st.multiselect("Rating", sorted(view["rating"].unique()))
        years = view["release_year"].dropna()
        lo, hi = int(years.min()), int(years.max())
        year_range = st.slider("Release year", lo, hi, (lo, hi))
        hide_missing_director = st.checkbox("Only rows with a known director", value=False)
    query = st.text_input("Search title / director / genre", placeholder="e.g. Spielberg, anime, crime ...")

    mask = view["type"].isin(types) & view["release_year"].between(*year_range)
    if countries:
        mask &= view["country"].isin(countries)
    if ratings:
        mask &= view["rating"].isin(ratings)
    if hide_missing_director:
        mask &= ~view["director"].str.strip().str.lower().isin(config.PLACEHOLDERS)
    if query.strip():
        q = query.strip()
        mask &= (view["title"].str.contains(q, case=False, regex=False)
                 | view["director"].str.contains(q, case=False, regex=False)
                 | view["listed_in"].str.contains(q, case=False, regex=False))
    filtered = view[mask]

    tab_data, tab_target, tab_missing, tab_stats = st.tabs(
        ["Dataset preview", "Target distribution", "Missing values", "Summary statistics"])
    with tab_data:
        st.caption(f"Showing {len(filtered):,} of {len(view):,} rows (original values; 'Not Given' = placeholder).")
        st.dataframe(filtered.head(1000), hide_index=True)
        if len(filtered) > 1000:
            st.caption("Only the first 1,000 matching rows are displayed.")
    with tab_target:
        counts = filtered["type"].value_counts().to_dict()
        if counts:
            c1, c2 = st.columns(2)
            with c1:
                styles.show_fig(evaluation.plot_class_distribution(counts, "Class distribution (filtered)"))
            with c2:
                st.write(pd.DataFrame({"count": counts, "share": {k: v / len(filtered) for k, v in counts.items()}})
                         .style.format({"share": "{:.1%}"}))
                st.caption("Imbalance matters: use precision, recall and F1, not only accuracy.")
        else:
            st.info("No rows match the current filters.")
    with tab_missing:
        placeholder_missing = {}
        for col in ["director", "country", "date_added", "rating", "duration", "listed_in"]:
            normalized = preprocessing.normalize_text_series(filtered[col])
            placeholder_missing[col] = int(normalized.isna().sum())
        series = pd.Series(placeholder_missing)
        if len(filtered):
            styles.show_fig(evaluation.plot_missing_values(series, len(filtered)))
        st.dataframe(series.rename("missing (incl. 'Not Given')").to_frame())
    with tab_stats:
        st.write("**Numeric columns**")
        st.dataframe(filtered[["release_year"]].describe().T)
        st.write("**Text columns**")
        st.dataframe(filtered[["type", "director", "country", "rating", "duration", "listed_in"]]
                     .describe(include="object").T)
