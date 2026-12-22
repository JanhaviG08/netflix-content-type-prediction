"""Streamlit dashboard entry point.  Start with:  streamlit run app.py"""
from __future__ import annotations

import streamlit as st

# set_page_config must be the first Streamlit call.
st.set_page_config(page_title="Netflix Content Type Prediction", page_icon=":bar_chart:", layout="wide")

import model_io  # noqa: E402
import preprocessing  # noqa: E402
from ui import explorer, home, insights, playground, styles, training  # noqa: E402

PAGES = {
    "Home Dashboard": home.render,
    "Data Explorer": explorer.render,
    "Model Training & Comparison": training.render,
    "Prediction Playground": playground.render,
    "Model Insights": insights.render,
}


def main() -> None:
    styles.inject_css()
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Go to", list(PAGES), label_visibility="collapsed")
    st.sidebar.caption("Independent academic project for Auspify Technologies. "
                       "Not affiliated with or endorsed by Netflix.")
    try:
        PAGES[page]()
    except FileNotFoundError as exc:
        st.error(str(exc))
    except (preprocessing.DataValidationError, model_io.ModelLoadError) as exc:
        st.error(str(exc))


main()
