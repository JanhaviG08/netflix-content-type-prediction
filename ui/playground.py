"""D. Prediction playground."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import streamlit as st

import config
import model_io
import predict
import preprocessing
from ui import data, styles

NONE_OPT = "(not provided)"
OTHER_OPT = "Other (type below)"


@st.cache_data(show_spinner=False)
def _genre_options() -> list[str]:
    _, _, clean, _ = data.load_prepared()
    genres = {g.strip() for s in clean["listed_in"].dropna() for g in s.split(",") if g.strip()}
    return sorted(genres)


def _apply_example(name: str, countries: list[str], ratings: list[str], genres: list[str]) -> None:
    """Callback: copy an example into the widget state."""
    ex = predict.EXAMPLES[name]
    ss = st.session_state
    ss["pg_director"] = ex["director"]
    country = ex["country"]
    ss["pg_country_choice"] = country if country in countries else (OTHER_OPT if country else NONE_OPT)
    ss["pg_country_other"] = "" if country in countries else country
    ss["pg_year"] = int(ex["release_year"]) if ex.get("release_year") else 2018
    ss["pg_rating"] = ex["rating"] if ex["rating"] in ratings else NONE_OPT
    chosen = [g.strip() for g in ex["listed_in"].split(",") if g.strip()]
    ss["pg_genres"] = [g for g in chosen if g in genres]
    ss["pg_genre_other"] = ", ".join(g for g in chosen if g not in genres)
    ss["pg_use_date"] = bool(ex["date_added"])
    if ex["date_added"]:
        ss["pg_date"] = dt.date.fromisoformat(ex["date_added"])
    minutes, seasons = preprocessing.parse_duration(ex["duration"]) if ex["duration"] else (np.nan, np.nan)
    if not np.isnan(minutes):
        ss["pg_dur_kind"], ss["pg_dur_val"] = "Minutes", int(minutes)
    elif not np.isnan(seasons):
        ss["pg_dur_kind"], ss["pg_dur_val"] = "Seasons", int(seasons)
    else:
        ss["pg_dur_kind"], ss["pg_dur_val"] = "Not provided", 1


def render() -> None:
    st.title("Prediction Playground")
    st.caption("Enter metadata for a title and the saved model estimates whether it is a Movie or a TV Show.")

    exp_id = st.selectbox("Model / experiment", config.EXPERIMENT_ORDER,
                          index=config.EXPERIMENT_ORDER.index(config.DEFAULT_EXPERIMENT),
                          format_func=lambda e: config.EXPERIMENTS[e]["name"])
    try:
        artifact = data.get_artifact(exp_id)
    except model_io.ModelLoadError as exc:
        st.error(str(exc))
        return
    st.markdown(f'Selected model: <span class="badge">{artifact["model_name"]}</span> '
                f'<span class="badge">{artifact["experiment_name"]}</span>', unsafe_allow_html=True)
    if exp_id in ("A", "B"):
        styles.note("Genre labels (and duration, in Model B) almost give the answer away, so these models are "
                    "very accurate for a trivial reason. Try Model C to see the harder, more honest task.", warn=True)

    known = artifact.get("known_categories", {})
    countries = known.get("country_primary", [])
    ratings = known.get("rating", [])
    genres = _genre_options()

    st.subheader("Examples")
    ex_cols = st.columns(len(predict.EXAMPLES))
    for col, name in zip(ex_cols, predict.EXAMPLES):
        with col:
            st.button(name, key=f"ex_{name}", on_click=_apply_example, args=(name, countries, ratings, genres))

    st.subheader("Title metadata")
    c1, c2 = st.columns(2)
    with c1:
        director = st.text_input("Director (optional, comma separated)", key="pg_director")
        country_choice = st.selectbox("Country", [NONE_OPT] + countries + [OTHER_OPT], key="pg_country_choice")
        country_other = ""
        if country_choice == OTHER_OPT:
            country_other = st.text_input("Country name", key="pg_country_other")
        year = st.number_input("Release year", 1900, dt.date.today().year + 5, 2018, key="pg_year")
        rating = st.selectbox("Maturity rating", [NONE_OPT] + ratings, key="pg_rating")
    with c2:
        picked = st.multiselect("Genre / category", genres, key="pg_genres")
        genre_other = st.text_input("Other genres (comma separated, optional)", key="pg_genre_other")
        use_date = st.checkbox("I know the date added to Netflix", key="pg_use_date")
        date_added = st.date_input("Date added", dt.date(2020, 1, 1), key="pg_date", disabled=not use_date)
        dur_kind = st.radio("Duration (optional)", ["Not provided", "Minutes", "Seasons"], horizontal=True, key="pg_dur_kind")
        dur_val = st.number_input("Duration value", 1, 600, 90, key="pg_dur_val", disabled=dur_kind == "Not provided")

    country = "" if country_choice == NONE_OPT else (country_other if country_choice == OTHER_OPT else country_choice)
    genre_text = ", ".join(picked + ([genre_other] if genre_other.strip() else []))
    duration = "" if dur_kind == "Not provided" else (f"{int(dur_val)} min" if dur_kind == "Minutes" else f"{int(dur_val)} Seasons")
    raw_input = {
        "director": director, "country": country, "release_year": year,
        "rating": "" if rating == NONE_OPT else rating, "listed_in": genre_text,
        "date_added": date_added.isoformat() if use_date else "", "duration": duration,
    }

    if st.button("Predict", type="primary"):
        try:
            result = predict.predict_one(raw_input, artifact)
        except predict.InputValidationError as exc:
            st.error(f"Invalid input: {exc}")
            return
        except (ValueError, KeyError) as exc:  # unexpected model/data mismatch
            st.error(f"The prediction could not be made: {exc}")
            return
        left, right = st.columns([1, 1])
        with left:
            st.markdown(f'<div class="result"><div>Predicted content type</div><div class="big">{result["label"]}</div>'
                        f'<div class="badge">{result["model_name"]}</div></div>', unsafe_allow_html=True)
        with right:
            if result["probabilities"]:
                st.write("**Estimated class probabilities**")
                for name, p in result["probabilities"].items():
                    st.progress(float(p), text=f"{name}: {p:.1%}")
            else:
                st.write("This model does not provide probabilities.")
        for w in result["warnings"]:
            styles.note(w, warn=True)
        st.caption("Probabilities are model estimates based on patterns in this dataset, not guaranteed outcomes.")
        with st.expander("Cleaned input used by the model"):
            st.json(result["cleaned_input"])
