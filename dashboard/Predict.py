"""Prediction page. Run from the repo root: streamlit run dashboard/Predict.py"""
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.title("Predict tomorrow's readiness")
st.write("Fill in today's report. In this data, higher scores appear to "
         "mean better, also for soreness, fatigue and stress.")

with st.form("report"):
    player = st.text_input("Player code (optional)", max_chars=100)

    left, right = st.columns(2)
    day = {
        "readiness": left.slider("Readiness today", 1, 10, 7),
        "fatigue": left.slider("Fatigue score", 1, 5, 3),
        "mood": left.slider("Mood score", 1, 5, 3),
        "stress": left.slider("Stress score", 1, 5, 3),
        "soreness": left.slider("Soreness score", 1, 5, 3),
        "previous_soreness": right.slider("Soreness score, last report", 1, 5, 3),
        "sleep_quality": right.slider("Sleep quality score", 1, 5, 3),
        "sleep_duration": right.number_input("Hours slept", 0.0, 24.0, 8.0, 0.5),
        "daily_load": right.number_input("Training load today", 0.0, 5000.0, 350.0),
        "load_7d_avg": right.number_input(
            "Average daily load, last 7 days", 0.0, 5000.0, 350.0),
    }
    clicked = st.form_submit_button("Predict")

if clicked:
    try:
        response = requests.post(
            f"{API_URL}/predict", json={"player": player or None, **day}, timeout=10
        )
        response.raise_for_status()
    except requests.RequestException:
        st.error("The prediction API did not answer. Is it running?")
        st.stop()

    answer = response.json()
    st.metric("Readiness tomorrow (1-10)", answer["readiness_tomorrow"])

    if answer["reasons"]:
        st.warning("Low readiness expected. What pulls the prediction down:")
        for reason in answer["reasons"]:
            st.write("-", reason)
        st.caption("This explains the model. It is not medical advice.")

    if not answer["saved"]:
        st.caption("This prediction was not saved: no database connection.")
