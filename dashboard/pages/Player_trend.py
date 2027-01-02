"""Trend page: one player's real and predicted readiness over time."""
import json

import joblib
import pandas as pd
import streamlit as st

LOW_READINESS = 5  # show a warning when the prediction is below this


@st.cache_data  # do this once, not on every click
def load_days():
    """Read the test days (the model never trained on them) and predict."""
    days = pd.read_csv("data/clean/test.csv", parse_dates=["date"])
    model = joblib.load("models/model.joblib")
    with open("models/model_info.json") as file:
        features = json.load(file)["features"]
    days["predicted"] = model.predict(days[features]).round(1)
    return days


st.title("Player trend")
days = load_days()

player = st.selectbox(
    "Player", sorted(days["player"].unique()),
    format_func=lambda name: name[:14],  # the full codes are very long
)
history = days[days["player"] == player].sort_values("date")

# Warning for the last day we have for this player
last = history.iloc[-1]
text = (f"Last report {last['date']:%d %b %Y}: predicted readiness "
        f"for the next day is {last['predicted']}")
if last["predicted"] < LOW_READINESS:
    st.warning(text + " (low). Think about an easier session.")
else:
    st.success(text + ".")

st.subheader("Readiness on the next day")
chart = history.rename(
    columns={"readiness_tomorrow": "Real", "predicted": "Predicted"}
)
st.line_chart(chart, x="date", y=["Real", "Predicted"],
              color=["#3987e5", "#d95926"],
              x_label="Date of the report", y_label="Readiness (1-10)")

st.subheader("Daily training load")
st.bar_chart(history, x="date", y="daily_load",
             x_label="Date", y_label="Training load")

low_days = history[history["predicted"] < LOW_READINESS]
st.subheader(f"Days with a low prediction: {len(low_days)} of {len(history)}")
if len(low_days) > 0:
    st.dataframe(
        low_days[["date", "readiness", "predicted", "readiness_tomorrow"]],
        hide_index=True,
        column_config={"date": st.column_config.DateColumn()},
    )
