"""Prediction API. Run from the repo root: uvicorn api.main:app"""
import json

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from scripts.check_data import LIMITS

model = joblib.load("models/model.joblib")
with open("models/model_info.json") as file:
    info = json.load(file)

app = FastAPI(title="Athlete Readiness API")


def limited(column):
    """A required number that must stay inside the limits in check_data.py."""
    low, high = LIMITS[column]
    return Field(ge=low, le=high)


class PlayerDay(BaseModel):
    """One player's report for today. Higher scores mean better."""
    readiness: int = limited("readiness")
    fatigue: int = limited("fatigue")
    mood: int = limited("mood")
    soreness: int = limited("soreness")
    previous_soreness: int = limited("soreness")  # from the last report
    stress: int = limited("stress")
    sleep_quality: int = limited("sleep_quality")
    sleep_duration: float = limited("sleep_duration")
    daily_load: float = limited("daily_load")
    load_7d_avg: float = limited("daily_load")


def make_features(day):
    """Build the same inputs as build_features.py, in the order of training."""
    values = day.model_dump()
    values["sleep_debt"] = round(max(8 - day.sleep_duration, 0), 2)
    values["soreness_change"] = day.soreness - day.previous_soreness
    return pd.DataFrame([values])[info["features"]]


@app.get("/health")
def health():
    return {"status": "ok", "model": info["model"]}


@app.post("/predict")
def predict(day: PlayerDay):
    prediction = float(model.predict(make_features(day))[0])
    prediction = min(max(prediction, 1), 10)  # stay on the 1-10 scale
    return {"readiness_tomorrow": round(prediction, 1)}
