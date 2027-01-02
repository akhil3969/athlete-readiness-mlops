"""Small helpers shared by all the model scripts."""
import pandas as pd

TARGET = "readiness_tomorrow"


def load_data():
    """Read the training rows (older dates) and test rows (newer dates)."""
    train = pd.read_csv("data/clean/train.csv", parse_dates=["date"])
    test = pd.read_csv("data/clean/test.csv", parse_dates=["date"])
    return train, test


def score(real, predicted):
    """Return the two error numbers. Lower is better for both."""
    error = real - predicted
    mae = error.abs().mean()            # average size of the mistake
    rmse = (error ** 2).mean() ** 0.5   # punishes big mistakes more
    return {"mae": round(float(mae), 3), "rmse": round(float(rmse), 3)}
