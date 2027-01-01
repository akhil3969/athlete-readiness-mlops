from pathlib import Path

import pandas as pd

SOURCE = Path("data/source/subjective/subjective")
OUTPUT = Path("data/clean/wellness_daily.csv")

WELLNESS = ["readiness", "fatigue", "mood", "soreness", "stress",
            "sleep_quality", "sleep_duration"]


def load_long(path, name):
    """Turn one wide file into rows of date, player and score."""
    df = pd.read_csv(path)
    df = df.rename(columns={df.columns[0]: "date"})
    return df.melt(id_vars="date", var_name="player", value_name=name)


data = load_long(SOURCE / "training-load" / "daily_load.csv", "daily_load")

for name in WELLNESS:
    table = load_long(SOURCE / "wellness" / f"{name}.csv", name)
    data = data.merge(table, on=["date", "player"])

data["date"] = pd.to_datetime(data["date"], format="%d.%m.%Y")
print("Rows before:", len(data))

data = data.dropna(subset=WELLNESS)
data = data.sort_values(["player", "date"])
print("Rows after:", len(data))

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
data.to_csv(OUTPUT, index=False)
print("Saved:", OUTPUT)
