from pathlib import Path

import pandas as pd

INPUT = Path("data/clean/wellness_daily.csv")
OUTPUT = Path("data/clean/features.csv")

data = pd.read_csv(INPUT, parse_dates=["date"])
data = data.sort_values(["player", "date"]).reset_index(drop=True)

# Average training load over the last 7 days, including today
rolling = data.set_index("date").groupby("player")["daily_load"].rolling("7D")
data["load_7d_avg"] = rolling.mean().round(1).to_numpy()

# Hours slept below 8 (0 if the player slept 8 hours or more)
data["sleep_debt"] = (8 - data["sleep_duration"]).clip(lower=0).round(2)

# Change in soreness score since the player's last report
data["soreness_change"] = data.groupby("player")["soreness"].diff()

# The answer the model must learn: readiness on the next calendar day
tomorrow = data[["player", "date", "readiness"]].copy()
tomorrow["date"] = tomorrow["date"] - pd.Timedelta(days=1)
tomorrow = tomorrow.rename(columns={"readiness": "readiness_tomorrow"})

data = data.merge(tomorrow, on=["player", "date"])
data = data.dropna()

data.to_csv(OUTPUT, index=False)
print("Rows:", len(data))
print("Columns:", len(data.columns))
print("Saved:", OUTPUT)
