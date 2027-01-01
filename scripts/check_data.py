import sys

import pandas as pd

INPUT = "data/clean/wellness_daily.csv"

# Allowed lowest and highest value for each column
LIMITS = {
    "readiness": (1, 10),
    "fatigue": (1, 5),
    "mood": (1, 5),
    "soreness": (1, 5),
    "stress": (1, 5),
    "sleep_quality": (1, 5),
    "sleep_duration": (0, 24),
    "daily_load": (0, 5000),
}


def find_problems(data):
    """Return a list of problems. An empty list means the data is good."""
    problems = []

    missing = int(data.isna().sum().sum())
    if missing > 0:
        problems.append(f"{missing} empty cells")

    duplicates = int(data.duplicated(["player", "date"]).sum())
    if duplicates > 0:
        problems.append(f"{duplicates} duplicate player days")

    for column, (low, high) in LIMITS.items():
        values = data[column].dropna()
        bad = int((~values.between(low, high)).sum())
        if bad > 0:
            problems.append(f"{bad} values in {column} outside {low}-{high}")

    return problems


if __name__ == "__main__":
    problems = find_problems(pd.read_csv(INPUT))

    if problems:
        print("Data check FAILED")
        for problem in problems:
            print("-", problem)
        sys.exit(1)

    print("Data check passed")
