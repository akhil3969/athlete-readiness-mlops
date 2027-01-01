import pandas as pd

FILE = "data/source/subjective/subjective/wellness/readiness.csv"

df = pd.read_csv(FILE)
scores = df.drop(columns="Readiness Data")

days = scores.shape[0]
players = scores.shape[1]
reports = scores.count().sum()
missing = 1 - reports / (days * players)

print("Days:", days)
print("Players:", players)
print("Reports:", reports)
print(f"Missing: {missing:.1%}")
print("Lowest score:", scores.min().min())
print("Highest score:", scores.max().max())
