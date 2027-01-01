import pandas as pd

INPUT = "data/clean/features.csv"
TEST_START = "2021-09-01"

data = pd.read_csv(INPUT, parse_dates=["date"])

# Train on the past and test on later dates, like real use
train = data[data["date"] < TEST_START]
test = data[data["date"] >= TEST_START]

train.to_csv("data/clean/train.csv", index=False)
test.to_csv("data/clean/test.csv", index=False)

print("Train rows:", len(train))
print("Test rows:", len(test))
print(f"Test share: {len(test) / len(data):.0%}")
