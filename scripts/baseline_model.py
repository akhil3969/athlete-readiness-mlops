"""Simplest possible guess: tomorrow's readiness = today's readiness."""
from model_tools import TARGET, load_data, score

train, test = load_data()

# No training needed. A real model must beat this to be useful.
result = score(test[TARGET], test["readiness"])

print("Test rows:", len(test))
print("Baseline MAE:", result["mae"])
print("Baseline RMSE:", result["rmse"])
