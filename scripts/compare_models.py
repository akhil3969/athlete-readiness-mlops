"""Compare the baseline, random forest and gradient boosting."""
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from model_tools import FEATURES, TARGET, load_data, score

# The last months of the training data are used to choose settings.
# The test set is never used for that, only for the final comparison.
VALID_START = "2021-06-01"

# Settings to try for each model
FOREST_LEAVES = [5, 20, 50]
BOOSTING_RATES = [0.02, 0.05, 0.1]


def make_forest(leaf):
    return RandomForestRegressor(
        n_estimators=200, min_samples_leaf=leaf, random_state=42, n_jobs=-1
    )


def make_boosting(rate):
    # early_stopping=False: always build the same number of trees (200)
    return HistGradientBoostingRegressor(
        learning_rate=rate, max_iter=200, max_leaf_nodes=15,
        early_stopping=False, random_state=42
    )


def choose_setting(make_model, settings, train):
    """Try each setting on the validation months and keep the lowest MAE."""
    older = train[train["date"] < VALID_START]
    newer = train[train["date"] >= VALID_START]
    results = {}
    for setting in settings:
        model = make_model(setting).fit(older[FEATURES], older[TARGET])
        results[setting] = score(newer[TARGET], model.predict(newer[FEATURES]))
        print(f"  setting {setting}: validation {results[setting]}")
    return min(results, key=lambda setting: results[setting]["mae"])


def compare():
    """Return the trained models and a table of their test scores."""
    train, test = load_data()

    print("Random forest (smallest leaf size)")
    leaf = choose_setting(make_forest, FOREST_LEAVES, train)
    print("Gradient boosting (learning rate)")
    rate = choose_setting(make_boosting, BOOSTING_RATES, train)

    # Train again on all the training rows with the chosen settings
    models = {
        "random_forest": make_forest(leaf).fit(train[FEATURES], train[TARGET]),
        "gradient_boosting": make_boosting(rate).fit(train[FEATURES], train[TARGET]),
    }

    scores = {"baseline": score(test[TARGET], test["readiness"])}
    for name, model in models.items():
        scores[name] = score(test[TARGET], model.predict(test[FEATURES]))

    table = pd.DataFrame(scores).T.sort_values("mae")
    return models, table


if __name__ == "__main__":
    models, table = compare()
    print("\nTest set results (lower is better)")
    print(table)
