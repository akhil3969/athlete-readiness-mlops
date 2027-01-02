"""Random forest: the average answer of many decision trees."""
from sklearn.ensemble import RandomForestRegressor

from model_tools import FEATURES, TARGET, load_data, score

train, test = load_data()

# min_samples_leaf=20: each final answer uses at least 20 rows,
# so the trees do not memorise single players' days.
# random_state=42: the same result every time we run it.
model = RandomForestRegressor(
    n_estimators=200, min_samples_leaf=20, random_state=42, n_jobs=-1
)
model.fit(train[FEATURES], train[TARGET])

result = score(test[TARGET], model.predict(test[FEATURES]))
print("Random forest MAE:", result["mae"])
print("Random forest RMSE:", result["rmse"])

print("\nMost used inputs:")
importance = sorted(zip(model.feature_importances_, FEATURES), reverse=True)
for value, name in importance[:5]:
    print(f"- {name}: {value:.2f}")
