"""Save the model with the lowest test MAE, and a small file describing it."""
import json
import sys
from pathlib import Path

import joblib

from compare_models import compare
from model_tools import FEATURES

FOLDER = Path("models")

models, table = compare()
print(table)

best = table.index[0]   # the table is sorted, so the first row is the best
if best == "baseline":
    sys.exit("The baseline won, so there is no trained model to save.")

info = {
    "model": best,
    "features": FEATURES,
    "test_scores": table.to_dict(orient="index"),
}

FOLDER.mkdir(exist_ok=True)
joblib.dump(models[best], FOLDER / "model.joblib")
(FOLDER / "model_info.json").write_text(json.dumps(info, indent=2) + "\n")
print("Saved:", best)
