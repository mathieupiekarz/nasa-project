"""Permutation feature importance of the three PHA classifiers, for the Streamlit app and its LLM assistant.

Run from the repository root (no raw data or notebook needed, only versioned files):

    uv run python nasa-project/src/export_feature_importance.py

Input:  models/*.joblib, models/metadata.json, data/neo_catalogue.csv.gz (rows with split == "test")
Output: models/feature_importance.json

Method: for each model and each input variable, the values of that variable are shuffled across the
test asteroids, which breaks its link with the target. The drop in PR-AUC (average precision) measures
how much the model relies on it. Repeated 10 times; mean and standard deviation are saved.
The models are only loaded, never retrained, so the benchmark numbers of the app do not change.
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.inspection import permutation_importance

REPO_DIR = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_DIR / "models"
DATA_DIR = REPO_DIR / "data"
N_REPEATS = 10


def main() -> None:
    meta = json.loads((MODELS_DIR / "metadata.json").read_text())
    features = meta["features"]["numeric"] + meta["features"]["categorical"]
    catalogue = pd.read_csv(DATA_DIR / "neo_catalogue.csv.gz", low_memory=False)
    test = catalogue[catalogue["split"] == "test"]
    X, y = test[features], test[meta["target"]].astype(int)

    result = {"method": "permutation importance on the test set, drop in PR-AUC (average precision)",
              "n_repeats": N_REPEATS, "test_size": int(len(test)), "models": {}}
    for name, info in meta["models"].items():
        model = joblib.load(MODELS_DIR / info["file"])
        imp = permutation_importance(model, X, y, scoring="average_precision", n_repeats=N_REPEATS,
                                     random_state=meta.get("random_state", 42), n_jobs=-1)
        ranking = (pd.DataFrame({"feature": features, "importance": imp.importances_mean,
                                 "std": imp.importances_std})
                   .sort_values("importance", ascending=False))
        result["models"][name] = ranking.round(4).to_dict(orient="records")
        print(f"\n{name}\n{ranking.round(4).to_string(index=False)}")

    (MODELS_DIR / "feature_importance.json").write_text(json.dumps(result, indent=2))
    print(f"\nSaved {MODELS_DIR / 'feature_importance.json'}")


if __name__ == "__main__":
    main()
