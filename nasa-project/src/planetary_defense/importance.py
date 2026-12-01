"""Permutation feature importance of the PHA classifiers."""

import pandas as pd
from sklearn.inspection import permutation_importance

from . import config as C
from .features import feature_columns

N_REPEATS = 10


def permutation_ranking(model, test: pd.DataFrame, feature_set: str = C.CHOSEN_SET) -> pd.DataFrame:
    """Drop in PR-AUC on the test set when each input is shuffled (mean and std over 10 repeats), sorted."""
    features = feature_columns(feature_set)
    imp = permutation_importance(model, test[features], test[C.TARGET].astype(int), scoring="average_precision",
                                 n_repeats=N_REPEATS, random_state=C.RANDOM_STATE, n_jobs=-1)
    return (pd.DataFrame({"feature": features, "importance": imp.importances_mean, "std": imp.importances_std})
            .sort_values("importance", ascending=False))


def importance_report(models: dict, test: pd.DataFrame) -> dict:
    """{"models": {name: [{feature, importance, std}, ...]}} for every classifier (`models`: name -> pipeline)."""
    return {"method": "permutation importance on the test set, drop in PR-AUC (average precision)",
            "n_repeats": N_REPEATS, "test_size": int(len(test)),
            "models": {name: permutation_ranking(m, test).round(4).to_dict(orient="records") for name, m in models.items()}}
