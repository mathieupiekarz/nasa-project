"""PHA classifiers (decision tree, Random Forest, neural network), 99%-recall threshold and evaluation."""

import copy

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score, log_loss,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from . import config as C
from .features import classification_preprocessor, feature_columns

RF_GRID = {"model__min_samples_leaf": [5, 20, 50], "model__max_features": ["sqrt", 0.6]}
RULE_NAME = "Rule: crosses Earth's orbit"


# ---------------------------------------------------------------------------
# Threshold and surveillance workload
# ---------------------------------------------------------------------------
def threshold_for_recall(y_true, proba, target: float = C.RECALL_TARGET) -> float:
    """Highest threshold that still catches at least `target` of the PHAs."""
    pos = np.sort(np.asarray(proba)[np.asarray(y_true) == 1])[::-1]
    return float(pos[int(np.ceil(target * len(pos))) - 1])


def workload_curve(y_true, proba):
    """For each share of the catalogue under surveillance (objects sorted by score), the recall obtained."""
    order = np.argsort(-np.asarray(proba))
    hits = np.asarray(y_true)[order]
    share = np.arange(1, len(hits) + 1) / len(hits)
    return share, np.cumsum(hits) / hits.sum()


def workload_at_recall(y_true, proba, target: float) -> float:
    share, recall = workload_curve(y_true, proba)
    return float(share[np.searchsorted(recall, target)])


def crosses_earth_orbit(df: pd.DataFrame) -> pd.Series:
    """Expert rule without learning: perihelion q <= 1.05 AU and aphelion ad >= 0.95 AU."""
    return (df["q"] <= 1.05) & (df["ad"] >= 0.95)


def classification_metrics(y_true, proba, threshold: float) -> dict:
    pred = np.asarray(proba) >= threshold
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    return {
        "threshold": float(threshold),
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "missed_pha": int(cm[1, 0]),
        "share_monitored": float(pred.mean()),
        "confusion_matrix": cm.tolist(),
    }


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def cv_splitter() -> StratifiedKFold:
    return StratifiedKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)


def pipe(feature_set: str, model) -> Pipeline:
    return Pipeline([("prep", classification_preprocessor(feature_set)), ("model", model)])


def decision_tree(feature_set: str = C.CHOSEN_SET) -> Pipeline:
    return pipe(feature_set, DecisionTreeClassifier(max_depth=5, min_samples_leaf=50, class_weight="balanced",
                                                    random_state=C.RANDOM_STATE))


def grid_search_forest(feature_set: str, train: pd.DataFrame) -> GridSearchCV:
    """Random Forest tuned by 5-fold grid search on PR-AUC (training set only)."""
    grid = GridSearchCV(
        pipe(feature_set, RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample",
                                                 n_jobs=-1, random_state=C.RANDOM_STATE)),
        param_grid=RF_GRID, cv=cv_splitter(), scoring="average_precision", n_jobs=1)
    return grid.fit(train[feature_columns(feature_set)], train[C.TARGET].astype(int))


def out_of_fold(model, feature_set: str, train: pd.DataFrame) -> np.ndarray:
    """Cross-validated scores of the training objects (each one scored by a model that did not see it)."""
    return cross_val_predict(clone(model), train[feature_columns(feature_set)], train[C.TARGET].astype(int),
                             cv=cv_splitter(), method="predict_proba")[:, 1]


def train_mlp(train: pd.DataFrame, feature_set: str = C.CHOSEN_SET):
    """Neural network (64 -> 32 ReLU) trained epoch by epoch with early stopping on a 20% validation split.

    Returns the fitted Pipeline (weights of the best epoch), its 99%-recall threshold (chosen on the validation
    split) and the loss history."""
    X, y = train[feature_columns(feature_set)], train[C.TARGET].astype(int)
    X_fit, X_val, y_fit, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=C.RANDOM_STATE)
    prep = classification_preprocessor(feature_set).fit(X_fit)
    Xf, Xv = prep.transform(X_fit), prep.transform(X_val)
    mlp = MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", alpha=1e-3, learning_rate_init=1e-3,
                        batch_size=256, shuffle=True, random_state=C.RANDOM_STATE)
    history = {"epoch": [], "train_loss": [], "val_loss": [], "val_pr_auc": []}
    best, best_loss, waited, best_epoch = None, np.inf, 0, 0
    for epoch in range(1, C.MLP_EPOCHS + 1):
        mlp.partial_fit(Xf, y_fit, classes=[0, 1])
        p_fit, p_val = mlp.predict_proba(Xf)[:, 1], mlp.predict_proba(Xv)[:, 1]
        val_loss = log_loss(y_val, p_val)
        history["epoch"].append(epoch)
        history["train_loss"].append(log_loss(y_fit, p_fit))
        history["val_loss"].append(val_loss)
        history["val_pr_auc"].append(average_precision_score(y_val, p_val))
        if val_loss < best_loss - 1e-5:
            best, best_loss, waited, best_epoch = copy.deepcopy(mlp), val_loss, 0, epoch
        else:
            waited += 1
            if waited >= C.MLP_PATIENCE:
                break
    history["best_epoch"] = best_epoch
    model = Pipeline([("prep", prep), ("model", best)])
    return model, threshold_for_recall(y_val, best.predict_proba(Xv)[:, 1]), history


def leakage_audit(train: pd.DataFrame) -> pd.DataFrame:
    """Same Random Forest and same 5-fold CV on three feature sets: forbidden (H + MOID), orbit, orbit + observation.

    A PR-AUC close to 1 with H and MOID proves the label is the official rule (leakage)."""
    from sklearn.model_selection import cross_validate

    from .features import make_preprocessor

    sets = {"Forbidden: H + MOID": (C.LEAKY_FEATURES, []), **C.FEATURE_SETS}
    rows = []
    for name, (num, cat) in sets.items():
        model = Pipeline([("prep", make_preprocessor(num, cat)),
                          ("model", RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced",
                                                           n_jobs=-1, random_state=C.RANDOM_STATE))])
        scores = cross_validate(model, train[num + cat], train[C.TARGET], cv=cv_splitter(),
                                scoring={"recall": "recall", "precision": "precision", "F1": "f1",
                                         "PR-AUC": "average_precision"})
        rows.append({"feature set": name, **{m: scores[f"test_{m}"].mean() for m in ["recall", "precision", "F1", "PR-AUC"]}})
    return pd.DataFrame(rows).set_index("feature set")


def grid_table(grid: GridSearchCV) -> pd.DataFrame:
    """Readable summary of a grid search (one row per parameter combination, best first)."""
    params = [c for c in grid.cv_results_ if c.startswith("param_")]
    return (pd.DataFrame(grid.cv_results_)[params + ["mean_test_score", "std_test_score", "rank_test_score"]]
            .sort_values("rank_test_score"))


def compare_models_cv(train: pd.DataFrame, best_forests: dict) -> tuple[pd.DataFrame, dict]:
    """Cross-validated comparison on the training set: random, expert rule, trees and forests on both feature sets.

    Returns the comparison table and the out-of-fold scores of every candidate."""
    y = train[C.TARGET].astype(int)
    oof = {"Random": np.random.default_rng(C.RANDOM_STATE).random(len(train)),
           "Rule \"crosses Earth's orbit\"": crosses_earth_orbit(train).astype(float).to_numpy()}
    for fs in C.FEATURE_SETS:
        oof[f"Tree (depth 5) – {fs}"] = out_of_fold(decision_tree(fs), fs, train)
        oof[f"Random Forest – {fs}"] = out_of_fold(best_forests[fs], fs, train)
    rows = []
    for name, p in oof.items():
        is_rule = name.startswith("Rule")
        rows.append({
            "model": name,
            "PR-AUC": np.nan if is_rule else average_precision_score(y, p),
            "ROC-AUC": np.nan if is_rule else roc_auc_score(y, p),
            "recall": recall_score(y, p >= 0.5) if is_rule else np.nan,
            "% of catalogue monitored for 95% recall": np.nan if is_rule else workload_at_recall(y, p, 0.95) * 100,
            "% of catalogue monitored for 99% recall": np.nan if is_rule else workload_at_recall(y, p, 0.99) * 100,
            "% of catalogue flagged (rule)": p.mean() * 100 if is_rule else np.nan,
        })
    return pd.DataFrame(rows).set_index("model"), oof


def benchmark(models: dict, test: pd.DataFrame) -> dict:
    """Test-set metrics of each classifier at its 99%-recall threshold and at 0.5, plus the expert rule.

    `models` maps a name to (fitted pipeline, threshold)."""
    X, y = test[feature_columns(C.CHOSEN_SET)], test[C.TARGET].astype(int)
    out = {}
    for name, (model, thr) in models.items():
        proba = model.predict_proba(X)[:, 1]
        fpr, tpr, _ = roc_curve(y, proba)
        keep = np.unique(np.linspace(0, len(fpr) - 1, 200).astype(int))
        out[name] = {"operating": classification_metrics(y, proba, thr),
                     "default_0.5": classification_metrics(y, proba, 0.5),
                     "roc_curve": {"fpr": fpr[keep].tolist(), "tpr": tpr[keep].tolist()}}
    out[RULE_NAME] = {"operating": classification_metrics(y, crosses_earth_orbit(test).astype(float).to_numpy(), 0.5)}
    return out


def catalogue_scores(train, test, oof_chosen, oof_reference, test_chosen, test_reference, threshold) -> pd.DataFrame:
    """PHA score of every asteroid: out-of-fold score for training objects, final model for test objects."""
    scores = pd.concat([
        pd.DataFrame({"pdes": train["pdes"], "split": "train", "pha_proba": oof_chosen, "pha_proba_orbit": oof_reference}),
        pd.DataFrame({"pdes": test["pdes"], "split": "test", "pha_proba": test_chosen, "pha_proba_orbit": test_reference}),
    ], ignore_index=True)
    scores["flagged"] = scores["pha_proba"] >= threshold
    return scores
