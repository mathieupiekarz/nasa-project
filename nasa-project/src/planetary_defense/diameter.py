"""Physics-guided diameter regression.

log10 D = (log10 1329 - 1/2 log10 albedo) - H/5. The H/5 part is known exactly; the model only learns the
"albedo term" r = log10 D + H/5 from H and the orbit, then the diameter is rebuilt with the exact law.
"""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from . import config as C
from .features import DIAMETER_FEATURES, diameter_preprocessor

FEATURES = DIAMETER_FEATURES
TARGET = C.DIAMETER_TARGET
FORMULA = "Catalogue formula (albedo 0.14)"
CHOSEN = "Physics-guided Random Forest"
RF_GRID = {"model__min_samples_leaf": [5, 10, 20, 40], "model__max_features": [0.3, 0.5, 1.0]}


def albedo_term(df: pd.DataFrame) -> pd.Series:
    return df[TARGET] + df["H"] / 5


def to_log_diameter(albedo_term_pred, H):
    return albedo_term_pred - H / 5


def term_to_albedo(term):
    return 10 ** (2 * (C.LOG_K - term))


def catalogue_formula(H):
    """log10 D of the catalogue: fixed albedo 0.14."""
    return np.log10(1329 / np.sqrt(C.CATALOGUE_ALBEDO)) - H / 5


def metrics(y_true, y_pred) -> dict:
    err = np.asarray(y_pred) - np.asarray(y_true)
    return {
        "RMSE (dex)": np.sqrt(np.mean(err ** 2)),
        "R²": 1 - np.sum(err ** 2) / np.sum((y_true - np.mean(y_true)) ** 2),
        "median error factor": 10 ** np.median(np.abs(err)),
        "% within ±30%": np.mean(np.abs(err) < np.log10(1.3)) * 100,
        "% off by a factor > 2": np.mean(np.abs(err) > np.log10(2)) * 100,
        "bias (dex)": np.mean(err),
    }


def cv_splitter() -> KFold:
    return KFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)


def pipe(model) -> Pipeline:
    return Pipeline([("prep", diameter_preprocessor()), ("model", model)])


def candidate_models() -> dict:
    """name -> None (catalogue formula) or (kind, pipeline); kind = "direct" (predicts log D) or "residual" (albedo term)."""
    rs = C.RANDOM_STATE
    return {
        FORMULA: None,
        "Learned mean albedo": ("residual", pipe(DummyRegressor())),
        "Direct linear": ("direct", pipe(LinearRegression())),
        "Direct tree (depth 6)": ("direct", pipe(DecisionTreeRegressor(max_depth=6, min_samples_leaf=10, random_state=rs))),
        "Physics-guided tree (depth 3)": ("residual", pipe(DecisionTreeRegressor(max_depth=3, min_samples_leaf=20, random_state=rs))),
        CHOSEN: ("residual", pipe(RandomForestRegressor(n_estimators=400, min_samples_leaf=10, max_features=0.5,
                                                        n_jobs=-1, random_state=rs))),
    }


def compare_models_cv(train: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Cross-validated comparison on the training set: metrics table and out-of-fold predictions of log D."""
    cv, y, r = cv_splitter(), train[TARGET], albedo_term(train)
    rows, oof = [], {}
    for name, spec in candidate_models().items():
        if spec is None:
            pred = catalogue_formula(train["H"])
        else:
            kind, model = spec
            if kind == "direct":
                pred = cross_val_predict(model, train[FEATURES], y, cv=cv)
            else:
                pred = to_log_diameter(cross_val_predict(model, train[FEATURES], r, cv=cv), train["H"])
        oof[name] = np.asarray(pred)
        rows.append({"model": name, **metrics(y, pred)})
    return pd.DataFrame(rows).set_index("model"), oof


def grid_search(train: pd.DataFrame) -> GridSearchCV:
    """Tune the physics-guided Random Forest (RMSE on the albedo term = RMSE on log D)."""
    grid = GridSearchCV(pipe(RandomForestRegressor(n_estimators=400, n_jobs=-1, random_state=C.RANDOM_STATE)),
                        param_grid=RF_GRID, cv=cv_splitter(), scoring="neg_root_mean_squared_error", n_jobs=1)
    return grid.fit(train[FEATURES], albedo_term(train))


def predict_log_diameter(model, df: pd.DataFrame) -> np.ndarray:
    return np.asarray(to_log_diameter(model.predict(df[FEATURES]), df["H"]))


def reference_models(train: pd.DataFrame, rf_model) -> dict:
    """The three models evaluated on the test set: formula, direct linear, physics-guided forest."""
    return {
        FORMULA: None,
        "Direct linear": ("direct", pipe(LinearRegression()).fit(train[FEATURES], train[TARGET])),
        CHOSEN: ("residual", rf_model),
    }


def predict_reference(spec, df: pd.DataFrame) -> np.ndarray:
    if spec is None:
        return np.asarray(catalogue_formula(df["H"]))
    kind, model = spec
    pred = model.predict(df[FEATURES])
    return np.asarray(pred if kind == "direct" else to_log_diameter(pred, df["H"]))


def test_metrics(train: pd.DataFrame, test: pd.DataFrame, rf_model) -> tuple[pd.DataFrame, dict]:
    preds = {name: predict_reference(spec, test) for name, spec in reference_models(train, rf_model).items()}
    table = pd.DataFrame([{"model": n, **metrics(test[TARGET], p)} for n, p in preds.items()]).set_index("model")
    return table, preds


def uncertainty_interval(train: pd.DataFrame, rf_model) -> tuple[float, float]:
    """90% interval (dex) from the 5% and 95% quantiles of the out-of-fold errors (true - predicted)."""
    oof = to_log_diameter(cross_val_predict(clone(rf_model), train[FEATURES], albedo_term(train), cv=cv_splitter()),
                          train["H"])
    q_low, q_high = np.quantile(train[TARGET] - oof, [0.05, 0.95])
    return float(q_low), float(q_high)


def validity_limit(train: pd.DataFrame) -> float:
    """H above which a prediction is out of the training domain (98% of the training objects)."""
    return float(np.quantile(train["H"], 0.98))


def predict_catalogue(asteroids: pd.DataFrame, rf_model, q_low: float, q_high: float, h_limit: float) -> pd.DataFrame:
    """Diameter of every asteroid: measured value when available, else the forest prediction with its interval."""
    cat = asteroids[["pdes", "H", "diameter_km", "diameter_is_estimated", "albedo"] + [c for c in FEATURES if c != "H"]].copy()
    log_pred = predict_log_diameter(rf_model, cat)
    measured = ~cat["diameter_is_estimated"]
    return pd.DataFrame({
        "pdes": cat["pdes"],
        "H": cat["H"],
        "diameter_source": np.where(measured, "measured", "predicted"),
        "diameter_km": np.where(measured, cat["diameter_km"], 10 ** log_pred),
        "diameter_km_low": np.where(measured, cat["diameter_km"], 10 ** (log_pred + q_low)),
        "diameter_km_high": np.where(measured, cat["diameter_km"], 10 ** (log_pred + q_high)),
        "catalogue_diameter_km": cat["diameter_km"],
        "out_of_domain": (~measured) & (cat["H"] > h_limit),
    })
