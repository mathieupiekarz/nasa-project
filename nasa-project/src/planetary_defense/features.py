"""Leak-free preprocessing: imputation, log of skewed variables, scaling and one-hot encoding."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import config as C


def make_preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    """Unfitted preprocessor. It is always placed inside a model Pipeline, so it is fitted on training data only
    (and refitted in every cross-validation fold)."""
    skewed = [c for c in numeric if c in C.SKEWED]
    regular = [c for c in numeric if c not in C.SKEWED]
    transformers = []
    if regular:
        transformers.append(("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), regular))
    if skewed:
        transformers.append(("num_log", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scaler", StandardScaler()),
        ]), skewed))
    if categorical:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical))
    return ColumnTransformer(transformers, verbose_feature_names_out=False)


def feature_columns(feature_set: str) -> list[str]:
    """Input columns of a classification feature set ("Orbit" or "Orbit + observation")."""
    num, cat = C.FEATURE_SETS[feature_set]
    return num + cat


def classification_preprocessor(feature_set: str) -> ColumnTransformer:
    return make_preprocessor(*C.FEATURE_SETS[feature_set])


def diameter_preprocessor() -> ColumnTransformer:
    return make_preprocessor(C.DIAMETER_NUM, C.DIAMETER_CAT)


DIAMETER_FEATURES = C.DIAMETER_NUM + C.DIAMETER_CAT
