"""Risk-profile clustering: K-Means on size, proximity, inclination and eccentricity."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C


def cluster_dataset(asteroids: pd.DataFrame, diameters: pd.DataFrame, scores: pd.DataFrame,
                    approaches_summary: pd.DataFrame) -> pd.DataFrame:
    """One row per asteroid with a diameter and a MOID (the others cannot be clustered)."""
    data = (asteroids[["pdes", "full_name", "pha", "class", "moid_au", "i", "e", "a", "q", "ad", "H"]]
            .merge(diameters[["pdes", "diameter_km", "diameter_km_high", "diameter_source", "out_of_domain"]], on="pdes", how="left")
            .merge(scores[["pdes", "pha_proba", "flagged"]], on="pdes", how="left")
            .merge(approaches_summary, on="pdes", how="left"))
    data["n_approaches"] = data["n_approaches"].fillna(0).astype(int)
    missing = data["moid_au"].isna() | data["diameter_km"].isna()
    return data[~missing].reset_index(drop=True)


def cluster_features(data: pd.DataFrame) -> pd.DataFrame:
    """The 4 clustering variables (one per risk dimension), logs for the very spread-out ones."""
    return pd.DataFrame({
        "log10_diameter": np.log10(data["diameter_km"]),
        "log10_moid": np.log10(data["moid_au"] + 1e-4),   # +1e-4 AU avoids log(0)
        "inclination": data["i"],
        "eccentricity": data["e"],
    })


def silhouette_sample(n: int) -> np.ndarray:
    """Indices of the 10,000 objects used for the silhouette (fixed seed)."""
    return np.random.default_rng(C.RANDOM_STATE).choice(n, size=min(10_000, n), replace=False)


def k_selection(X: np.ndarray, ks=range(2, 9)) -> pd.DataFrame:
    sample = silhouette_sample(len(X))
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=C.RANDOM_STATE).fit(X)
        rows.append({"K": k, "inertia": km.inertia_, "silhouette": silhouette_score(X[sample], km.labels_[sample])})
    return pd.DataFrame(rows)


def fit_kmeans(features: pd.DataFrame, k: int = C.N_CLUSTERS) -> Pipeline:
    """StandardScaler + K-Means, saved together so new asteroids can be assigned a cluster."""
    return Pipeline([("scaler", StandardScaler()),
                     ("kmeans", KMeans(n_clusters=k, n_init=10, random_state=C.RANDOM_STATE))]).fit(features)


def size_order(model: Pipeline, features: pd.DataFrame) -> dict:
    """Renumber clusters by increasing median diameter (stable, readable labels): raw label -> cluster."""
    raw = model.predict(features)
    order = features["log10_diameter"].groupby(raw).median().sort_values().index
    return {int(old): new for new, old in enumerate(order)}


def assign(model: Pipeline, relabel: dict, features: pd.DataFrame) -> np.ndarray:
    return pd.Series(model.predict(features)).map(relabel).to_numpy()


def stability(X: np.ndarray, labels: np.ndarray, k: int = C.N_CLUSTERS, seeds=range(1, 6)) -> list[float]:
    """ARI between the reference clustering and reruns with other initializations (1 = identical)."""
    return [adjusted_rand_score(labels, KMeans(n_clusters=k, n_init=10, random_state=s).fit_predict(X)) for s in seeds]


def profiles(data: pd.DataFrame) -> pd.DataFrame:
    """Median characteristics and PHA content of each cluster (`data` needs a `cluster` column)."""
    profile = data.groupby("cluster").agg(
        objects=("pdes", "size"),
        median_diameter_m=("diameter_km", lambda s: s.median() * 1000),
        median_moid_AU=("moid_au", "median"),
        median_inclination=("i", "median"),
        median_eccentricity=("e", "median"),
        pha_share=("pha", "mean"),
        n_pha=("pha", "sum"),
        mean_pha_proba=("pha_proba", "mean"),
        share_flagged_step5=("flagged", "mean"),
        share_approach_below_5LD=("min_distance_LD", lambda s: (s < 5).sum() / len(s)),
        share_out_of_domain_diameter=("out_of_domain", "mean"),
    )
    profile["share_of_all_phas"] = profile["n_pha"] / data["pha"].sum()
    return profile


def campaign(row) -> tuple[str, str]:
    """Name and follow-up strategy of a cluster, from its profile."""
    big = row["median_diameter_m"] >= 140
    close = row["median_moid_AU"] <= 0.02
    inclined = row["median_inclination"] >= 20
    if not big and close:
        return ("Small close approachers",
                "Mostly detected during very close passes. Rapid follow-up right after discovery, then passive surveillance.")
    if not big:
        return ("Small objects at moderate distance", "Low individual risk. Passive surveillance by automated surveys.")
    if inclined:
        return ("Large highly inclined objects",
                "Large but distant on average. Hard-to-reach orbits: regular astrometric follow-up, specific observing windows.")
    return ("Large objects near the ecliptic", "Main reservoir of PHAs. Priority, recurring follow-up campaign.")
