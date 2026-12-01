"""Download, loading and train/test splits of the NASA near-Earth asteroid data."""

from pathlib import Path
from shutil import copytree

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C


def download_raw(dest: Path = C.RAW_DIR) -> Path:
    """Download the two Kaggle CSVs into nasa-project/data/raw (needs the kagglehub package)."""
    import kagglehub

    downloaded = Path(kagglehub.dataset_download(C.KAGGLE_DATASET))
    dest.mkdir(parents=True, exist_ok=True)
    copytree(downloaded, dest, dirs_exist_ok=True)
    return dest


def _raw_file(pattern: str) -> Path:
    files = sorted(C.RAW_DIR.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No {pattern} in {C.RAW_DIR}: run `uv run python -m planetary_defense.data` first.")
    return files[0]


def load_asteroids(with_discovery_year: bool = True) -> pd.DataFrame:
    """The catalogue (one row per asteroid), with the discovery year added unless `with_discovery_year=False`."""
    df = pd.read_csv(_raw_file(C.ASTEROIDS_GLOB), low_memory=False)
    if with_discovery_year:
        df["first_obs_year"] = pd.to_datetime(df["first_obs"], errors="coerce").dt.year
    return df


def load_approaches() -> pd.DataFrame:
    """Close approaches 2015-2035 (one row per approach), with a parsed date."""
    df = pd.read_csv(_raw_file(C.APPROACHES_GLOB), low_memory=False)
    df["date"] = pd.to_datetime(df["close_approach_date"])
    return df


def extraction_date(approaches: pd.DataFrame) -> pd.Timestamp:
    """Date of the data extraction: the first approach still flagged as future."""
    return approaches.loc[approaches["is_future"], "date"].min().normalize()


def split_classification(asteroids: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Dataset A: stratified 80/20 split for the PHA classifiers, done before any statistic is computed."""
    keep = ["pdes", C.TARGET] + C.ORBITAL_NUM + C.OBSERVATION_NUM + C.ORBITAL_CAT + C.LEAKY_FEATURES
    data = asteroids[keep].copy()
    return train_test_split(data, test_size=C.TEST_SIZE, stratify=data[C.TARGET], random_state=C.RANDOM_STATE)


def measured_diameters(asteroids: pd.DataFrame) -> pd.DataFrame:
    """Asteroids whose diameter is actually measured (the others are a formula of H)."""
    return asteroids[~asteroids["diameter_is_estimated"]].dropna(subset=["H", "diameter_km"]).copy()


def split_diameter(asteroids: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Dataset B: measured diameters, 80/20 split stratified on the size quintiles."""
    measured = measured_diameters(asteroids)
    data = measured[["pdes", "diameter_km"] + C.DIAMETER_NUM + C.DIAMETER_CAT].copy()
    data[C.DIAMETER_TARGET] = np.log10(data["diameter_km"])
    size_bins = pd.qcut(data[C.DIAMETER_TARGET], q=5, labels=False)
    return train_test_split(data, test_size=C.TEST_SIZE, stratify=size_bins, random_state=C.RANDOM_STATE)


def close_approach_summary(approaches: pd.DataFrame) -> pd.DataFrame:
    """Per asteroid: number of approaches, closest distance and fastest velocity (2015-2035)."""
    return (approaches.groupby("designation")
            .agg(n_approaches=("dist_lunar", "size"), min_distance_LD=("dist_lunar", "min"),
                 max_velocity_kms=("velocity_km_s", "max"))
            .reset_index().rename(columns={"designation": "pdes"}))


def next_approach(approaches: pd.DataFrame) -> pd.DataFrame:
    """Per asteroid: closest future approach (after the extraction date), in lunar distances, and its date."""
    future = approaches[approaches["is_future"]].sort_values("dist_lunar")
    return (future.groupby("designation").first()[["dist_lunar", "date"]]
            .rename(columns={"dist_lunar": "closest_approach_LD", "date": "closest_approach_date"}))


def arrival_velocity(approaches: pd.DataFrame) -> pd.Series:
    """Per asteroid: median velocity at infinity of its known approaches (km/s)."""
    return approaches.groupby("designation")["velocity_infinity_km_s"].median().rename("v_inf_kms")


def load_app_catalogue() -> pd.DataFrame:
    """The versioned catalogue read by the Streamlit app (written by train.py)."""
    return pd.read_csv(C.APP_CATALOGUE, low_memory=False)


if __name__ == "__main__":
    print(f"Dataset files copied to: {download_raw()}")
