"""Paths, random seed, feature lists and policy constants: every setting of the project in one place."""

import math
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths (everything lives in nasa-project/)
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(os.environ.get("NASA_PROJECT_DIR", Path(__file__).resolve().parents[2]))
DATA_DIR = PROJECT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"                    # Kaggle CSVs (not versioned)
PROCESSED_DIR = DATA_DIR / "processed"        # intermediate files written by train.py (not versioned)
APP_CATALOGUE = DATA_DIR / "neo_catalogue.csv.gz"   # one row per asteroid, read by the app (versioned)
MODELS_DIR = PROJECT_DIR / "models"           # .joblib models + .json metrics (versioned)
REPORTS_DIR = PROJECT_DIR / "reports"         # figures and tables written by the notebooks (versioned)

KAGGLE_DATASET = "darkmatternet/nasa-near-earth-asteroids-and-close-approaches"
ASTEROIDS_GLOB = "near_earth_asteroids_2025*.csv"
APPROACHES_GLOB = "asteroid_close_approaches_2015_2035*.csv"

# ---------------------------------------------------------------------------
# Reproducibility and splits
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
TARGET = "pha"                                   # is_hazardous_flag
ORBITAL_NUM = ["a", "e", "i", "q", "ad"]
ORBITAL_CAT = ["class"]
OBSERVATION_NUM = ["condition_code", "data_arc_years", "first_obs_year"]
SKEWED = ["a", "ad", "data_arc_years"]           # log1p before scaling
LEAKY_FEATURES = ["H", "moid_au"]                # leakage audit only, never a model input
FORBIDDEN = ["H", "moid_au", "moid_km", "moid_lunar_distances", "diameter_km",
             "diameter_m", "size_category", "albedo"]

FEATURE_SETS = {                                 # name -> (numeric, categorical)
    "Orbit": (ORBITAL_NUM, ORBITAL_CAT),
    "Orbit + observation": (ORBITAL_NUM + OBSERVATION_NUM, ORBITAL_CAT),
}
CHOSEN_SET = "Orbit + observation"               # inputs of the three benchmarked classifiers

DIAMETER_NUM = ["H"] + ORBITAL_NUM
DIAMETER_CAT = ORBITAL_CAT
DIAMETER_TARGET = "log10_diameter_km"
DIAMETER_FORBIDDEN = ["albedo", "diameter_m", "size_category"]

CLUSTER_FEATURES = ["log10_diameter", "log10_moid", "inclination", "eccentricity"]
N_CLUSTERS = 4

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
RECALL_TARGET = 0.99                             # "zero false negative" made operational
MLP_EPOCHS = 80
MLP_PATIENCE = 12

# ---------------------------------------------------------------------------
# Physics
# ---------------------------------------------------------------------------
LOG_K = math.log10(1329)                         # D(km) = 1329 / sqrt(albedo) * 10^(-H/5)
CATALOGUE_ALBEDO = 0.14
LD_AU = 0.00257                                  # 1 lunar distance in AU

# ---------------------------------------------------------------------------
# Observation policy (notebook 07)
# ---------------------------------------------------------------------------
MOID_MAX_AU = 0.05             # official PHA definition (CNEOS)
MIN_DIAMETER_KM = 0.14         # 140 m: regional damage threshold
URGENT_APPROACH_LD = 20        # future approach closer than 20 lunar distances by 2035
UNCERTAIN_CONDITION_CODE = 7   # JPL orbit uncertainty, 0 (excellent) to 9 (very poor)
RECENT_DISCOVERY_DAYS = 365    # discovered within the year before the data extraction

DENSITY_KG_M3 = 2600           # average density of a rocky asteroid (assumption)
ESCAPE_VELOCITY_KMS = 11.2     # velocity added by Earth's gravity at impact
MT_TNT_J = 4.184e15            # 1 megaton of TNT in joules
HIROSHIMA_MT = 0.015

# Cost assumptions (illustrative, to be replaced with the PDCO's real data)
OBS_PER_YEAR = {"Tier 1": 4, "Tier 2": 1, "Tier 3": 0}   # dedicated observations per object per year
HOURS_PER_OBSERVATION = 1.0
COST_PER_HOUR_USD = 5_000
