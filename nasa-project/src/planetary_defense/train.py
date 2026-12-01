"""Train every model of the project from the raw Kaggle CSVs and write the artifacts used by the app.

    uv run python -m planetary_defense.train

Steps (same order and settings as notebooks 03 to 07):
    1. Split          stratified 80/20 splits for the classifiers (dataset A) and the diameter model (dataset B)
    2. Diameter       physics-guided Random Forest, 90% interval, diameter of every asteroid
    3. Classification decision tree, Random Forest (grid search) and neural network, 99%-recall thresholds
    4. Clustering     StandardScaler + K-Means (K = 4)
    5. Policy         three tiers, impact energy, priority queue
    6. Artifacts      models/*.joblib, models/*.json and data/neo_catalogue.csv.gz

Intermediate files go to nasa-project/data/processed/ (not versioned); the notebooks read them for their analyses.
"""

import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import silhouette_score

from . import classification as clf
from . import clustering, data, diameter, policy
from . import config as C
from .features import feature_columns
from .importance import importance_report

P = C.PROCESSED_DIR
FILES = {
    "classification_train": P / "split" / "classification_train.csv",
    "classification_test": P / "split" / "classification_test.csv",
    "diameter_train": P / "split" / "diameter_train.csv",
    "diameter_test": P / "split" / "diameter_test.csv",
    "diameters": P / "catalogue_diameters.csv",
    "scores": P / "catalogue_scores.csv",
    "clusters": P / "catalogue_clusters.csv",
    "queue": P / "priority_queue.csv",
    "training_info": P / "training_info.json",
    "diameter_grid": P / "diameter_grid_search.csv",
    "forest_grid": P / "forest_grid_search.csv",
}
MODEL_FILES = {
    "Random Forest": "pha_random_forest.joblib",
    "Decision Tree": "pha_decision_tree.joblib",
    "Neural Network (MLP)": "pha_neural_network.joblib",
    "diameter": "diameter_rf.joblib",
    "kmeans": "kmeans_risk_profiles.joblib",
    "reference_forest": "pha_random_forest_orbit_only.joblib",
}


def read_csv(path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"pdes": str, "designation": str}, low_memory=False)


def _write(df: pd.DataFrame, key: str) -> None:
    FILES[key].parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(FILES[key], index=False)


def step(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def split() -> None:
    asteroids = data.load_asteroids()
    for name, df in zip(["classification_train", "classification_test"], data.split_classification(asteroids)):
        _write(df, name)
    for name, df in zip(["diameter_train", "diameter_test"], data.split_diameter(asteroids)):
        _write(df, name)


def train_diameter(info: dict) -> object:
    train, test = pd.read_csv(FILES["diameter_train"]), pd.read_csv(FILES["diameter_test"])
    grid = diameter.grid_search(train)
    rf = grid.best_estimator_
    clf.grid_table(grid).to_csv(FILES["diameter_grid"], index=False)
    table, _ = diameter.test_metrics(train, test, rf)
    q_low, q_high = diameter.uncertainty_interval(train, rf)
    h_limit = diameter.validity_limit(train)
    asteroids = pd.read_csv(sorted(C.RAW_DIR.glob(C.ASTEROIDS_GLOB))[0], low_memory=False)
    _write(diameter.predict_catalogue(asteroids, rf, q_low, q_high, h_limit), "diameters")
    info["diameter"] = {"best_params": grid.best_params_, "cv_rmse_dex": -grid.best_score_,
                        "q_low_dex": q_low, "q_high_dex": q_high, "H_limit": h_limit,
                        "test_metrics": {m: {"r2": float(r["R²"]), "rmse_dex": float(r["RMSE (dex)"]),
                                             "pct_off_by_factor_2": float(r["% off by a factor > 2"])}
                                         for m, r in table.iterrows()}}
    return rf


def train_classifiers(info: dict) -> dict:
    train = read_csv(FILES["classification_train"])
    test = read_csv(FILES["classification_test"])
    y_train = train[C.TARGET].astype(int)

    forests, finals, oof, thresholds, test_proba, grids = {}, {}, {}, {}, {}, []
    for fs in C.FEATURE_SETS:
        step(f"  Random Forest grid search – {fs}")
        grid = clf.grid_search_forest(fs, train)
        forests[fs] = grid.best_estimator_
        grids.append(clf.grid_table(grid).assign(feature_set=fs))
        info.setdefault("forest_grid", {})[fs] = {**grid.best_params_, "cv_pr_auc": grid.best_score_}
        oof[fs] = clf.out_of_fold(forests[fs], fs, train)
        thresholds[fs] = clf.threshold_for_recall(y_train, oof[fs])
        finals[fs] = clone(forests[fs]).fit(train[feature_columns(fs)], y_train)
        test_proba[fs] = finals[fs].predict_proba(test[feature_columns(fs)])[:, 1]
    pd.concat(grids).to_csv(FILES["forest_grid"], index=False)
    reference = next(fs for fs in C.FEATURE_SETS if fs != C.CHOSEN_SET)
    _write(clf.catalogue_scores(train, test, oof[C.CHOSEN_SET], oof[reference], test_proba[C.CHOSEN_SET],
                                test_proba[reference], thresholds[C.CHOSEN_SET]), "scores")

    step("  Decision tree")
    tree = clf.decision_tree()
    tree_threshold = clf.threshold_for_recall(y_train, clf.out_of_fold(tree, C.CHOSEN_SET, train))
    tree.fit(train[feature_columns(C.CHOSEN_SET)], y_train)

    step("  Neural network")
    mlp, mlp_threshold, history = clf.train_mlp(train)
    step(f"    best epoch {history['best_epoch']}, val loss {min(history['val_loss']):.4f}")

    models = {"Random Forest": (finals[C.CHOSEN_SET], thresholds[C.CHOSEN_SET]),
              "Decision Tree": (tree, tree_threshold),
              "Neural Network (MLP)": (mlp, mlp_threshold)}
    info["thresholds"] = {name: thr for name, (_, thr) in models.items()} | {"Random Forest – " + reference: thresholds[reference]}
    return {"models": models, "reference_forest": finals[reference], "history": history, "test": test}


def train_clustering(info: dict) -> tuple:
    asteroids = pd.read_csv(sorted(C.RAW_DIR.glob(C.ASTEROIDS_GLOB))[0], low_memory=False)
    approaches = data.load_approaches()
    dataset = clustering.cluster_dataset(asteroids, pd.read_csv(FILES["diameters"]), pd.read_csv(FILES["scores"]),
                                         data.close_approach_summary(approaches))
    features = clustering.cluster_features(dataset)
    kmeans = clustering.fit_kmeans(features)
    relabel = clustering.size_order(kmeans, features)
    dataset["cluster"] = clustering.assign(kmeans, relabel, features)
    _write(dataset[["pdes", "cluster", "diameter_km", "moid_au", "i", "e", "pha", "pha_proba", "flagged"]], "clusters")

    X = kmeans.named_steps["scaler"].transform(features)
    sample = clustering.silhouette_sample(len(X))
    raw_labels = kmeans.named_steps["kmeans"].labels_
    info["clustering"] = {"k": C.N_CLUSTERS, "silhouette": float(silhouette_score(X[sample], raw_labels[sample])),
                          "inertia": float(kmeans.named_steps["kmeans"].inertia_),
                          "k_selection": clustering.k_selection(X).to_dict(orient="list")}
    return kmeans, relabel


def run_policy(info: dict) -> None:
    asteroids = pd.read_csv(sorted(C.RAW_DIR.glob(C.ASTEROIDS_GLOB))[0], low_memory=False)
    approaches = data.load_approaches()
    extraction = data.extraction_date(approaches)
    df = policy.assemble(asteroids, pd.read_csv(FILES["diameters"]), pd.read_csv(FILES["scores"]),
                         pd.read_csv(FILES["clusters"]), data.next_approach(approaches), data.arrival_velocity(approaches))
    df, _ = policy.apply_policy(df, extraction, approaches["velocity_infinity_km_s"].median())
    _write(policy.priority_queue(df), "queue")
    info["extraction_date"] = f"{extraction:%Y-%m-%d}"
    info["tiers"] = df["tier"].value_counts().to_dict()


def build_app_catalogue() -> pd.DataFrame:
    """The versioned table read by the app: priority queue + model inputs + arrival velocity + split."""
    raw = read_csv(sorted(C.RAW_DIR.glob(C.ASTEROIDS_GLOB))[0])
    raw["first_obs_year"] = pd.to_datetime(raw["first_obs"], errors="coerce").dt.year
    approaches = read_csv(sorted(C.RAW_DIR.glob(C.APPROACHES_GLOB))[0])
    v_inf = approaches.groupby("designation")["velocity_infinity_km_s"].median().rename("v_inf_kms")
    train, test = read_csv(FILES["classification_train"]), read_csv(FILES["classification_test"])
    catalogue = (read_csv(FILES["queue"])
                 .merge(raw[["pdes", "class", "H", "a", "e", "i", "q", "ad", "condition_code",
                             "data_arc_years", "first_obs", "first_obs_year", "albedo"]], on="pdes", how="left")
                 .merge(v_inf, left_on="pdes", right_index=True, how="left"))
    catalogue["split"] = np.where(catalogue["pdes"].isin(set(test["pdes"])), "test",
                                  np.where(catalogue["pdes"].isin(set(train["pdes"])), "train", "—"))
    return catalogue


def write_artifacts(info: dict, diameter_model, cls: dict, kmeans, relabel) -> None:
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for name, (model, _) in cls["models"].items():
        joblib.dump(model, C.MODELS_DIR / MODEL_FILES[name], compress=3)
    joblib.dump(cls["reference_forest"], C.MODELS_DIR / MODEL_FILES["reference_forest"], compress=3)
    joblib.dump(diameter_model, C.MODELS_DIR / MODEL_FILES["diameter"], compress=3)
    joblib.dump(kmeans, C.MODELS_DIR / MODEL_FILES["kmeans"], compress=3)

    test = cls["test"]
    benchmark = {"classification": clf.benchmark(cls["models"], test), "recall_target": C.RECALL_TARGET,
                 "test_size": int(len(test)), "test_pha": int(test[C.TARGET].astype(int).sum())}
    for name in cls["models"]:
        benchmark["classification"][name]["file"] = MODEL_FILES[name]
    benchmark["nn_history"] = cls["history"]
    benchmark["regression"] = info["diameter"]["test_metrics"]
    benchmark["clustering"] = info["clustering"]
    (C.MODELS_DIR / "benchmark.json").write_text(json.dumps(benchmark, indent=2))

    importance = importance_report({name: m for name, (m, _) in cls["models"].items()}, test)
    (C.MODELS_DIR / "feature_importance.json").write_text(json.dumps(importance, indent=2))

    catalogue = build_app_catalogue()
    catalogue.to_csv(C.APP_CATALOGUE, index=False, compression="gzip")

    raw = read_csv(sorted(C.RAW_DIR.glob(C.ASTEROIDS_GLOB))[0])
    approaches = read_csv(sorted(C.RAW_DIR.glob(C.APPROACHES_GLOB))[0])
    num, cat = C.FEATURE_SETS[C.CHOSEN_SET]
    raw_shape = list(raw.shape)
    raw["first_obs_year"] = pd.to_datetime(raw["first_obs"], errors="coerce").dt.year
    q = raw[num].quantile([0.01, 0.5, 0.99])
    metadata = {
        "features": {"numeric": num, "categorical": cat, "forbidden": C.FORBIDDEN},
        "target": C.TARGET,
        "random_state": C.RANDOM_STATE,
        "models": {name: {"file": MODEL_FILES[name], "threshold": thr} for name, (_, thr) in cls["models"].items()},
        "chosen_model": "Random Forest",
        "recall_target": C.RECALL_TARGET,
        "classes": sorted(raw["class"].dropna().unique().tolist()),
        "feature_ranges": {c: {"p01": float(q.loc[0.01, c]), "median": float(q.loc[0.5, c]),
                               "p99": float(q.loc[0.99, c])} for c in num},
        "missing_share_raw": raw[num + cat + ["H", "moid_au", "diameter_km", "albedo", "rot_per"]].isna().mean().round(4).to_dict(),
        "raw_shape": raw_shape,
        "extraction_date": info["extraction_date"],
        "diameter_interval_dex": [info["diameter"]["q_low_dex"], info["diameter"]["q_high_dex"]],
        "diameter_h_limit": info["diameter"]["H_limit"],
        "kmeans_relabel": {str(k): v for k, v in relabel.items()},
        "kmeans_features": C.CLUSTER_FEATURES,
        "policy": {
            "moid_max_au": C.MOID_MAX_AU, "min_diameter_km": C.MIN_DIAMETER_KM, "urgent_approach_ld": C.URGENT_APPROACH_LD,
            "uncertain_condition_code": C.UNCERTAIN_CONDITION_CODE, "recent_discovery_days": C.RECENT_DISCOVERY_DAYS,
            "density_kg_m3": C.DENSITY_KG_M3, "escape_velocity_kms": C.ESCAPE_VELOCITY_KMS, "mt_tnt_j": C.MT_TNT_J,
            "lunar_distance_au": C.LD_AU, "obs_per_year": C.OBS_PER_YEAR,
            "hours_per_observation": C.HOURS_PER_OBSERVATION,
        },
        "v_inf_median_kms": float(approaches["velocity_infinity_km_s"].median()),
    }
    (C.MODELS_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))
    FILES["training_info"].write_text(json.dumps(info, indent=2, default=str))


def main() -> None:
    t0 = time.time()
    info: dict = {}
    step("1/6 Splitting the data");           split()
    step("2/6 Diameter regression");          diameter_model = train_diameter(info)
    step("3/6 PHA classifiers");              cls = train_classifiers(info)
    step("4/6 Clustering");                   kmeans, relabel = train_clustering(info)
    step("5/6 Observation policy");           run_policy(info)
    step("6/6 Writing models and app data");  write_artifacts(info, diameter_model, cls, kmeans, relabel)

    rows = {n: {k: v for k, v in b["operating"].items() if k != "confusion_matrix"}
            for n, b in json.loads((C.MODELS_DIR / "benchmark.json").read_text())["classification"].items()}
    print("\nTest-set benchmark (operating threshold = 99% recall):")
    print(pd.DataFrame(rows).T.round(3).to_string())
    print(f"\nTiers: {info['tiers']}  |  done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
