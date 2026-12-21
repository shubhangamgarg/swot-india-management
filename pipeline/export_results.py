"""
Collect the published results (the `results/` folder of this repository) from the
pipeline outputs.

    python pipeline/export_results.py

Run after the full pipeline (data_prep, cv incl. --final, application, figures).
"""

import shutil
from pathlib import Path

import geopandas as gpd
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
RES = ROOT / "results"
for sub in ["lakes", "cv", "models", "application", "data"]:
    (RES / sub).mkdir(parents=True, exist_ok=True)

# ----------------------------
# Lakes: location, state, GDW match and training label
# ----------------------------

geo = gpd.read_file(OUT / "lake_geometry.gpkg")
pts = geo.to_crs(3857).representative_point().to_crs(4326)
lakes = pd.DataFrame({"lake_id": geo["lake_id"].astype(str),
                      "lon": pts.x.round(5), "lat": pts.y.round(5)})
states = pd.read_csv(OUT / "lake_state_lookup.csv", dtype={"lake_id": str})
labels = pd.read_parquet(OUT / "lake_classification.parquet")
labels["lake_id"] = labels["lake_id"].astype(str)
n_obs = pd.concat(
    pd.read_parquet(OUT / f"filtered_data/{s}/{s}_obs_relwse.parquet", columns=["lake_id"])
    for s in ["labeled", "unlabeled"]).groupby("lake_id").size().rename("n_obs")

lakes = (lakes.merge(states, on="lake_id", how="left")
         .merge(labels, on="lake_id", how="left")
         .merge(n_obs, left_on="lake_id", right_index=True, how="left")
         .rename(columns={"State_Name": "state", "water_body_type": "label",
                          "tier": "gdw_tier", "area_median_km2": "median_area_km2"}))
lakes["label"] = lakes["label"].replace({"uncertain": "unlabelled"})
lakes.to_csv(RES / "lakes" / "lakes.csv", index=False)

# ----------------------------
# Application: per-lake management class of the unlabelled lakes
# ----------------------------

app = pd.read_csv(OUT / "Application" / "all_model_predictions.csv", dtype={"lake_id": str})
app = (lakes[["lake_id", "lon", "lat", "state", "in_india", "median_area_km2"]]
       .merge(app, on="lake_id", how="right")
       .rename(columns={"consensus_prediction": "consensus", "agreement_score": "n_models_agree",
                        "tier": "gdw_tier"}))
app.to_csv(RES / "application" / "lake_management_predictions.csv", index=False)

# ----------------------------
# Cross-validation, final models, data audits, quoted numbers
# ----------------------------

for f in (OUT / "CV").glob("*.csv"):
    shutil.copy(f, RES / "cv" / f.name)
for f in (OUT / "Models" / "relwse").iterdir():
    shutil.copy(f, RES / "models" / f.name)
shutil.copy(OUT / "XGBoost" / "feature_names.pkl", RES / "models" / "xgboost_feature_names.pkl")

shutil.copy(OUT / "filtered_data" / "filter_audit.csv", RES / "data" / "filter_audit.csv")
shutil.copy(OUT / "filtered_data" / "wse_baseline_audit.csv", RES / "data" / "wse_baseline_audit.csv")
shutil.copy(OUT / "filtered_data" / "labeled" / "labeled_obs_relwse.parquet",
            RES / "data" / "labeled_obs_relwse.parquet")
shutil.copy(ROOT / "figures" / "stats.json", RES / "stats.json")

print(f"lakes: {len(lakes):,}  application: {len(app):,}  -> {RES}")
