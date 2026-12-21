"""
XGBoost features for the application (unlabeled) lakes.

Same 16 per-lake features as pipeline/cv/build_xgboost_features.py, computed from
the relative-WSE unlabeled observations (no absolute WSE, no area features),
in the column order saved in outputs/XGBoost/feature_names.pkl.
"""

import os
import pickle

import numpy as np
import pandas as pd

from scipy.stats import linregress
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

# =====================================================
# PATHS
# =====================================================

APPLICATION_OBS = (
    ROOT / "outputs" / "filtered_data" / "unlabeled" / "unlabeled_obs_relwse.parquet"
)

FEATURE_NAMES_PATH = (
    ROOT / "outputs" / "XGBoost" / "feature_names.pkl"
)

SAVE_DIR = (
    str(ROOT / "outputs" / "Application")
)

os.makedirs(SAVE_DIR, exist_ok=True)

# =====================================================
# LOAD
# =====================================================

df = pd.read_parquet(
    APPLICATION_OBS,
    columns=["lake_id", "time_str", "wse_rel", "wse_std", "area_coverage",
             "dark_frac", "xtrk_dist"]
)

df["time_str"] = pd.to_datetime(df["time_str"])
df = df.sort_values(["lake_id", "time_str"])

print("Loaded application observations:", df.shape)
print("Lakes:", df["lake_id"].nunique())

# =====================================================
# FEATURES (identical to build_xgboost_features.py)
# =====================================================

rows = []

for lake_id, group in df.groupby("lake_id"):

    row = {"lake_id": lake_id}

    wse = group["wse_rel"].values

    row["wse_mean"] = np.mean(wse)
    row["wse_std"] = np.std(wse)
    row["wse_min"] = np.min(wse)
    row["wse_max"] = np.max(wse)
    row["wse_range"] = np.max(wse) - np.min(wse)
    row["wse_trend"] = (
        linregress(np.arange(len(wse)), wse)[0] if len(wse) > 1 else 0
    )

    coverage = group["area_coverage"].values

    row["coverage_mean"] = np.mean(coverage)
    row["coverage_std"] = np.std(coverage)
    row["coverage_min"] = np.min(coverage)
    row["coverage_max"] = np.max(coverage)

    dark_frac = group["dark_frac"].values

    row["dark_frac_mean"] = np.mean(dark_frac)
    row["dark_frac_std"] = np.std(dark_frac)

    xtrk = group["xtrk_dist"].values

    row["xtrk_dist_mean"] = np.mean(xtrk)
    row["xtrk_dist_std"] = np.std(xtrk)

    row["wse_std_mean"] = group["wse_std"].mean()

    row["num_observations"] = len(group)

    rows.append(row)

feature_df = pd.DataFrame(rows)

# =====================================================
# ORDER COLUMNS AS IN TRAINING
# =====================================================

with open(FEATURE_NAMES_PATH, "rb") as f:
    feature_names = pickle.load(f)

missing = set(feature_names) - set(feature_df.columns)
assert not missing, f"features missing for application: {missing}"

X = feature_df[feature_names].values
lake_ids = feature_df["lake_id"].to_numpy(dtype="U")

print("\nX shape:", X.shape)
print("NaN values:", int(np.isnan(X).sum()))

# =====================================================
# SAVE
# =====================================================

np.save(os.path.join(SAVE_DIR, "application_xgb.npy"), X)
np.save(os.path.join(SAVE_DIR, "application_xgb_lake_ids.npy"), lake_ids)

print("\nSaved:")
print(os.path.join(SAVE_DIR, "application_xgb.npy"))
print(os.path.join(SAVE_DIR, "application_xgb_lake_ids.npy"))
