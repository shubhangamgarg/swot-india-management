"""
Per-lake summary features for XGBoost (16 features), from the labeled
relative-WSE observations. No absolute WSE and no lake area are used.

    python pipeline/cv/build_xgboost_features.py

Input:   outputs/filtered_data/labeled/labeled_obs_relwse.parquet
Outputs: outputs/XGBoost/X_xgb.npy, y_xgb.npy, lake_ids_xgb.npy, feature_names.pkl,
         label_encoder.pkl  (read by run_cv.py and the application scripts)
"""

import os
import pickle

import numpy as np
import pandas as pd

from scipy.stats import linregress
from sklearn.preprocessing import LabelEncoder
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

# ----------------------------------
# Save Directory
# ----------------------------------

SAVE_DIR = (
    str(ROOT / "outputs" / "XGBoost")
)

os.makedirs(
    SAVE_DIR,
    exist_ok=True
)

# ----------------------------------
# Load Data
# ----------------------------------

df = pd.read_parquet(
    str(ROOT / "outputs" / "filtered_data" / "labeled" / "labeled_obs_relwse.parquet")
)

print("Loaded data:", df.shape)

# ----------------------------------
# Sort by lake and time
# ----------------------------------

df["time_str"] = pd.to_datetime(
    df["time_str"]
)

df = df.sort_values(
    ["lake_id", "time_str"]
)

# ----------------------------------
# Feature Engineering
# ----------------------------------

rows = []

for lake_id, group in df.groupby("lake_id"):

    row = {}

    row["lake_id"] = lake_id

    # ==================================================
    # WSE FEATURES (relative to lake baseline; no absolute WSE)
    # ==================================================

    wse = group["wse_rel"].values

    row["wse_mean"] = np.mean(wse)
    row["wse_std"] = np.std(wse)
    row["wse_min"] = np.min(wse)
    row["wse_max"] = np.max(wse)
    row["wse_range"] = np.max(wse) - np.min(wse)

    if len(wse) > 1:

        slope, _, _, _, _ = linregress(
            np.arange(len(wse)),
            wse
        )

    else:

        slope = 0

    row["wse_trend"] = slope

    # Area features removed: lake size is part of the natural_lake label rule

    # ==================================================
    # AREA COVERAGE FEATURES
    # ==================================================

    coverage = group["area_coverage"].values

    row["coverage_mean"] = np.mean(coverage)
    row["coverage_std"] = np.std(coverage)
    row["coverage_min"] = np.min(coverage)
    row["coverage_max"] = np.max(coverage)

    # ==================================================
    # DARK FRACTION FEATURES
    # ==================================================

    dark_frac = group["dark_frac"].values

    row["dark_frac_mean"] = np.mean(dark_frac)
    row["dark_frac_std"] = np.std(dark_frac)

    # ==================================================
    # CROSS TRACK DISTANCE FEATURES
    # ==================================================

    xtrk = group["xtrk_dist"].values

    row["xtrk_dist_mean"] = np.mean(xtrk)
    row["xtrk_dist_std"] = np.std(xtrk)

    # ==================================================
    # WSE_STD FEATURE
    # ==================================================

    row["wse_std_mean"] = (
        group["wse_std"]
        .mean()
    )

    # ==================================================
    # NUMBER OF OBSERVATIONS
    # ==================================================

    row["num_observations"] = len(group)

    # ==================================================
    # LABEL
    # ==================================================

    row["label"] = (
        group["water_body_type"]
        .iloc[0]
    )

    rows.append(row)

# ----------------------------------
# Create Feature DataFrame
# ----------------------------------

feature_df = pd.DataFrame(rows)

print("\nFeature dataframe shape:")
print(feature_df.shape)

print("\nFeature columns:")
print(feature_df.columns.tolist())

# ----------------------------------
# Check for missing values
# ----------------------------------

print("\nMissing values:")
print(feature_df.isna().sum())

# ----------------------------------
# Encode Labels
# ----------------------------------

encoder = LabelEncoder()

y = encoder.fit_transform(
    feature_df["label"]
)

# ----------------------------------
# Create X
# ----------------------------------

X = feature_df.drop(
    columns=[
        "lake_id",
        "label"
    ]
)

feature_names = X.columns.tolist()

X = X.values

# ----------------------------------
# Final Shapes
# ----------------------------------

print("\nFinal Dataset")

print("X shape:", X.shape)
print("y shape:", y.shape)

print("\nNumber of features:")
print(len(feature_names))

# ----------------------------------
# Save Arrays
# ----------------------------------

np.save(
    os.path.join(
        SAVE_DIR,
        "X_xgb.npy"
    ),
    X
)

np.save(
    os.path.join(
        SAVE_DIR,
        "y_xgb.npy"
    ),
    y
)

# ----------------------------------
# Save Feature Names
# ----------------------------------

with open(
    os.path.join(
        SAVE_DIR,
        "feature_names.pkl"
    ),
    "wb"
) as f:

    pickle.dump(
        feature_names,
        f
    )

# Lake order of the X/y rows (used to align with the CV folds)

np.save(
    os.path.join(
        SAVE_DIR,
        "lake_ids_xgb.npy"
    ),
    feature_df["lake_id"].to_numpy(dtype="U")
)

# ----------------------------------
# Save Label Encoder
# ----------------------------------

with open(
    os.path.join(
        SAVE_DIR,
        "label_encoder.pkl"
    ),
    "wb"
) as f:

    pickle.dump(
        encoder,
        f
    )

print("\nFiles Saved Successfully")

print(
    os.path.join(
        SAVE_DIR,
        "X_xgb.npy"
    )
)

print(
    os.path.join(
        SAVE_DIR,
        "y_xgb.npy"
    )
)

print(
    os.path.join(
        SAVE_DIR,
        "feature_names.pkl"
    )
)

print(
    os.path.join(
        SAVE_DIR,
        "label_encoder.pkl"
    )
)