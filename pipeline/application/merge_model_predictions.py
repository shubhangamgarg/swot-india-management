import os
import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

# =====================================================
# PATHS
# =====================================================

APPLICATION_DIR = (
    str(ROOT / "outputs" / "Application")
)

BIGRU_PATH = os.path.join(
    APPLICATION_DIR,
    "bigru_predictions.csv"
)

MINIROCKET_PATH = os.path.join(
    APPLICATION_DIR,
    "minirocket_predictions.csv"
)

INCEPTION_PATH = os.path.join(
    APPLICATION_DIR,
    "inceptiontime_predictions.csv"
)

XGBOOST_PATH = os.path.join(
    APPLICATION_DIR,
    "xgboost_predictions.csv"
)
APP_DATA_PATH = (
    ROOT / "outputs" / "filtered_data" / "unlabeled" / "unlabeled_obs_relwse.parquet"
)

# =====================================================
# LOAD
# =====================================================

bigru = pd.read_csv(BIGRU_PATH, dtype={"lake_id": str})
minirocket = pd.read_csv(MINIROCKET_PATH, dtype={"lake_id": str})
inception = pd.read_csv(INCEPTION_PATH, dtype={"lake_id": str})
xgboost = pd.read_csv(XGBOOST_PATH, dtype={"lake_id": str})

app = pd.read_parquet(APP_DATA_PATH, columns=["lake_id", "wse_rel", "tier"])

# Per-lake context: WSE amplitude (max - min of relative WSE, same as of absolute
# WSE after outlier removal), observation count, and the GDW diagnostic tier
# (2 = inside a GDW reservoir polygon, 3 = near a GDW dam, 0 = no GDW match)
lake_features = app.groupby("lake_id").agg(
    wse_amplitude=("wse_rel", lambda s: s.max() - s.min()),
    n_obs=("wse_rel", "size"),
    tier=("tier", "first"),
).reset_index()

# =====================================================
# STANDARDIZE LABELS
# =====================================================

# Every model writes predicted_label (managed_reservoir / natural_lake) and a
# managed score: prob_managed, or score_managed for MiniROCKET (ridge decision
# function, > 0 = managed)

bigru = bigru.rename(columns={"predicted_label": "bigru", "prob_managed": "bigru_prob"})
minirocket = minirocket.rename(columns={"predicted_label": "minirocket",
                                        "score_managed": "minirocket_score"})
inception = inception.rename(columns={"predicted_label": "inceptiontime",
                                      "prob_managed": "inceptiontime_prob"})
xgboost = xgboost.rename(columns={"predicted_label": "xgboost", "prob_managed": "xgboost_prob"})

bigru = bigru[["lake_id", "bigru", "bigru_prob"]]
minirocket = minirocket[["lake_id", "minirocket", "minirocket_score"]]
inception = inception[["lake_id", "inceptiontime", "inceptiontime_prob"]]
xgboost = xgboost[["lake_id", "xgboost", "xgboost_prob"]]

# =====================================================
# MERGE
# =====================================================
df = bigru.merge(
    minirocket,
    on="lake_id"
)

df = df.merge(
    inception,
    on="lake_id"
)

df = df.merge(
    xgboost,
    on="lake_id"
)

print(
    "\nMerged lakes:",
    len(df)
)

df = df.merge(
    lake_features,
    on="lake_id",
    how="left"
)
# =====================================================
# AGREEMENT SCORE
# =====================================================

def agreement_score(row):

    values = [
        row["bigru"],
        row["minirocket"],
        row["inceptiontime"],
        row["xgboost"]
    ]

    return max(
        values.count("managed_reservoir"),
        values.count("natural_lake")
    )

df["agreement_score"] = (
    df.apply(
        agreement_score,
        axis=1
    )
)

# =====================================================
# CONSENSUS
# =====================================================

def consensus(row):

    reservoir_votes = sum([

        row["bigru"] == "managed_reservoir",

        row["minirocket"] == "managed_reservoir",

        row["inceptiontime"] == "managed_reservoir",

        row["xgboost"] == "managed_reservoir"

    ])

    if reservoir_votes >= 3:
        return "managed_reservoir"

    return "natural_lake"

df["consensus_prediction"] = (
    df.apply(
        consensus,
        axis=1
    )
)

# =====================================================
# SAVE
# =====================================================

all_predictions_path = os.path.join(
    APPLICATION_DIR,
    "all_model_predictions.csv"
)

consensus_path = os.path.join(
    APPLICATION_DIR,
    "consensus_predictions.csv"
)

df.to_csv(
    all_predictions_path,
    index=False
)

df[
    ["lake_id", "consensus_prediction"]
].to_csv(
    consensus_path,
    index=False
)

# =====================================================
# SUMMARY
# =====================================================

print("\nAgreement Summary")

print(
    df["agreement_score"]
    .value_counts()
    .sort_index()
)

print("\nConsensus Summary")

print(
    df["consensus_prediction"]
    .value_counts()
)

print("\nSaved")

print(all_predictions_path)

print(consensus_path)
# Sanity check: lakes with GDW evidence (tier 2/3) should lean managed
print("\nConsensus by GDW tier (row %)")
print(
    pd.crosstab(df["tier"], df["consensus_prediction"], normalize="index")
    .round(3)
)
