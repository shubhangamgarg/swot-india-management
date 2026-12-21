"""
Step 4 - split the filtered SWOT observations into two lake-disjoint sets:

  labeled/    lakes with a GDW-derived label (managed_reservoir / natural_lake)
              -> training / testing
  unlabeled/  every other filtered lake ('uncertain')
              -> application (model inference only)

A lake appears in exactly one set; the script asserts this.
"""

import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "outputs" / "filtered_data"
OBS_PATH = DATA_DIR / "obs_clean.parquet"
LABELS_PATH = ROOT / "outputs" / "lake_classification.parquet"

LABEL_CLASSES = ["managed_reservoir", "natural_lake"]

# ----------------------------
# Load
# ----------------------------

obs = pd.read_parquet(OBS_PATH)
labels = pd.read_parquet(LABELS_PATH)

obs["lake_id"] = obs["lake_id"].astype(str)
labels["lake_id"] = labels["lake_id"].astype(str)

assert labels["lake_id"].is_unique, "duplicate lake_id in label table"

# ----------------------------
# Drop duplicate observations
# ----------------------------

# Rows identical in every column except the row `id` are the same observation
# ingested twice; keep the first. Same-lake/same-time rows whose values differ
# (e.g. reprocessed passes) are NOT treated as duplicates here.
n_raw = len(obs)
obs = obs.drop_duplicates(subset=[c for c in obs.columns if c != "id"], keep="first")
n_dup = n_raw - len(obs)

obs_lakes = set(obs["lake_id"])
label_lakes = set(labels["lake_id"])
assert obs_lakes == label_lakes, (
    f"label table and filtered data cover different lakes "
    f"({len(obs_lakes - label_lakes)} obs-only, {len(label_lakes - obs_lakes)} label-only)"
)

# ----------------------------
# Split lakes
# ----------------------------

labeled_lakes = labels[labels["water_body_type"].isin(LABEL_CLASSES)].copy()
unlabeled_lakes = labels[~labels["water_body_type"].isin(LABEL_CLASSES)].copy()

labeled_ids = set(labeled_lakes["lake_id"])
unlabeled_ids = set(unlabeled_lakes["lake_id"])

assert labeled_ids.isdisjoint(unlabeled_ids), "labeled and unlabeled lakes overlap"
assert labeled_ids | unlabeled_ids == obs_lakes, "split does not cover all filtered lakes"

# ----------------------------
# Attach labels to observations
# ----------------------------

label_cols = ["lake_id", "water_body_type", "tier", "swot_p_res_id",
              "gdw_reservoir_id", "gdw_barrier_id", "reservoir_use"]

labeled_obs = obs[obs["lake_id"].isin(labeled_ids)].merge(
    labeled_lakes[label_cols], on="lake_id", how="left", validate="many_to_one"
)

# Unlabeled observations carry no label; tier is kept only as a diagnostic
# (2 = GDW polygon match, 3 = near GDW dam, 0 = no GDW match)
unlabeled_obs = obs[obs["lake_id"].isin(unlabeled_ids)].merge(
    unlabeled_lakes[["lake_id", "tier"]], on="lake_id", how="left", validate="many_to_one"
)

assert len(labeled_obs) + len(unlabeled_obs) == len(obs), "observations lost in split"
assert set(labeled_obs["lake_id"]).isdisjoint(set(unlabeled_obs["lake_id"]))

# ----------------------------
# Save
# ----------------------------

for name, lakes_df, obs_df in [
    ("labeled", labeled_lakes, labeled_obs),
    ("unlabeled", unlabeled_lakes, unlabeled_obs),
]:
    out = DATA_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    obs_df.to_parquet(out / f"{name}_obs.parquet", index=False)
    lakes_df.to_csv(out / f"{name}_lakes.csv", index=False)

# ----------------------------
# Summary
# ----------------------------

print(f"Duplicates dropped: {n_dup:,} of {n_raw:,} rows")
print(f"Filtered data:  {len(obs):>10,} obs  {len(obs_lakes):>7,} lakes")
print(f"Labeled:        {len(labeled_obs):>10,} obs  {len(labeled_ids):>7,} lakes")
print(f"Unlabeled:      {len(unlabeled_obs):>10,} obs  {len(unlabeled_ids):>7,} lakes")
print("\nLabeled lakes by class / tier:")
print(pd.crosstab(labeled_lakes["water_body_type"], labeled_lakes["tier"], margins=True))
print("\nUnlabeled lakes by tier:")
print(unlabeled_lakes["tier"].value_counts().sort_index())
print("\nOverlap between labeled and unlabeled lakes: 0 (asserted)")
