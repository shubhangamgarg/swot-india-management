"""
Step 3 - label the filtered lakes from Global Dam Watch (GDW v1.0).

  managed_reservoir  Tier 1: the PLD reservoir identifier (p_res_id) points to a GDW reservoir
  uncertain          Tier 2: centroid inside a GDW reservoir polygon (withheld from training)
                     Tier 3: centroid within 2 km of a GDW dam/barrier (withheld from training)
                     Tier 0: no GDW match and median area < 5 km2
  natural_lake       no GDW match and median observed area >= 5 km2

    python pipeline/data_prep/03_label_lakes.py

Inputs:  outputs/filtered_data/obs_clean.parquet, data/swot_base_output.csv,
         data/external/gdw/shp/GDW_{reservoirs,barriers}_v1_0.shp
Output:  outputs/lake_classification.parquet   one row per filtered lake
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.classification import classification_summary, classify_lakes
from src.load import clip_lakes_to_south_asia, load_lake_base

obs_clean = pd.read_parquet(ROOT / "outputs" / "filtered_data" / "obs_clean.parquet")
lakes = clip_lakes_to_south_asia(load_lake_base())
lakes = lakes[lakes["lake_id"].isin(obs_clean["lake_id"].unique())].copy()
print(f"Lakes entering classification: {len(lakes):,}")

clf = classify_lakes(lakes, obs_clean)
print(classification_summary(clf).to_string(index=False))
print(pd.crosstab(clf["water_body_type"], clf["tier"]))

clf.to_parquet(ROOT / "outputs" / "lake_classification.parquet", index=False)
print(f"Saved {ROOT / 'outputs' / 'lake_classification.parquet'}")
