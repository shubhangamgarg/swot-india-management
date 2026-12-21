"""
Step 1 - extract the study domain from the SWOT LakeSP export.

Keeps the PLD lakes whose centroid lies in the HydroBASINS level-4 units that
intersect 60-100 E, 5-40 N, and all their LakeSP observations.

    python pipeline/data_prep/01_extract_study_area.py

Inputs:  data/swot_base_output.csv, data/swot_observations_output.csv,
         data/hydro_basin/hybas_as_lev04_v1c.shp
Outputs: outputs/obs_raw.parquet            all observations of the domain lakes
         outputs/lakes_study_area.parquet   lake_id, lake_name of the domain lakes
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.load import clip_lakes_to_south_asia, load_lake_base, load_observations

OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

lakes = clip_lakes_to_south_asia(load_lake_base())
obs = load_observations(lakes["lake_id"])
print(f"Date range: {obs['time_str'].min()} -> {obs['time_str'].max()}")

lakes[["lake_id", "lake_name"]].to_parquet(OUT / "lakes_study_area.parquet", index=False)
obs.to_parquet(OUT / "obs_raw.parquet", index=False)
print(f"Saved {OUT / 'obs_raw.parquet'}")
