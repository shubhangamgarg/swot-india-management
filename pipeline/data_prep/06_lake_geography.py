"""
Step 6 - lake locations and Indian state of each filtered lake (for maps and the
regional breakdown).

A lake is assigned to the state (or union territory) that contains its
representative point (computed in EPSG:3857); lakes in no state are outside India.

    python pipeline/data_prep/06_lake_geography.py

Inputs:  outputs/lake_classification.parquet, data/swot_base_output.csv,
         data/external/india_boundary/India_State_Boundary.shp
Outputs: outputs/lake_geometry.gpkg      PLD polygons of the filtered lakes
         outputs/lake_state_lookup.csv   lake_id, State_Name, in_india
"""

import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.load import clip_lakes_to_south_asia, load_lake_base

OUT = ROOT / "outputs"

lake_ids = pd.read_parquet(OUT / "lake_classification.parquet", columns=["lake_id"])["lake_id"]
lakes = clip_lakes_to_south_asia(load_lake_base())
lakes = lakes[lakes["lake_id"].isin(set(lake_ids))].reset_index(drop=True)
lakes.to_file(OUT / "lake_geometry.gpkg", driver="GPKG")

states = gpd.read_file(ROOT / "data/external/india_boundary/India_State_Boundary.shp").to_crs(4326)
pts = gpd.GeoDataFrame({"lake_id": lakes["lake_id"]},
                       geometry=lakes.to_crs(3857).representative_point().to_crs(4326))
joined = gpd.sjoin(pts, states[["State_Name", "geometry"]], predicate="within", how="left")
lookup = joined.drop_duplicates("lake_id")[["lake_id", "State_Name"]]
lookup["in_india"] = lookup["State_Name"].notna()
lookup.to_csv(OUT / "lake_state_lookup.csv", index=False)
print(f"{len(lookup):,} lakes, {lookup['in_india'].sum():,} inside India")
