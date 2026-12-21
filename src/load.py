"""
Data loading, WKB geometry decoding, and spatial clipping to the study domain
(HydroBASINS level-4 units intersecting 60-100 E, 5-40 N).
"""

from pathlib import Path
import yaml
import pandas as pd
import geopandas as gpd
from shapely import wkb
from tqdm import tqdm

ROOT = Path(__file__).parent.parent


def load_config() -> dict:
    with open(ROOT / "config" / "filter_params.yaml") as f:
        return yaml.safe_load(f)


def load_lake_base() -> gpd.GeoDataFrame:
    """Load SWOT lake metadata and decode WKB polygon geometry."""
    df = pd.read_csv(ROOT / "data" / "swot_base_output.csv", dtype={"lake_id": str})
    df["geometry"] = df["geom"].apply(lambda x: wkb.loads(x, hex=True))
    gdf = gpd.GeoDataFrame(df.drop(columns=["geom"]), geometry="geometry", crs="EPSG:4326")
    return gdf


def load_south_asia_boundary(level: int = 4) -> gpd.GeoDataFrame:
    """
    Load HydroBASINS at the given level, clipped to the South Asia bounding box.
    Uses spatial intersection rather than hardcoded IDs — more robust.
    South Asia: roughly 60°E–100°E, 5°N–40°N.
    """
    from shapely.geometry import box
    shp = ROOT / "data" / "hydro_basin" / f"hybas_as_lev0{level}_v1c.shp"
    basins = gpd.read_file(shp)
    india_bbox = box(60, 5, 100, 40)
    south_asia = basins[basins.intersects(india_bbox)].copy()
    return south_asia


def clip_lakes_to_south_asia(lakes_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Keep only lakes whose centroid falls within the South Asia HydroBASINS boundary.
    Uses centroid-in-dissolved-polygon test for speed.
    """
    boundary = load_south_asia_boundary(level=4).dissolve()

    # Use centroid intersection — faster and avoids edge cases with large lake polygons
    lakes_pts = lakes_gdf.copy()
    is_poly = lakes_pts.geometry.geom_type.isin(["Polygon", "MultiPolygon"])
    if is_poly.any():
        # Compute centroids in a projected CRS to avoid warning, then convert back
        lakes_pts_proj = lakes_pts.to_crs("EPSG:32644")
        lakes_pts["_centroid"] = lakes_pts_proj.geometry.centroid.to_crs("EPSG:4326")
    else:
        lakes_pts["_centroid"] = lakes_pts.geometry

    centroids_gdf = gpd.GeoDataFrame(
        lakes_pts[["lake_id"]], geometry=lakes_pts["_centroid"], crs="EPSG:4326"
    )
    joined = gpd.sjoin(centroids_gdf, boundary[["geometry"]], predicate="within", how="inner")
    valid_ids = joined["lake_id"].unique()
    clipped = lakes_gdf[lakes_gdf["lake_id"].isin(valid_ids)].copy()
    print(f"Lakes in South Asia: {len(clipped):,} of {len(lakes_gdf):,}")
    return clipped


def load_observations(lake_ids: pd.Index | set, chunksize: int = 500_000) -> pd.DataFrame:
    """
    Load SWOT observations for lakes in lake_ids using chunked reading.
    Keeps memory manageable for the ~1.2 GB CSV.
    """
    lake_ids = set(lake_ids.astype(str))
    chunks = []
    obs_path = ROOT / "data" / "swot_observations_output.csv"
    with tqdm(desc="Loading observations", unit="rows") as pbar:
        for chunk in pd.read_csv(
            obs_path,
            chunksize=chunksize,
            dtype={"lake_id": str, "obs_id": str},
            parse_dates=["time_str"],
        ):
            mask = chunk["lake_id"].isin(lake_ids)
            chunks.append(chunk[mask])
            pbar.update(len(chunk))

    obs = pd.concat(chunks, ignore_index=True)
    obs["time_str"] = pd.to_datetime(obs["time_str"], utc=True)
    print(f"Loaded {len(obs):,} observations for {obs['lake_id'].nunique():,} lakes")
    return obs
