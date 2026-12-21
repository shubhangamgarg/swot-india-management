"""
Hierarchical classification: managed_reservoir / natural_lake / uncertain.

Only Tier 1 (SWOT internal p_res_id, which references GDW IDs directly) is
treated as a certain enough match to label a lake managed_reservoir for
training. Tier 2 (spatial intersection with GDW reservoir polygons) and
Tier 3 (proximity to GDW dam/barrier points, buffered) are still computed
and recorded in the `tier` column for diagnostics, but lakes matched only
by Tier 2/3 are labeled 'uncertain' rather than 'managed_reservoir' — they
are not confident enough for training and are left for the trained model
to classify at application time.
Else: natural_lake (or 'uncertain' for small unmatched lakes)
"""

from pathlib import Path
import pandas as pd
import geopandas as gpd
from src.load import load_config

ROOT = Path(__file__).parent.parent
GDW_DIR = ROOT / "data" / "external" / "gdw" / "shp"


def load_gdw_layers() -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Load GDW reservoir polygons and dam/barrier points."""
    reservoirs = gpd.read_file(GDW_DIR / "GDW_reservoirs_v1_0.shp")
    barriers = gpd.read_file(GDW_DIR / "GDW_barriers_v1_0.shp")
    if reservoirs.crs is None:
        reservoirs = reservoirs.set_crs("EPSG:4326")
    if barriers.crs is None:
        barriers = barriers.set_crs("EPSG:4326")
    return reservoirs.to_crs("EPSG:4326"), barriers.to_crs("EPSG:4326")


def classify_lakes(
    lakes_gdf: gpd.GeoDataFrame,
    obs: pd.DataFrame,
    params: dict | None = None,
) -> pd.DataFrame:
    """
    Classify each lake as managed_reservoir, natural_lake, or uncertain.

    Parameters
    ----------
    lakes_gdf  : GeoDataFrame with lake_id and geometry (centroids or polygons)
    obs        : filtered observations (used to get p_res_id per lake)
    params     : optional threshold overrides

    Returns
    -------
    DataFrame with columns: lake_id, water_body_type, gdw_reservoir_id,
                             gdw_barrier_id, reservoir_use, tier
    """
    cfg = load_config()
    p = params or {}
    buffer_m = p.get("gdw_barrier_buffer_m", cfg["classification"]["gdw_barrier_buffer_baseline_m"])
    uncertain_size = cfg["classification"]["uncertain_size_threshold_km2"]

    gdw_res, gdw_bar = load_gdw_layers()

    # --- Tier 1: SWOT p_res_id ---
    # p_res_id uses -1e8 as fill value; valid GDW IDs are positive integers
    p_res = (
        obs[obs["p_res_id"].notna() & (obs["p_res_id"] > 0)]
        .groupby("lake_id")["p_res_id"]
        .first()
        .reset_index()
        .rename(columns={"p_res_id": "swot_p_res_id"})
    )
    p_res["swot_p_res_id"] = p_res["swot_p_res_id"].astype("Int64")

    # --- Compute lake centroids for spatial matching ---
    lakes_centroids = lakes_gdf.copy()
    if lakes_centroids.geometry.geom_type.isin(["Polygon", "MultiPolygon"]).any():
        lakes_centroids["geometry"] = lakes_centroids.geometry.centroid
    lakes_centroids = lakes_centroids.to_crs("EPSG:4326")

    # --- Tier 2: Intersection with GDW reservoir polygons ---
    res_cols = ["geometry"]
    if "GDW_ID" in gdw_res.columns:
        res_cols.append("GDW_ID")
    if "USE_TYPE" in gdw_res.columns:
        res_cols.append("USE_TYPE")
    elif "MAIN_USE" in gdw_res.columns:
        res_cols.append("MAIN_USE")

    tier2 = gpd.sjoin(
        lakes_centroids[["lake_id", "geometry"]],
        gdw_res[res_cols],
        predicate="within",
        how="left",
    ).rename(columns={"GDW_ID": "gdw_reservoir_id",
                       "USE_TYPE": "reservoir_use",
                       "MAIN_USE": "reservoir_use"})

    gdw_res_id_col = "gdw_reservoir_id" if "gdw_reservoir_id" in tier2.columns else None
    use_col = "reservoir_use" if "reservoir_use" in tier2.columns else None

    tier2_match = tier2.dropna(subset=["index_right"]).groupby("lake_id").first().reset_index()

    # --- Tier 3: Proximity to GDW dam/barrier points ---
    # Project to UTM Zone 44N (covers most of India)
    lakes_proj = lakes_centroids[["lake_id", "geometry"]].to_crs("EPSG:32644")
    bars_proj = gdw_bar.to_crs("EPSG:32644").copy()

    bar_id_col = next((c for c in ["GDW_ID", "DAM_ID", "FID"] if c in bars_proj.columns), None)
    bar_cols = ["geometry"] + ([bar_id_col] if bar_id_col else [])
    bars_buf = bars_proj[bar_cols].copy()
    bars_buf["geometry"] = bars_buf.geometry.buffer(buffer_m)

    tier3 = gpd.sjoin(
        lakes_proj,
        bars_buf,
        predicate="intersects",
        how="left",
    )
    if bar_id_col:
        tier3 = tier3.rename(columns={bar_id_col: "gdw_barrier_id"})
    tier3_match = tier3.dropna(subset=["index_right"]).groupby("lake_id").first().reset_index()

    # --- Compute per-lake mean area from observations ---
    lake_mean_area = obs.groupby("lake_id")["area_total"].median().rename("area_median_km2")

    # --- Assemble classification ---
    all_lakes = pd.DataFrame({"lake_id": lakes_gdf["lake_id"].astype(str)})
    all_lakes = all_lakes.merge(p_res, on="lake_id", how="left")
    all_lakes = all_lakes.merge(lake_mean_area, on="lake_id", how="left")

    tier2_ids = set(tier2_match["lake_id"].astype(str))
    tier3_ids = set(tier3_match["lake_id"].astype(str))

    # GDW reservoir_use / gdw_id enrichment
    if gdw_res_id_col:
        t2_enrich = tier2_match.set_index("lake_id")[[gdw_res_id_col]].rename(
            columns={gdw_res_id_col: "gdw_reservoir_id"})
        all_lakes = all_lakes.merge(t2_enrich, on="lake_id", how="left")
    else:
        all_lakes["gdw_reservoir_id"] = pd.NA

    if use_col:
        t2_use = tier2_match.set_index("lake_id")[[use_col]].rename(
            columns={use_col: "reservoir_use"})
        all_lakes = all_lakes.merge(t2_use, on="lake_id", how="left")
    else:
        all_lakes["reservoir_use"] = pd.NA

    if "gdw_barrier_id" in tier3_match.columns:
        t3_enrich = tier3_match.set_index("lake_id")[["gdw_barrier_id"]]
        all_lakes = all_lakes.merge(t3_enrich, on="lake_id", how="left")
    else:
        all_lakes["gdw_barrier_id"] = pd.NA

    def _classify(row):
        lid = str(row["lake_id"])
        # Tier 1 — certain: SWOT's own p_res_id references a GDW ID directly
        if pd.notna(row.get("swot_p_res_id")):
            return "managed_reservoir", 1
        # Tier 2/3 — spatial GDW match only, no p_res_id: not certain enough
        # for training; route to the application (uncertain) pool instead.
        if lid in tier2_ids:
            return "uncertain", 2
        if lid in tier3_ids:
            return "uncertain", 3
        # No GDW match at all: uncertain if small, else natural_lake
        area = row.get("area_median_km2", float("nan"))
        if pd.isna(area) or area < uncertain_size:
            return "uncertain", 0
        return "natural_lake", 0

    results = all_lakes.apply(lambda r: _classify(r), axis=1, result_type="expand")
    results.columns = ["water_body_type", "tier"]
    all_lakes[["water_body_type", "tier"]] = results

    cols = ["lake_id", "water_body_type", "tier", "swot_p_res_id",
            "gdw_reservoir_id", "gdw_barrier_id", "reservoir_use", "area_median_km2"]
    return all_lakes[[c for c in cols if c in all_lakes.columns]]


def classification_summary(clf: pd.DataFrame) -> pd.DataFrame:
    """Print counts and percentages by water_body_type."""
    summary = clf["water_body_type"].value_counts().rename("n_lakes").reset_index()
    summary.columns = ["water_body_type", "n_lakes"]
    summary["pct"] = (100 * summary["n_lakes"] / summary["n_lakes"].sum()).round(1)
    return summary
