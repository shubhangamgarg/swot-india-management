"""
SWOT-specific quality filtering with per-stage rejection audit log.

Each filter is applied in sequence. An audit DataFrame is returned
alongside the filtered data so rejection counts can be reported.
"""

import pandas as pd
from src.load import load_config


def apply_all_filters(obs: pd.DataFrame, params: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Apply all quality filters sequentially.

    Parameters
    ----------
    obs : raw observations DataFrame
    params : optional override dict; defaults to config/filter_params.yaml

    Returns
    -------
    filtered : observations that passed all filters
    audit : DataFrame with (filter_name, n_before, n_after, n_rejected) per stage
    """
    cfg = load_config()
    p = params or {}

    audit_rows = []
    df = obs.copy()

    def _record(name: str, before: int, after: int):
        audit_rows.append({"filter": name, "n_before": before, "n_after": after,
                            "n_rejected": before - after})

    # 1. Primary quality flag
    n = len(df)
    valid_qf = p.get("quality_f_valid", cfg["quality"]["quality_f_valid"])
    df = df[df["quality_f"].isin(valid_qf)]
    _record(f"quality_f in {valid_qf}", n, len(df))

    # 2. WSE uncertainty
    n = len(df)
    wse_u_thresh = p.get("wse_u", cfg["wse_uncertainty"]["baseline"])
    df = df[df["wse_u"] < wse_u_thresh]
    _record(f"wse_u < {wse_u_thresh} m", n, len(df))

    # 3. Dark fraction
    n = len(df)
    dark_thresh = p.get("dark_frac", cfg["dark_fraction"]["baseline"])
    df = df[df["dark_frac"] < dark_thresh]
    _record(f"dark_frac < {dark_thresh}", n, len(df))

    # 4. Layover
    n = len(df)
    layovr_thresh = p.get("layovr_val", cfg["layover"]["baseline"])
    df = df[df["layovr_val"] < layovr_thresh]
    _record(f"layovr_val < {layovr_thresh}", n, len(df))

    # 5. Ice climatology flag
    n = len(df)
    df = df[df["ice_clim_f"] == cfg["ice"]["ice_clim_f"]]
    _record("ice_clim_f == 0", n, len(df))

    # 6. Ice dynamic flag (-999 is fill value → treat as no-ice)
    n = len(df)
    valid_ice_dyn = cfg["ice"]["ice_dyn_f_valid"]
    df = df[df["ice_dyn_f"].isin(valid_ice_dyn)]
    _record("ice_dyn_f in [0, -999]", n, len(df))

    # 7. Partial coverage: area_detct / area_total >= threshold
    n = len(df)
    min_cov = cfg["partial_observation"]["min_area_coverage"]
    df["area_coverage"] = df["area_detct"] / df["area_total"].replace(0, float("nan"))
    df = df[(df["partial_f"] == 0) | (df["area_coverage"] >= min_cov)]
    _record(f"partial_f==0 or area_coverage >= {min_cov}", n, len(df))

    # 8. Cross-track distance within valid swath range
    n = len(df)
    xtrk_min = cfg["cross_track_distance"]["min_m"]
    xtrk_max = cfg["cross_track_distance"]["max_m"]
    df = df[(df["xtrk_dist"].abs() >= xtrk_min) & (df["xtrk_dist"].abs() <= xtrk_max)]
    _record(f"xtrk_dist in [{xtrk_min/1000:.0f}, {xtrk_max/1000:.0f}] km", n, len(df))

    # 9. Cross-over calibration quality
    n = len(df)
    valid_cal = cfg["crossover_calibration"]["valid_values"]
    df = df[df["xovr_cal_q"].isin(valid_cal)]
    _record(f"xovr_cal_q in {valid_cal}", n, len(df))

    # 10. Minimum valid passes per lake
    n = len(df)
    min_obs = cfg["minimum_observations"]["per_lake_total"]
    lake_counts = df.groupby("lake_id")["obs_id"].count()
    valid_lakes = lake_counts[lake_counts >= min_obs].index
    df = df[df["lake_id"].isin(valid_lakes)]
    _record(f">= {min_obs} valid passes per lake", n, len(df))

    audit = pd.DataFrame(audit_rows)
    return df.reset_index(drop=True), audit


def print_audit(audit: pd.DataFrame) -> None:
    """Pretty-print the filter audit table."""
    print(f"\n{'Filter':<45} {'Before':>10} {'After':>10} {'Rejected':>10} {'% kept':>8}")
    print("-" * 88)
    for _, row in audit.iterrows():
        pct = 100 * row["n_after"] / row["n_before"] if row["n_before"] > 0 else 0
        print(f"{row['filter']:<45} {row['n_before']:>10,} {row['n_after']:>10,} "
              f"{row['n_rejected']:>10,} {pct:>7.1f}%")
    print(f"\nFinal kept: {audit.iloc[-1]['n_after']:,} "
          f"({100*audit.iloc[-1]['n_after']/audit.iloc[0]['n_before']:.1f}% of input)")
