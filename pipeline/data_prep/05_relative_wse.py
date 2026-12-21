"""
Step 5 - replace absolute WSE with a per-lake relative WSE and drop lake-size columns,
for both the labeled and unlabeled sets made by 04_split_labeled_unlabeled.py.

Per lake:
  1. Drop WSE outliers: |wse - median| > 5 * 1.4826 * MAD  and  > 1 m.
  2. Baseline = 5th percentile of the remaining wse.
  3. wse_rel = wse - baseline  (metres above the lake's low level).

Absolute WSE (wse) and area columns (area_total,
area_detct and their uncertainties) are removed: absolute WSE encodes the
lake's elevation (geography) and area is part of the natural_lake label rule.
area_coverage (observed fraction of the lake) is kept.

Outputs, per set:
  <set>/<set>_obs_relwse.parquet   observations used for model training/application
Plus wse_baseline_audit.csv (one row per lake). Its wse_median / wse_baseline
columns are absolute heights, kept for traceability only — never use as features.
"""

import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "outputs" / "filtered_data"

MAD_K = 5.0            # outlier threshold in robust standard deviations
MIN_DEV_M = 1.0        # ... and at least this many metres from the lake median
BASELINE_Q = 0.05      # baseline percentile

DROP_COLS = ["wse", "area_total", "area_tot_u", "area_detct", "area_det_u"]

audits = []

for name in ["labeled", "unlabeled"]:
    obs = pd.read_parquet(DATA_DIR / name / f"{name}_obs.parquet")
    n_in = len(obs)

    # ----------------------------
    # Outliers
    # ----------------------------

    g = obs.groupby("lake_id")["wse"]
    dev = (obs["wse"] - g.transform("median")).abs()
    mad = dev.groupby(obs["lake_id"]).transform("median")
    outlier = (dev > MAD_K * 1.4826 * mad) & (dev > MIN_DEV_M)

    # ----------------------------
    # Baseline and relative WSE
    # ----------------------------

    kept = obs[~outlier].copy()
    baseline = kept.groupby("lake_id")["wse"].transform(lambda s: s.quantile(BASELINE_Q))
    kept.insert(kept.columns.get_loc("wse"), "wse_rel", kept["wse"] - baseline)

    audit = pd.DataFrame({
        "n_obs": obs.groupby("lake_id").size(),
        "n_outliers": outlier.groupby(obs["lake_id"]).sum(),
        "wse_median": g.median(),
        "wse_baseline": kept.groupby("lake_id")["wse"].quantile(BASELINE_Q),
        "wse_rel_p95": kept.groupby("lake_id")["wse_rel"].quantile(0.95),
    }).reset_index()
    audit.insert(1, "set", name)
    audits.append(audit)

    kept = kept.drop(columns=DROP_COLS)
    assert kept["lake_id"].nunique() == obs["lake_id"].nunique(), "lake lost"

    kept.to_parquet(DATA_DIR / name / f"{name}_obs_relwse.parquet", index=False)

    print(f"{name:10s} {n_in:>10,} obs -> {len(kept):>10,} "
          f"({outlier.sum():,} outliers, {outlier.mean():.1%}), "
          f"{kept['lake_id'].nunique():,} lakes")

pd.concat(audits).to_csv(DATA_DIR / "wse_baseline_audit.csv", index=False)
print(f"Saved {DATA_DIR / 'wse_baseline_audit.csv'}")
