"""
Step 2 - apply the SWOT quality filters (Table 1 of the paper) in sequence.

Thresholds are read from config/filter_params.yaml. The LakeSP `wse` is already
referenced to the geoid with all geophysical corrections applied, so it is used as
distributed; no further correction is made here.

    python pipeline/data_prep/02_quality_filter.py

Input:   outputs/obs_raw.parquet
Outputs: outputs/filtered_data/obs_clean.parquet   observations passing all filters
         outputs/filtered_data/filter_audit.csv    observations removed per filter
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.filters import apply_all_filters, print_audit

OUT = ROOT / "outputs" / "filtered_data"
OUT.mkdir(parents=True, exist_ok=True)

obs_raw = pd.read_parquet(ROOT / "outputs" / "obs_raw.parquet")
print(f"Raw observations: {len(obs_raw):,}")

obs_clean, audit = apply_all_filters(obs_raw)
print_audit(audit)
print(f"Lakes remaining: {obs_clean['lake_id'].nunique():,}")

audit.to_csv(OUT / "filter_audit.csv", index=False)
obs_clean.to_parquet(OUT / "obs_clean.parquet", index=False)
print(f"Saved {OUT / 'obs_clean.parquet'}")
