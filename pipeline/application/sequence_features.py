"""
Sequence input for MiniROCKET, InceptionTime and BiGRU on the application
(unlabeled) lakes. Replaces mini_inception_features.py and BiGRU_features.py:
all three models now share one input, built exactly as in cv/build_cv_dataset.py.

Per lake (sorted by time): channels wse_rel, wse_std, area_coverage, log_dt
(log1p of days since the previous observation, 0 for the first), the most
recent SEQ_LEN observations, left-padded with zeros. Saved unscaled; each
predict script applies its model's saved scaler.
"""

import json
import os

import numpy as np
import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

# =====================================================
# PATHS
# =====================================================

APPLICATION_OBS = (
    ROOT / "outputs" / "filtered_data" / "unlabeled" / "unlabeled_obs_relwse.parquet"
)

MODEL_META = ROOT / "outputs" / "Models" / "relwse" / "minirocket_meta.json"

SAVE_DIR = str(ROOT / "outputs" / "Application")
os.makedirs(SAVE_DIR, exist_ok=True)

# Sequence length and channels must match training
with open(MODEL_META) as f:
    meta = json.load(f)

SEQ_LEN = meta["seq_len"]
CHANNELS = meta["channels"]

# =====================================================
# LOAD AND ADD TIME INTERVAL
# =====================================================

df = pd.read_parquet(
    APPLICATION_OBS,
    columns=["lake_id", "time_str", "wse_rel", "wse_std", "area_coverage"]
)
df["time_str"] = pd.to_datetime(df["time_str"])
df = df.sort_values(["lake_id", "time_str"]).reset_index(drop=True)

dt_days = df.groupby("lake_id")["time_str"].diff().dt.total_seconds() / 86400
df["log_dt"] = np.log1p(dt_days.fillna(0.0))

assert not df[CHANNELS].isna().any().any(), "NaN in sequence channels"

print("Loaded application observations:", df.shape)

# =====================================================
# BUILD SEQUENCES
# =====================================================

lake_ids, lengths, X = [], [], []

for lake_id, g in df.groupby("lake_id", sort=True):
    seq = g[CHANNELS].values[-SEQ_LEN:]
    pad = np.zeros((SEQ_LEN - len(seq), len(CHANNELS)))
    X.append(np.vstack([pad, seq]))
    lake_ids.append(lake_id)
    lengths.append(len(seq))

X = np.array(X, dtype=np.float32)

print("X shape:", X.shape, "channels:", CHANNELS)

# =====================================================
# SAVE
# =====================================================

out = os.path.join(SAVE_DIR, "application_sequences.npz")
np.savez(out, X=X, lengths=np.array(lengths),
         lake_ids=np.array(lake_ids, dtype="U"), channels=np.array(CHANNELS))

print("Saved:", out)
