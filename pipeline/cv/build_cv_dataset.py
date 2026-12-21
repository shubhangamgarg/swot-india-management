"""
Build the shared cross-validation dataset for all four models + the swing baseline,
from the labeled relative-WSE observations (training data only).

Per lake (sorted by time):
  channels  wse_rel, wse_std, area_coverage, log_dt
            log_dt = log1p(days since the previous observation), 0 for the first one.
            This is the time-interval channel that makes the sequence models time-aware.
  sequence  the most recent SEQ_LEN observations, left-padded with zeros.
  shuffled  ablation copy: the real (non-padded) rows of each lake randomly permuted,
            all channels together. Keeps the values and gaps, destroys order/timing.
  swing     p95 - p5 of wse_rel over all of the lake's observations (baseline rule).

Folds: StratifiedKFold(5) over lakes, so every lake is in exactly one test fold.
Labels: 1 = managed_reservoir, 0 = natural_lake.

Outputs in outputs/CV/:
  cv_dataset.npz   X_ordered, X_shuffled (n, SEQ_LEN, 4; unscaled), lengths, y,
                   lake_ids, swing, channels
  folds.csv        lake_id, label, fold
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
OBS_PATH = ROOT / "outputs" / "filtered_data" / "labeled" / "labeled_obs_relwse.parquet"
OUT_DIR = ROOT / "outputs" / "CV"

SEQ_LEN = 64           # covers ~93% of lakes in full (median 19 obs, p90 55)
N_FOLDS = 5
SEED = 42
CHANNELS = ["wse_rel", "wse_std", "area_coverage", "log_dt"]

# ----------------------------
# Load and add time interval
# ----------------------------

df = pd.read_parquet(OBS_PATH, columns=["lake_id", "time_str", "wse_rel", "wse_std",
                                        "area_coverage", "water_body_type"])
df["time_str"] = pd.to_datetime(df["time_str"])
df = df.sort_values(["lake_id", "time_str"]).reset_index(drop=True)

dt_days = df.groupby("lake_id")["time_str"].diff().dt.total_seconds() / 86400
df["log_dt"] = np.log1p(dt_days.fillna(0.0))

assert not df[CHANNELS].isna().any().any(), "NaN in sequence channels"

# ----------------------------
# Build sequences
# ----------------------------

rng = np.random.default_rng(SEED)
lake_ids, y, lengths, swing = [], [], [], []
X_ord = []
X_shuf = []

for lake_id, g in df.groupby("lake_id", sort=True):
    wse_rel = g["wse_rel"].values
    swing.append(np.quantile(wse_rel, 0.95) - np.quantile(wse_rel, 0.05))

    seq = g[CHANNELS].values[-SEQ_LEN:]
    n = len(seq)
    pad = np.zeros((SEQ_LEN - n, len(CHANNELS)))

    X_ord.append(np.vstack([pad, seq]))
    X_shuf.append(np.vstack([pad, seq[rng.permutation(n)]]))

    lake_ids.append(lake_id)
    y.append(int(g["water_body_type"].iloc[0] == "managed_reservoir"))
    lengths.append(n)

X_ord = np.array(X_ord, dtype=np.float32)
X_shuf = np.array(X_shuf, dtype=np.float32)
y = np.array(y)
lake_ids = np.array(lake_ids, dtype=str)

# ----------------------------
# Folds
# ----------------------------

fold = np.empty(len(y), dtype=int)
skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
for k, (_, test_idx) in enumerate(skf.split(np.zeros(len(y)), y)):
    fold[test_idx] = k

# ----------------------------
# Save
# ----------------------------

OUT_DIR.mkdir(parents=True, exist_ok=True)
np.savez(OUT_DIR / "cv_dataset.npz", X_ordered=X_ord, X_shuffled=X_shuf,
         lengths=np.array(lengths), y=y, lake_ids=lake_ids, swing=np.array(swing),
         channels=np.array(CHANNELS))
pd.DataFrame({"lake_id": lake_ids, "label": y, "fold": fold}).to_csv(
    OUT_DIR / "folds.csv", index=False)

print(f"Lakes: {len(y):,}  (managed {y.sum():,}, natural {(1 - y).sum():,})")
print(f"Sequences: {X_ord.shape}, channels {CHANNELS}")
print(f"Truncated to {SEQ_LEN}: {(df.groupby('lake_id').size() > SEQ_LEN).sum():,} lakes")
print("Lakes per fold:", np.bincount(fold).tolist())
print(f"Saved to {OUT_DIR}")
