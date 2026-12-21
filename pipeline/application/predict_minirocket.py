"""
Apply the final MiniROCKET model (outputs/Models/relwse/, trained on all labeled
lakes) to the application lakes. Class 1 = managed_reservoir; the score is the
ridge decision function (> 0 means managed), not a probability.
"""

import os
import pickle

import numpy as np
import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]

# =====================================================
# PATHS
# =====================================================

APP_DIR = str(ROOT / "outputs" / "Application")
MODEL_DIR = ROOT / "outputs" / "Models" / "relwse"

# =====================================================
# LOAD
# =====================================================

data = np.load(os.path.join(APP_DIR, "application_sequences.npz"))
X, lengths, lake_ids = data["X"], data["lengths"], data["lake_ids"]

scaler = np.load(MODEL_DIR / "minirocket_scaler.npz")
assert (scaler["channels"] == data["channels"]).all(), "channel mismatch"

with open(MODEL_DIR / "minirocket_model.pkl", "rb") as f:
    model = pickle.load(f)

# Standardise real rows with the training statistics; padding stays 0
T = X.shape[1]
real = np.arange(T)[None, :] >= (T - lengths[:, None])
X = np.where(real[..., None], (X - scaler["mean"]) / scaler["std"], 0.0).astype(np.float32)

print("Sequences:", X.shape)

# =====================================================
# PREDICT (in batches to limit memory of the 10k-feature transform)
# =====================================================

scores = []
for start in range(0, len(X), 10_000):
    batch = np.transpose(X[start:start + 10_000], (0, 2, 1))
    features = np.asarray(model["transform"].transform(batch))
    scores.append(model["classifier"].decision_function(features))
    print(f"  {min(start + 10_000, len(X)):,} / {len(X):,}")

score = np.concatenate(scores)
pred = (score > 0).astype(int)

results = pd.DataFrame({
    "lake_id": lake_ids,
    "score_managed": score,
    "prediction_class": pred,
    "predicted_label": np.where(pred == 1, "managed_reservoir", "natural_lake"),
})

out = os.path.join(APP_DIR, "minirocket_predictions.csv")
results.to_csv(out, index=False)

print(results["predicted_label"].value_counts().to_string())
print("Saved:", out)
