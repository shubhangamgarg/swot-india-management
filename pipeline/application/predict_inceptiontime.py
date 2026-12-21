"""
Apply the final InceptionTime model (outputs/Models/relwse/, trained on all
labeled lakes) to the application lakes. Class 1 = managed_reservoir.
"""

import os

import numpy as np
import pandas as pd
import tensorflow as tf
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

scaler = np.load(MODEL_DIR / "inceptiontime_scaler.npz")
assert (scaler["channels"] == data["channels"]).all(), "channel mismatch"

model = tf.keras.models.load_model(MODEL_DIR / "inceptiontime_model.keras")

# Standardise real rows with the training statistics; padding stays 0
T = X.shape[1]
real = np.arange(T)[None, :] >= (T - lengths[:, None])
X = np.where(real[..., None], (X - scaler["mean"]) / scaler["std"], 0.0).astype(np.float32)

print("Sequences:", X.shape)

# =====================================================
# PREDICT
# =====================================================

prob_managed = model.predict(X, batch_size=512, verbose=0).ravel()
pred = (prob_managed >= 0.5).astype(int)

results = pd.DataFrame({
    "lake_id": lake_ids,
    "prob_managed": prob_managed,
    "prediction_class": pred,
    "predicted_label": np.where(pred == 1, "managed_reservoir", "natural_lake"),
})

out = os.path.join(APP_DIR, "inceptiontime_predictions.csv")
results.to_csv(out, index=False)

print(results["predicted_label"].value_counts().to_string())
print("Saved:", out)
