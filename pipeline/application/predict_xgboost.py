"""
Apply the final XGBoost model (outputs/Models/relwse/, trained on all labeled
lakes) to the application lakes. Class 1 = managed_reservoir.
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
MODEL_PATH = ROOT / "outputs" / "Models" / "relwse" / "xgboost_model.pkl"

# =====================================================
# LOAD
# =====================================================

X = np.load(os.path.join(APP_DIR, "application_xgb.npy"))
lake_ids = np.load(os.path.join(APP_DIR, "application_xgb_lake_ids.npy"))

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

print("XGBoost features:", X.shape)

# =====================================================
# PREDICT
# =====================================================

prob_managed = model.predict_proba(X)[:, 1]
pred = (prob_managed >= 0.5).astype(int)

results = pd.DataFrame({
    "lake_id": lake_ids,
    "prob_managed": prob_managed,
    "prediction_class": pred,
    "predicted_label": np.where(pred == 1, "managed_reservoir", "natural_lake"),
})

out = os.path.join(APP_DIR, "xgboost_predictions.csv")
results.to_csv(out, index=False)

print(results["predicted_label"].value_counts().to_string())
print("Saved:", out)
