"""
5-fold cross-validation of the swing baseline and the four models on the shared
folds from build_cv_dataset.py (labeled / training data only).

    python pipeline/cv/run_cv.py --model bigru --order shuffled
    python pipeline/cv/run_cv.py --model xgboost --final

--model   swing | xgboost | minirocket | inceptiontime | bigru
--order   ordered (default) | shuffled  — the ablation: observation order within
          each lake randomly permuted. Only meaningful for the sequence models.
--final   after CV, refit on all labeled lakes (ordered) and save to
          outputs/Models/relwse/ for the application stage.

Positive class = managed_reservoir. Per-fold metrics are computed on the held-out
fold; sequence channels are standardised with statistics from the training folds
only (padding stays 0). Keras models stop early on a stratified 20% validation
split of the training folds.

Outputs in outputs/CV/: metrics_<model>_<order>.csv, oof_<model>_<order>.csv
"""

import argparse
import json
import pickle
import time

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
CV_DIR = ROOT / "outputs" / "CV"
XGB_DIR = ROOT / "outputs" / "XGBoost"
MODEL_DIR = ROOT / "outputs" / "Models" / "relwse"
SEED = 42

SEQUENCE_MODELS = {"minirocket", "inceptiontime", "bigru"}

# ----------------------------
# Helpers
# ----------------------------


def scale_sequences(X_train, X_other, len_train, len_other):
    """Standardise each channel on the real (non-padded) training rows; keep padding 0."""
    T = X_train.shape[1]
    real_tr = np.arange(T)[None, :] >= (T - len_train[:, None])
    real_ot = np.arange(T)[None, :] >= (T - len_other[:, None])
    mean = X_train[real_tr].mean(axis=0)
    std = X_train[real_tr].std(axis=0)
    std[std == 0] = 1.0
    out = []
    for X, real in [(X_train, real_tr), (X_other, real_ot)]:
        Xs = np.where(real[..., None], (X - mean) / std, 0.0).astype(np.float32)
        out.append(Xs)
    return out[0], out[1], {"mean": mean, "std": std}


def best_threshold(score, y):
    """Threshold on a 1-D score that maximises balanced accuracy (managed = high score)."""
    cands = np.unique(score)
    accs = [balanced_accuracy_score(y, (score >= c).astype(int)) for c in cands]
    return float(cands[int(np.argmax(accs))])


def inner_split(n, y):
    return train_test_split(np.arange(n), test_size=0.2, stratify=y, random_state=SEED)


# ----------------------------
# Models: fit on train, return (score, threshold-free prediction) for test
# ----------------------------


def fit_swing(Xtr, ytr, Xte):
    thr = best_threshold(Xtr, ytr)
    return Xte, (Xte >= thr).astype(int), {"threshold_m": thr}


def fit_xgboost(Xtr, ytr, Xte):
    from xgboost import XGBClassifier
    model = XGBClassifier(n_estimators=500, max_depth=5, learning_rate=0.03,
                          subsample=0.8, colsample_bytree=0.8,
                          random_state=SEED, n_jobs=-1)
    model.fit(Xtr, ytr)
    p = model.predict_proba(Xte)[:, 1]
    return p, (p >= 0.5).astype(int), model


def fit_minirocket(Xtr, ytr, Xte):
    from sklearn.linear_model import RidgeClassifierCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sktime.transformations.panel.rocket import MiniRocketMultivariate
    # Same steps as sktime RocketClassifier(rocket_transform="minirocket"), built
    # explicitly so the ridge decision function can be used for AUC. The transform
    # is applied outside the sklearn Pipeline (sktime transformers break inside it).
    transform = MiniRocketMultivariate(random_state=SEED, n_jobs=-1)
    Ftr = transform.fit_transform(np.transpose(Xtr, (0, 2, 1)))
    clf = make_pipeline(StandardScaler(with_mean=False),
                        RidgeClassifierCV(alphas=np.logspace(-3, 3, 10)))
    clf.fit(np.asarray(Ftr), ytr)
    s = clf.decision_function(np.asarray(transform.transform(np.transpose(Xte, (0, 2, 1)))))
    return s, (s > 0).astype(int), {"transform": transform, "classifier": clf}


def _keras_fit(model, Xtr, ytr):
    import tensorflow as tf
    i_fit, i_val = inner_split(len(ytr), ytr)
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    hist = model.fit(Xtr[i_fit], ytr[i_fit], validation_data=(Xtr[i_val], ytr[i_val]),
                     epochs=50, batch_size=32, verbose=0,
                     callbacks=[tf.keras.callbacks.EarlyStopping(
                         monitor="val_loss", patience=10, restore_best_weights=True)])
    return len(hist.history["loss"])


def fit_inceptiontime(Xtr, ytr, Xte):
    import tensorflow as tf
    from tensorflow.keras import layers
    tf.keras.utils.set_random_seed(SEED)

    # Same architecture as inception_time/train_inceptionTime.py
    def inception_module(x):
        branches = [layers.Conv1D(32, k, padding="same", activation="relu")(x)
                    for k in (10, 20, 40)]
        pool = layers.MaxPool1D(pool_size=3, strides=1, padding="same")(x)
        branches.append(layers.Conv1D(32, 1, activation="relu")(pool))
        x = layers.Concatenate()(branches)
        x = layers.BatchNormalization()(x)
        return layers.Activation("relu")(x)

    inp = layers.Input(shape=Xtr.shape[1:])
    x = inception_module(inception_module(inception_module(inp)))
    x = layers.GlobalAveragePooling1D()(x)
    model = tf.keras.Model(inp, layers.Dense(1, activation="sigmoid")(x))
    epochs = _keras_fit(model, Xtr, ytr)
    p = model.predict(Xte, verbose=0).ravel()
    print(f"    epochs run: {epochs}")
    return p, (p >= 0.5).astype(int), model


def fit_bigru(Xtr, ytr, Xte):
    import tensorflow as tf
    from tensorflow.keras import layers
    tf.keras.utils.set_random_seed(SEED)

    # Same architecture as bigru/train_bigru.py; Masking skips the zero padding
    model = tf.keras.Sequential([
        layers.Input(shape=Xtr.shape[1:]),
        layers.Masking(mask_value=0.0),
        layers.Bidirectional(layers.GRU(64, return_sequences=True)),
        layers.Dropout(0.3),
        layers.Bidirectional(layers.GRU(32)),
        layers.Dropout(0.3),
        layers.Dense(32, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])
    epochs = _keras_fit(model, Xtr, ytr)
    p = model.predict(Xte, verbose=0).ravel()
    print(f"    epochs run: {epochs}")
    return p, (p >= 0.5).astype(int), model


FIT = {"swing": fit_swing, "xgboost": fit_xgboost, "minirocket": fit_minirocket,
       "inceptiontime": fit_inceptiontime, "bigru": fit_bigru}

# ----------------------------
# Main
# ----------------------------

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True, choices=list(FIT))
parser.add_argument("--order", default="ordered", choices=["ordered", "shuffled"])
parser.add_argument("--final", action="store_true")
args = parser.parse_args()

data = np.load(CV_DIR / "cv_dataset.npz")
folds = pd.read_csv(CV_DIR / "folds.csv", dtype={"lake_id": str})
lake_ids = data["lake_ids"].astype(str)
assert (folds["lake_id"].values == lake_ids).all(), "folds and dataset out of sync"
y = data["y"]
fold = folds["fold"].values
lengths = data["lengths"]

if args.model == "swing":
    X = data["swing"]
elif args.model == "xgboost":
    X_xgb = np.load(XGB_DIR / "X_xgb.npy")
    xgb_ids = np.load(XGB_DIR / "lake_ids_xgb.npy").astype(str)
    order = pd.Series(np.arange(len(xgb_ids)), index=xgb_ids).loc[lake_ids].values
    X = X_xgb[order]
else:
    X = data["X_ordered"] if args.order == "ordered" else data["X_shuffled"]

if args.order == "shuffled" and args.model not in SEQUENCE_MODELS:
    raise SystemExit("--order shuffled only applies to sequence models")

print(f"{args.model} / {args.order}: X {X.shape}, {len(y):,} lakes")

rows = []
oof = np.full(len(y), np.nan)
oof_pred = np.full(len(y), -1)

for k in range(fold.max() + 1):
    t0 = time.time()
    tr, te = fold != k, fold == k
    Xtr, Xte = X[tr], X[te]
    if args.model in SEQUENCE_MODELS:
        Xtr, Xte, _ = scale_sequences(Xtr, Xte, lengths[tr], lengths[te])

    score, pred, _ = FIT[args.model](Xtr, y[tr], Xte)
    oof[te], oof_pred[te] = score, pred

    rows.append({"model": args.model, "order": args.order, "fold": k,
                 "n_test": int(te.sum()),
                 "balanced_accuracy": balanced_accuracy_score(y[te], pred),
                 "f1_managed": f1_score(y[te], pred),
                 "auc": roc_auc_score(y[te], score),
                 "accuracy": accuracy_score(y[te], pred),
                 "seconds": round(time.time() - t0, 1)})
    r = rows[-1]
    print(f"  fold {k}: bal_acc {r['balanced_accuracy']:.3f}  F1 {r['f1_managed']:.3f}  "
          f"AUC {r['auc']:.3f}  ({r['seconds']}s)")

metrics = pd.DataFrame(rows)
tag = f"{args.model}_{args.order}"
metrics.to_csv(CV_DIR / f"metrics_{tag}.csv", index=False)
pd.DataFrame({"lake_id": lake_ids, "label": y, "fold": fold,
              "score": oof, "pred": oof_pred}).to_csv(CV_DIR / f"oof_{tag}.csv", index=False)

m = metrics[["balanced_accuracy", "f1_managed", "auc", "accuracy"]]
print("  mean ± sd: " + "  ".join(f"{c} {m[c].mean():.3f}±{m[c].std():.3f}" for c in m))

# ----------------------------
# Final model on all labeled lakes
# ----------------------------

if args.final:
    if args.order != "ordered":
        raise SystemExit("--final is only for the ordered data")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    Xall = X
    meta = {"model": args.model, "n_lakes": int(len(y)), "positive_class": "managed_reservoir"}
    if args.model in SEQUENCE_MODELS:
        Xall, _, scaler = scale_sequences(X, X[:1], lengths, lengths[:1])
        np.savez(MODEL_DIR / f"{args.model}_scaler.npz", **scaler,
                 channels=data["channels"])
        meta["seq_len"] = int(X.shape[1])
        meta["channels"] = data["channels"].tolist()
    _, _, model = FIT[args.model](Xall, y, Xall[:1])
    if args.model == "swing":
        meta.update(model)
    elif args.model in ("inceptiontime", "bigru"):
        model.save(MODEL_DIR / f"{args.model}_model.keras")
    else:
        with open(MODEL_DIR / f"{args.model}_model.pkl", "wb") as f:
            pickle.dump(model, f)
    with open(MODEL_DIR / f"{args.model}_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  final model saved to {MODEL_DIR}")
