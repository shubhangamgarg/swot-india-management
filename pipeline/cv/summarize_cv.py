"""
Collect outputs/CV/metrics_*.csv into one table (mean ± sd over the 5 folds) and the
ordered-vs-shuffled ablation for the sequence models.

Writes outputs/CV/cv_summary.csv and outputs/CV/ablation.csv.
"""

import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CV_DIR = ROOT / "outputs" / "CV"
METRICS = ["balanced_accuracy", "f1_managed", "auc", "accuracy"]
ORDER = ["swing", "xgboost", "minirocket", "inceptiontime", "bigru"]

df = pd.concat(pd.read_csv(f) for f in sorted(CV_DIR.glob("metrics_*.csv")))

summary = df.groupby(["model", "order"])[METRICS + ["seconds"]].agg(["mean", "std"])
summary.columns = [f"{m}_{s}" for m, s in summary.columns]
summary = summary.reset_index()
summary["model"] = pd.Categorical(summary["model"], ORDER, ordered=True)
summary = summary.sort_values(["model", "order"])
summary.to_csv(CV_DIR / "cv_summary.csv", index=False)

print("5-fold CV, labeled lakes (mean ± sd)\n")
for _, r in summary.iterrows():
    print(f"{r['model']:14s} {r['order']:9s} " + "  ".join(
        f"{m} {r[m + '_mean']:.3f}±{r[m + '_std']:.3f}" for m in ["balanced_accuracy", "f1_managed", "auc"]))

# Ablation: drop in each metric when observation order is shuffled (paired by fold)
wide = df.pivot_table(index=["model", "fold"], columns="order", values=METRICS)
rows = []
for model in wide.index.get_level_values("model").unique():
    w = wide.loc[model]
    if ("auc", "shuffled") not in w.columns or w[("auc", "shuffled")].isna().all():
        continue
    row = {"model": model}
    for m in METRICS:
        d = w[(m, "ordered")] - w[(m, "shuffled")]
        row[f"{m}_drop_mean"] = d.mean()
        row[f"{m}_drop_sd"] = d.std()
        row[f"{m}_folds_ordered_better"] = int((d > 0).sum())
    rows.append(row)

if rows:
    ablation = pd.DataFrame(rows)
    ablation.to_csv(CV_DIR / "ablation.csv", index=False)
    print("\nAblation (ordered − shuffled, paired by fold)\n")
    for _, r in ablation.iterrows():
        print(f"{r['model']:14s} AUC drop {r['auc_drop_mean']:+.3f}±{r['auc_drop_sd']:.3f} "
              f"(ordered better in {r['auc_folds_ordered_better']}/5 folds)  "
              f"bal_acc drop {r['balanced_accuracy_drop_mean']:+.3f}")
