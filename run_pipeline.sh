#!/usr/bin/env bash
# Full pipeline: raw SWOT LakeSP export -> figures and published results.
# Run from the repository root with the inputs in data/ (see data/README.md).
set -euo pipefail
cd "$(dirname "$0")"

echo "== 1. data preparation"
for s in 01_extract_study_area 02_quality_filter 03_label_lakes \
         04_split_labeled_unlabeled 05_relative_wse 06_lake_geography; do
  python "pipeline/data_prep/$s.py"
done

echo "== 2. cross-validation, ablation, final models"
python pipeline/cv/build_xgboost_features.py
python pipeline/cv/build_cv_dataset.py
python pipeline/cv/run_cv.py --model swing --final
python pipeline/cv/run_cv.py --model xgboost --final
for m in minirocket inceptiontime bigru; do
  python pipeline/cv/run_cv.py --model "$m" --final
  python pipeline/cv/run_cv.py --model "$m" --order shuffled
done
python pipeline/cv/summarize_cv.py

echo "== 3. application to the unlabelled lakes"
python pipeline/application/xgboost_features.py
python pipeline/application/sequence_features.py
for m in xgboost minirocket inceptiontime bigru; do
  python "pipeline/application/predict_$m.py"
done
python pipeline/application/merge_model_predictions.py

echo "== 4. figures, tables and published results"
python pipeline/figures/make_figures.py
python pipeline/export_results.py
