# A hydrological fingerprint of management: distinguishing reservoirs from natural lakes across India using SWOT data

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25516699.svg)](https://doi.org/10.5281/zenodo.25516699)

Code and derived data for the article *"A hydrological fingerprint of management:
learning to distinguish reservoirs from natural lakes across India using SWOT data"*
(TODO: authors, journal, DOI).

The study tests whether water-surface elevation (WSE) dynamics observed by the
Surface Water and Ocean Topography (SWOT) mission can tell managed water bodies
from natural ones. Four classifiers (XGBoost, MiniROCKET, InceptionTime and a
bidirectional GRU) are trained on SWOT L2_HR_LakeSP time series, with Global Dam
Watch reservoirs as managed labels. They are then applied to 61,045 unlabelled
water bodies, 59,109 of them in India. Absolute elevation and lake area are
deliberately excluded from the inputs. Each lake is described only by its WSE
relative to its own low level and by the time between observations.

This repository contains:

- **`pipeline/`**: every step from the raw LakeSP export to the figures:
  - quality filtering
  - duplicate removal
  - relative WSE and outlier removal
  - labelling
  - 5-fold cross-validation and the order ablation
  - application
  - figures and tables
- **`results/`**: the derived data behind the paper:
  - per-lake labels and predictions
  - cross-validation results
  - the trained models
  - the training observations
  - every number quoted in the text

## Repository structure

```
config/filter_params.yaml        quality-filter and labelling thresholds
src/                             loading, filtering and GDW labelling functions
pipeline/
  data_prep/
    01_extract_study_area.py     study domain (HydroBASINS lev-4, 60-100 E, 5-40 N)
    02_quality_filter.py         SWOT quality filters (Table 1)
    03_label_lakes.py            GDW-based labels: managed / natural / unlabelled
    04_split_labeled_unlabeled.py  duplicate removal, lake-disjoint split
    05_relative_wse.py           per-lake outlier removal, relative WSE, drop area
    06_lake_geography.py         lake locations and Indian state of each lake
  cv/
    build_xgboost_features.py    16 per-lake summary features for XGBoost
    build_cv_dataset.py          shared sequences (64 x 4 channels) and 5 folds
    run_cv.py                    5-fold CV per model (+ shuffled-order ablation, final refit)
    summarize_cv.py              CV summary table and ablation
  application/
    xgboost_features.py, sequence_features.py   inputs for the unlabelled lakes
    predict_{xgboost,minirocket,inceptiontime,bigru}.py
    merge_model_predictions.py   majority vote and model agreement
  figures/make_figures.py        all figures, tables and figures/stats.json
  export_results.py              assembles results/ from outputs/
results/                         published derived data (see results/README.md)
run_pipeline.sh                  runs everything in order
```

## Input data

The raw inputs are not redistributed here. Place them under `data/` as described
in [`data/README.md`](data/README.md):

| Data | Source | Used for |
|---|---|---|
| SWOT L2_HR_LakeSP (Prior) observations and PLD lake polygons | NASA PO.DAAC | all time series |
| Global Dam Watch v1.0 (reservoirs, barriers) | Lehner et al. (2024) | labels |
| HydroBASINS Asia level 4 | Lehner & Grill (2013) | study domain |
| India country and state boundaries (Survey of India records) | Tiwari (2020) | maps, states |

## Installation

Tested with Python 3.14 on Linux, CPU only.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the results

Run all scripts from the repository root. To run everything in order:

```bash
bash run_pipeline.sh
```

Or run the steps individually:

```bash
# 1. data preparation
python pipeline/data_prep/01_extract_study_area.py
python pipeline/data_prep/02_quality_filter.py
python pipeline/data_prep/03_label_lakes.py
python pipeline/data_prep/04_split_labeled_unlabeled.py
python pipeline/data_prep/05_relative_wse.py
python pipeline/data_prep/06_lake_geography.py

# 2. cross-validation, ablation and final models
python pipeline/cv/build_xgboost_features.py
python pipeline/cv/build_cv_dataset.py
python pipeline/cv/run_cv.py --model swing --final
python pipeline/cv/run_cv.py --model xgboost --final
for m in minirocket inceptiontime bigru; do
  python pipeline/cv/run_cv.py --model $m --final
  python pipeline/cv/run_cv.py --model $m --order shuffled
done
python pipeline/cv/summarize_cv.py

# 3. application to the unlabelled lakes
python pipeline/application/xgboost_features.py
python pipeline/application/sequence_features.py
for m in xgboost minirocket inceptiontime bigru; do
  python pipeline/application/predict_$m.py
done
python pipeline/application/merge_model_predictions.py

# 4. figures, tables, quoted numbers, published results
python pipeline/figures/make_figures.py
python pipeline/export_results.py
```

Intermediate files go to `outputs/`, and figures and tables to `figures/` and
`tables/`. These folders are not tracked by git.

**Runtime.** Measured on a 28-core CPU without a GPU:
- Data preparation: a few minutes.
- Cross-validation, per fold: XGBoost ~1 s, MiniROCKET ~40 s, BiGRU ~4 min,
  InceptionTime ~20 min.
- The full CV with the ablation takes about 4 hours.

**Applying the published models without retraining.** Copy
`results/models/*` to `outputs/Models/relwse/` and
`results/models/xgboost_feature_names.pkl` to `outputs/XGBoost/feature_names.pkl`.
Then run data preparation steps 1–5 followed by step 3 above.

**Reproducibility check.** Rerunning the pipeline on the original inputs gives the
following results:
- Identical: the filter counts, labels, relative-WSE observations, CV folds and
  sequences.
- Identical: the swing, XGBoost and MiniROCKET cross-validation metrics and
  out-of-fold predictions.
- Identical: the application predictions of the published models.
- InceptionTime and BiGRU use random initialisation and multithreaded TensorFlow
  kernels, so retraining them can differ slightly from the published scores.

## Method in brief

1. **Quality control.** 4,051,710 LakeSP observations of 111,500 PLD lakes
   (26 Jul 2023 – 16 Sep 2026) pass through ten filters, leaving 2,224,673
   observations of 66,247 lakes. Then 391,308 exact duplicate records and
   31,509 per-lake WSE outliers are removed. An outlier is more than 5 robust
   standard deviations and more than 1 m from the lake median. 1,801,856
   observations remain.
2. **Relative WSE.** `wse_rel = wse − p5(wse)` per lake. Absolute WSE and all area
   columns are dropped; `area_coverage` (the observed fraction of the lake) is kept.
3. **Labels.**
   - Managed: the PLD reservoir identifier points to a GDW reservoir
     (3,142 lakes).
   - Natural: no GDW match and median area ≥ 5 km² (2,060 lakes).
   - Withheld as an independent check: lakes matched to GDW only spatially
     (inside a reservoir polygon, or within 2 km of a dam).
4. **Models.**
   - Inputs: XGBoost uses 16 per-lake statistics. The sequence models use the
     last 64 observations with four channels: `wse_rel`, `wse_std`,
     `area_coverage` and `log1p(days since the previous observation)`.
   - Baseline: a swing rule (p95 − p5 of `wse_rel`).
   - Validation: lake-disjoint stratified 5-fold CV.
   - Ablation: the observation order is randomly permuted within each lake.
5. **Application.** The four final models vote. A lake is managed if at least
   three models agree, and the number of agreeing models is reported as a
   confidence measure.

## Citation

If you use this code or data, please cite the article (TODO: full reference and
DOI) and this repository: Garg, S., Singh, R. P., & Karnatak, H. (2026). Code and
data (Version v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25516700 (all
versions: https://doi.org/10.5281/zenodo.25516699; see `CITATION.cff`).

## License

- Code: MIT License (see `LICENSE`).
- Derived data in `results/`: CC BY 4.0 (see `results/README.md`).
- The input datasets keep their own licences and are not redistributed here.
