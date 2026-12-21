# Results

These are the derived data behind the article, produced by
`pipeline/export_results.py`. Lakes are identified by their SWOT Prior Lake
Database (PLD) `lake_id`.

Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The data derive from:
- SWOT L2_HR_LakeSP, NASA/CNES, distributed by PO.DAAC.
- Global Dam Watch v1.0 (Lehner et al., 2024).
- India boundaries following Survey of India records (Tiwari, 2020).

When using these data, cite the article and these sources.

## `lakes/lakes.csv`

All 66,247 lakes that passed quality control, one row per lake.

| column | description |
|---|---|
| `lake_id` | PLD lake identifier |
| `lon`, `lat` | representative point of the PLD polygon (EPSG:4326) |
| `state` | Indian state or union territory; empty outside India |
| `in_india` | lake lies inside India (Survey of India boundary) |
| `label` | training label: `managed_reservoir`, `natural_lake`, or `unlabelled` |
| `gdw_tier` | GDW match (see below) |
| `swot_p_res_id` | PLD reservoir identifier (refers to a GDW reservoir) |
| `gdw_reservoir_id` | GDW reservoir whose polygon contains the lake centroid |
| `gdw_barrier_id` | GDW barrier within 2 km of the lake centroid |
| `reservoir_use` | main use of the matched GDW reservoir |
| `median_area_km2` | median observed area over the filtered passes (km²) |
| `n_obs` | observations after duplicate and outlier removal |

The `gdw_tier` values are:
- **1:** the PLD reservoir identifier points to GDW. These lakes form the
  managed class.
- **2:** the centroid lies inside a GDW reservoir polygon.
- **3:** the centroid lies within 2 km of a GDW dam.
- **0:** no GDW match.

Tier 2 and 3 lakes were withheld from training. Tier 0 lakes of at least 5 km²
form the natural class.

## `application/lake_management_predictions.csv`

The management class of the 61,045 unlabelled lakes, of which 59,109 are in India.

| column | description |
|---|---|
| `lake_id`, `lon`, `lat`, `state`, `in_india`, `median_area_km2` | as in `lakes.csv` |
| `xgboost`, `minirocket`, `inceptiontime`, `bigru` | class predicted by each model |
| `xgboost_prob`, `inceptiontime_prob`, `bigru_prob` | predicted probability of `managed_reservoir` |
| `minirocket_score` | ridge decision value; > 0 means managed |
| `consensus` | `managed_reservoir` if ≥ 3 of the 4 models agree, otherwise `natural_lake` |
| `n_models_agree` | number of models agreeing on the majority class (2, 3 or 4) |
| `wse_amplitude` | max − min of relative WSE (m) |
| `n_obs` | number of observations used |
| `gdw_tier` | GDW match (0, 2 or 3; see above) |

For small water bodies the training data contain almost no natural examples:
only 5 natural training lakes are smaller than 1 km². Read their class as
*reservoir-like behaviour* rather than confirmed management. Classes of lakes of
at least 1 km² are the most reliable.

## `cv/`

Five-fold cross-validation on the 5,202 labelled lakes:

| file | contents |
|---|---|
| `folds.csv` | fold of each labelled lake |
| `metrics_<model>_<order>.csv` | per-fold balanced accuracy, F1 (managed), AUC, accuracy, runtime |
| `oof_<model>_<order>.csv` | out-of-fold score and prediction of each lake |
| `cv_summary.csv` | mean ± sd over folds |
| `ablation.csv` | ordered minus shuffled, paired by fold |

The `order` part of the file names is `ordered` for the true observation order,
or `shuffled` for the ablation with order randomly permuted.

## `models/`

The final models, refitted on all labelled lakes:

- Model files:
  - `xgboost_model.pkl`
  - `minirocket_model.pkl` (MiniROCKET transform and classifier)
  - `inceptiontime_model.keras`
  - `bigru_model.keras`
- `*_scaler.npz`: channel means and standard deviations.
- `*_meta.json`: settings, including the swing threshold in `swing_meta.json`.
- `xgboost_feature_names.pkl`: feature order.

Positive class: `managed_reservoir`.

## `data/`

| file | contents |
|---|---|
| `filter_audit.csv` | observations before and after each quality filter |
| `wse_baseline_audit.csv` | per lake: observations, outliers removed, median and baseline (p5) WSE, p95 of relative WSE |
| `labeled_obs_relwse.parquet` | the 138,061 cleaned observations of the 5,202 labelled lakes, with relative WSE and labels: the full training data |

The cleaned observations of the unlabelled lakes are about 170 MB, too large for
this repository. They can be regenerated with the pipeline (TODO: archive on
Zenodo).

## `stats.json`

Every number quoted in the article, as written by
`pipeline/figures/make_figures.py`.
