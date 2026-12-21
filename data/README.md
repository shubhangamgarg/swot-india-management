# Input data

The raw inputs are not redistributed in this repository. Their total size is
about 1.5 GB, and some of them carry their own licences. Obtain them from the
sources below and arrange them as follows:

```
data/
  swot_base_output.csv                 PLD lake table (one row per lake)
  swot_observations_output.csv         LakeSP observations (one row per lake and pass)
  hydro_basin/hybas_as_lev04_v1c.shp   (+ .dbf .shx .prj ...)
  external/gdw/shp/GDW_reservoirs_v1_0.shp, GDW_barriers_v1_0.shp   (+ sidecar files)
  external/india_boundary/India_Country_Boundary.shp, India_State_Boundary.shp
```

## SWOT L2_HR_LakeSP

**Source.** NASA PO.DAAC, SWOT Level 2 KaRIn High Rate Lake Single Pass product
(Prior lakes), `SWOT_L2_HR_LakeSP_D` (version D, as cited in the article; TODO:
confirm), from 26 July 2023 to 16 September 2026. TODO: describe how the LakeSP
shapefiles were exported to the two CSVs below.

**`swot_base_output.csv`** contains one row per PLD lake:

| column | description |
|---|---|
| `lake_id` | PLD lake identifier |
| `lake_name` | PLD lake name |
| `geom` | lake polygon as hex-encoded WKB, EPSG:4326 |

**`swot_observations_output.csv`** contains one row per lake per pass, with the
LakeSP attributes:

- Identifiers and time: `id`, `lake_id`, `obs_id`, `overlap`, `n_overlap`,
  `reach_id`, `time`, `time_tai`, `time_str`.
- Height and area: `wse`, `wse_u`, `wse_r_u`, `wse_std`, `area_total`,
  `area_tot_u`, `area_detct`, `area_det_u`.
- Quality and geometry: `layovr_val`, `xtrk_dist`, `quality_f`, `dark_frac`,
  `ice_clim_f`, `ice_dyn_f`, `partial_f`, `xovr_cal_q`.
- Corrections: `geoid_hght`, `solid_tide`, `load_tidef`, `load_tideg`,
  `pole_tide`, `dry_trop_c`, `wet_trop_c`, `iono_c`, `xovr_cal_c`.
- `p_res_id`: the PLD reservoir identifier, which refers to GDW.

`id` is a row identifier of the export and is ignored when duplicates are detected.

## Other datasets

- **Global Dam Watch v1.0.** Lehner, B., et al. (2024), *Scientific Data*, 11, 1069,
  https://doi.org/10.1038/s41597-024-03752-9. Use the reservoir polygons and the
  barrier points.
- **HydroBASINS v1c, Asia, level 4.** Lehner, B. and Grill, G. (2013),
  *Hydrological Processes*, https://doi.org/10.1002/hyp.9740.
- **India country and state boundaries, Survey of India records, updated January
  2020.** Tiwari, A. (2020), GitHub repository (TODO: URL). Its README
  allows personal use only, so it is not redistributed here.
