# CeeCows – Camp-likeness prediction

This project predicts **camp vs non-camp** locations from satellite and environmental features. It uses **Google Earth Engine (GEE)** to compute predictor variables at labeled points and at a grid over any area of interest, and **Python** (scikit-learn) to train a logistic regression model and score grids.

---

## What the project does

1. **Step 1 (GEE)** – At **labeled points** (camp = 1, non-camp = 0), extract buffered environmental “footprints” (optical, SAR, water, DEM, land cover) and export a **training CSV**.
2. **Step 2 (Python)** – Train a **logistic regression** model on that CSV (with spatial or stratified train/test split), save the model, feature list, and coefficients.
3. **Step 3 (GEE)** – Over an **AOI**, build a grid of points, compute the **same predictors** at each cell, and export a **scan CSV**.
4. **Step 3 (Python)** – **Score** the scan CSV with the trained model to get per-cell **p(camp)** and export a full scored grid plus **top-% candidates** (CSV + GeoJSON).

A small **Flask webapp** (`python/app.py`) lets you train and score via the browser (file drop-ins, minimap, no command line).

---

## What it uses

| Layer / purpose | Source |
|-----------------|--------|
| **Optical indices** (NDVI, NDRE, SAVI, NDMI, NDWI, MNDWI, BSI, NBR2, wetness) | **Sentinel-2** L2A (SR), cloud-masked, at 75 m / 150 m / 300 m radii |
| **SAR** (VV, VH, VV/VH ratio) | **Sentinel-1** GRD at 150 m |
| **Water** (distance to permanent/seasonal, persistence) | **JRC GSW** (Global Surface Water) |
| **Terrain** (elevation, slope, TPI, roughness) | **COP DEM** (or SRTM) at 100 m |
| **Land cover** (grass, wetland, cropland, tree fractions, mode) | **ESA WorldCover** at 300 m |
| **Model** | **scikit-learn** `LogisticRegression` (L2, StandardScaler), saved as **joblib** |
| **Web UI** | **Flask**; map via **Leaflet** (OSM + Esri satellite); download links for all outputs |

Predictor names, formulas, and buffer radii are defined in **`Docs/survey_footprints.md`**. The GEE scripts and Python `FEATURE_COLS` are aligned to that spec (with 75 m / 150 m / 300 m variants as in the code).

---

# Step 1: Training data extraction (GEE)

Run **`01_training_data_extraction.js`** in the [Earth Engine Code Editor](https://code.earthengine.google.com/).

## Before running

1. **Labeled points**  
   Replace the placeholder with your FeatureCollection asset or define points inline:
   - Asset: `ee.FeatureCollection('users/your_username/your_asset_id')`
   - Each feature must have a `label` property: **1** = camp, **0** = non-camp.

2. **Optional**  
   Uncomment and set `AOI` to limit export to a region.

3. **Export**  
   Run the script, then in the **Tasks** tab run the **Export.table.toDrive** task. Choose folder `GEEFinal` (or change `folder` in the script). The CSV will contain one row per point and columns matching `Docs/survey_footprints.md`.

## Predictors and radii (from survey_footprints.md)

| Radius | Source        | Predictors |
|--------|---------------|------------|
| 300 m  | Sentinel-2 SR | ndvi_med, ndre_med, savi_med, ndvi_p10, low_ndvi_frac, ndmi_med, ndwi_med, mndwi_med, wetness_freq, bsi_med, nbr2_med |
| 300 m  | JRC GSW       | water_persist |
| 300 m  | ESA WorldCover| lc_mode, lc_grass_frac, lc_wetland_frac, lc_cropland_frac, lc_tree_frac |
| 500 m  | Sentinel-1 GRD| s1_vv_med, s1_vh_med, s1_vv_vh_ratio, s1_vv_anom, s1_vh_anom, s1_ratio_anom, sar_disturb_persist |
| 100 m  | COP DEM       | elev_mean, slope_mean, tpi_mean, roughness_mean |
| 0 m (point) | JRC GSW   | dist_perm_water_m, dist_seasonal_water_m |

## Output

CSV table with columns: `label` plus all predictor names above. Use this file as input for Step 2 (Python training).
