| Feature name (export column) | What it represents                          | Data source   | Formula / method                                     | Buffer radius |
| ---------------------------- | ------------------------------------------- | ------------- | ---------------------------------------------------- | ------------: |
| `ndvi_med`                   | general greenness                           | Sentinel-2 SR | (B8 − B4)/(B8 + B4)                                  |         300 m |
| `ndre_med`                   | chlorophyll / grass vigor                   | Sentinel-2 SR | (B8A − B5)/(B8A + B5) *(alt: B6)*                    |         300 m |
| `savi_med`                   | sparse veg / soil-heavy                     | Sentinel-2 SR | (1+0.5)*(B8−B4)/(B8+B4+0.5)                          |         300 m |
| `ndvi_p10`                   | low-end greenness (bare/disturbed tendency) | Sentinel-2 SR | percentile(10) of NDVI in buffer                     |         300 m |
| `low_ndvi_frac`              | explicit bareness/disturbance fraction      | Sentinel-2 SR | fraction of pixels with NDVI < threshold (e.g., 0.2) |         300 m |



| Feature name (export column) | What it represents                          | Data source   | Formula / method                                    | Buffer radius |
| ---------------------------- | ------------------------------------------- | ------------- | --------------------------------------------------- | ------------: |
| `ndmi_med`                   | canopy/soil moisture proxy                  | Sentinel-2 SR | (B8 − B11)/(B8 + B11)                               |         300 m |
| `ndwi_med`                   | surface water / wetness proxy               | Sentinel-2 SR | (B3 − B8)/(B3 + B8)                                 |         300 m |
| `mndwi_med`                  | open water/wetness (often better than NDWI) | Sentinel-2 SR | (B3 − B11)/(B3 + B11)                               |         300 m |
| `wetness_freq`               | persistence of wetness                      | Sentinel-2 SR | fraction of dates where (NDWI or MNDWI) > threshold |         300 m |


| Feature name (export column) | What it represents                     | Data source   | Formula / method                      | Buffer radius |
| ---------------------------- | -------------------------------------- | ------------- | ------------------------------------- | ------------: |
| `bsi_med`                    | bare soil index (bareness)             | Sentinel-2 SR | ((B11+B4)-(B8+B2))/((B11+B4)+(B8+B2)) |         300 m |
| `nbr2_med`                   | dryness / degraded veg / bare tendency | Sentinel-2 SR | (B11 − B12)/(B11 + B12)               |         300 m |


| Feature name (export column) | What it represents                                     | Data source    | Formula / method                                      | Buffer radius |             |       |
| ---------------------------- | ------------------------------------------------------ | -------------- | ----------------------------------------------------- | ------------: | ----------- | ----- |
| `s1_vv_med`                  | surface structure/roughness proxy                      | Sentinel-1 GRD | median VV (linear or dB, be consistent)               |         500 m |             |       |
| `s1_vh_med`                  | vegetation/structure & moisture sensitivity            | Sentinel-1 GRD | median VH                                             |         500 m |             |       |
| `s1_vv_vh_ratio`             | structure vs vegetation balance                        | Sentinel-1 GRD | VV/VH (or VV−VH in dB)                                |         500 m |             |       |
| `s1_vv_anom`                 | disturbance change proxy (best “trampling-ish” signal) | Sentinel-1 GRD | (VV_med_current_window − VV_med_baseline_same_season) |         500 m |             |       |
| `s1_vh_anom`                 | disturbance/moisture change proxy                      | Sentinel-1 GRD | (VH_med_current_window − VH_med_baseline_same_season) |         500 m |             |       |
| `s1_ratio_anom`              | disturbance signature change                           | Sentinel-1 GRD | (ratio_current − ratio_baseline)                      |         500 m |             |       |
| `sar_disturb_persist`        | repeated disturbance persistence                       | Sentinel-1 GRD | fraction of windows where                             |          anom | > threshold | 500 m |


| Feature name (export column) | What it represents      | Data source                    | Formula / method                      | Buffer radius |
| ---------------------------- | ----------------------- | ------------------------------ | ------------------------------------- | ------------: |
| `dist_perm_water_m`          | water accessibility     | JRC GSW / permanent water mask | distance transform to permanent water |       **0 m** |
| `dist_seasonal_water_m`      | seasonal water access   | JRC GSW / seasonal mask        | distance transform to seasonal water  |       **0 m** |
| `water_persist`              | how often water appears | JRC GSW                        | water occurrence / seasonality metric |         300 m |


| Feature name (export column)     | What it represents       | Data source    | Formula / method           | Buffer radius |
| -------------------------------- | ------------------------ | -------------- | -------------------------- | ------------: |
| `elev_mean`                      | elevation context        | SRTM / COP DEM | mean elevation             |         100 m |
| `slope_mean`                     | accessibility / drainage | SRTM / COP DEM | slope (degrees), mean      |         100 m |
| `tpi_mean` *(optional but good)* | ridge/valley position    | DEM-derived    | topographic position index |         100 m |
| `roughness_mean` *(optional)*    | terrain ruggedness       | DEM-derived    | roughness / TRI            |         100 m |



| Feature name (export column) | What it represents   | Data source                    | Method                      | Buffer radius |
| ---------------------------- | -------------------- | ------------------------------ | --------------------------- | ------------: |
| `lc_mode`                    | dominant class       | DynamicWorldV1 / Copernicus LC | modal class in buffer       |         300 m |
| `lc_grass_frac`              | grassland proportion | ESA WorldCover                 | fraction of pixels in class |         300 m |
| `lc_wetland_frac`            | wetland proportion   | ESA WorldCover                 | fraction of pixels in class |         300 m |
| `lc_cropland_frac`           | cropland proximity   | ESA WorldCover                 | fraction of pixels in class |         300 m |
| `lc_tree_frac`               | woody cover context  | ESA WorldCover                 | fraction of pixels in class |         300 m |
