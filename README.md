# CeeCows Tiles

CeeCows uses satellite imagery to flag possible cattle camps (bomas) in South Sudan. It looks for patterns in the landscape around known camps and maps other places with similar patterns.

For example, a patch of bare ground surrounded by dense vegetation may look different from an equally bare patch in a dry plain. CeeCows measures both the patch and its surroundings so the model can learn whether that contrast helps distinguish camps from other sites.

## How it works

1. **Measure known sites.** Google Earth Engine uses Sentinel-1 radar and Sentinel-2 optical imagery to measure vegetation, exposed soil, moisture and radar backscatter around locations labelled as camps or non-camps. It compares measurements across several radii, from 20 to 300 metres.
2. **Train the model.** A Random Forest learns which combinations of measurements distinguish the two groups. For each new location, it returns a score called `p_camp`. Higher scores indicate a closer match to the camp examples.
3. **Scan selected tiles.** The web app divides South Sudan into roughly 10 × 10 km tiles. For each selected tile, Earth Engine samples a 300-metre grid and Python scores each point using the trained model.
4. **Map candidate zones.** The pipeline combines scores across tiles. By default, it keeps the top 5% of points scoring at least 0.70, then groups nearby candidates into polygons for review.

The tile scan exports scores and candidate locations as CSV and GeoJSON. For a continuous map, the **raster scan** scores individual pixels and saves the result as `p_camp.tif`.

These maps highlight places to investigate. A high score alone cannot confirm that a camp is present or tell you how many cattle are there.

## Getting started

Follow the [web app guide](python/WEBAPP_GUIDE.md) to train the model and run a scan. The [country scan guide](python/country_scan/README.md) covers tile selection and Google Earth Engine exports.
