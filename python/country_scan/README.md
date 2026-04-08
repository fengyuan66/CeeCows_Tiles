# Country scan pipeline

Automated tile-based GEE scan + scoring over South Sudan.

## Pipeline (where the scan script plugs in)

1. **Grid** (`grid.py`): ~10 km × 10 km tiles over South Sudan, each with a unique `tile_id` (e.g. `SS_0_0`).
2. **Per-tile GEE scan** (`gee_scan_tile.py`): For each selected tile, **AOI = tile geometry**. The pipeline mirrors `gee/03_scan_aoi.js` (buffers, reducers, `EXPORT_COLUMNS`) via the Earth Engine Python API; keep this file in sync when `03_scan_aoi.js` changes. Export runs as `Export.table.toDrive` (folder `GEEFinal`).
3. **Wait + optional download**: Poll the export task until complete. If Google Drive API credentials are configured, the CSV is downloaded automatically; otherwise you can download it from the Drive folder and place it in the run directory as `scan_<tile_id>.csv`.
4. **Scoring** (`run_scan.py` calls `03_score_aoi.py`): Your **existing** scoring script is run on each tile CSV with the same model and feature columns. No changes to `03_score_aoi.py`.
5. **Merge**: Tile-level `scored_grid.csv` outputs are concatenated with a `tile_id` column into `combined_results.csv` (and optional `combined_results.geojson`).

## Web UI

- Open **Country scan** from the main app. The minimap shows the South Sudan tile grid.
- Click tiles to select/deselect (selected = blue).
- Click **Run scan + score for selected tiles** to run the pipeline for those tiles.
- Download **combined_results.csv** (and GeoJSON) when the run finishes.

## Setup

1. **Earth Engine**: Run `earthengine authenticate` (or use a service account). The app must be able to call `ee.Initialize()`.
2. **Drive (optional)**: For automatic download of export CSVs, install `google-api-python-client` and `google-auth`, and use the same Google account as Earth Engine (e.g. `gcloud auth application-default login`). Exports still go to Drive folder `GEEFinal`; if auto-download fails, download the CSV from Drive and add it to the run directory as `scan_<tile_id>.csv`, then re-run or run scoring only.

## Files

- `grid.py`: Tile grid and GeoJSON for the map.
- `gee_scan_tile.py`: GEE scan per tile (same as 03_scan_aoi.js, Python API).
- `run_scan.py`: Orchestrates export → download → 03_score_aoi → merge.
