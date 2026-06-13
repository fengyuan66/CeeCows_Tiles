# CeeCows Webapp Guide

This guide shows the simplest way to run the full CeeCows pipeline in the webapp.

## What this app can do

From one web page, you can:

- prepare training points
- train the model
- test one AOI with a scan CSV
- run a country tile scan
- run a raster AOI scan

Main page:

- `http://localhost:5000`

## 1. One-time setup

Open a terminal in the `python` folder and install the packages:

```bash
pip install -r requirements.txt
```

## 2. Earth Engine login

This is needed for country scan and raster export.

```bash
earthengine authenticate
```

If you want the app to auto-download exports from Google Drive, also run:

```bash
gcloud auth application-default login
```

Use the same Google account for both.

## 3. Start the webapp

From the `python` folder:

```bash
python app.py
```

Then open:

```text
http://localhost:5000
```

## 4. Basic full run

### A. Collection

On the main page:

1. Go to the `Collection` section.
2. Paste positive and negative point coordinates.
3. Click `Generate PASTE_ROWS`.
4. Copy the output into `gee/01_training_data_extraction.js`.
5. Run that script in Earth Engine and export the training CSV.

If you already have a training CSV, you can skip this part.

### B. Training

1. In `Training`, upload the training CSV.
2. Optional: upload an external test CSV.
3. Click `Train model`.

This creates the model the rest of the app uses.

### C. Quick test with one AOI

1. In `Testing`, stay on `Single AOI CSV`.
2. Upload a scan CSV from `gee/03_scan_aoi.js`.
3. Click `Run single-AOI score`.

You will get:

- scored CSV
- scored GeoJSON
- top candidates CSV
- top candidates GeoJSON

### D. Country scan

1. Switch to `Country tile scan`.
2. Enter your Google Cloud project ID at the top of the page if needed.
3. Click tiles on the map.
4. Click `Run selected tiles`.

The app will:

- export each tile from Earth Engine
- try to download the CSV from Drive
- score each tile
- merge the results

If auto-download fails:

1. Download the CSVs from Drive yourself.
2. Use `Manual recovery: upload Drive CSVs and score only`.

### E. Raster scan

Use this when you want dense per-pixel scoring instead of a grid.

Option 1: run from the webapp

1. Switch to `Raster AOI`.
2. Draw a box or polygon on the map.
3. Click `Run drawn AOI`.

Option 2: score a GeoTIFF you already downloaded

1. Upload the full `feature_stack.tif`.
2. Click `Score uploaded GeoTIFF`.

## 5. What to expect

The homepage also shows:

- whether a trained model already exists
- the latest training scores
- recent single runs
- recent country runs
- recent raster runs

Download links appear inside the page after each run.

## 6. Short version

If you only want the shortest path:

1. `pip install -r requirements.txt`
2. `earthengine authenticate`
3. `python app.py`
4. Open `http://localhost:5000`
5. Train a model
6. Run either:
   - `Single AOI CSV`, or
   - `Country tile scan`, or
   - `Raster AOI`

## 7. Common problems

### No model found

Train the model first in the `Training` section.

### Earth Engine error

Make sure you ran:

```bash
earthengine authenticate
```

Also make sure your Google Cloud project ID is correct.

### Country scan finished export but did not download files

Run:

```bash
gcloud auth application-default login
```

Or download the CSVs from Drive and use the manual recovery section in the app.

### Big raster upload fails

Set a larger upload limit before starting the app:

```bash
set CEECOWS_MAX_UPLOAD_MB=4096
python app.py
```

## 8. Main files behind the app

- `python/app.py` = web server
- `python/index.html` = main webapp page
- `python/02_train_model.py` = training
- `python/03_score_aoi.py` = single CSV scoring
- `python/country_scan/run_scan.py` = country scan pipeline
- `python/score_raster.py` = raster scoring

