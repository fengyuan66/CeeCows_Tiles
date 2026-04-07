"""
Country-scan pipeline: for each selected tile, run GEE scan (same as 03_scan_aoi.js per tile),
download CSV, run existing 03_score_aoi.py, save tile-level outputs, then merge.

Pipeline:
  1. For each tile_id: AOI = tile geometry → gee_scan_tile.start_export_task() → task.start()
  2. Poll each task until complete (or run sequentially: start one, wait, download, then next)
  3. Download CSV from Google Drive (folder GEEFinal) or use manual path if Drive API not configured
  4. Run existing 03_score_aoi.py on that CSV (unchanged scoring script)
  5. Add tile_id column to scored outputs; merge all tiles into combined_results.csv
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# Project paths: run_scan is in country_scan/, script dir is parent
SCRIPT_DIR = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = SCRIPT_DIR / "outputs"
COUNTRY_SCAN_DIR = OUTPUTS_DIR / "country_scan"
DEFAULT_MODEL = OUTPUTS_DIR / "random_forest_model.joblib"
DEFAULT_COLS = OUTPUTS_DIR / "feature_columns.json"
GEE_DRIVE_FOLDER = "GEEFinal"


def _get_tile_geometry(tile: dict):
    """Return ee.Geometry.Rectangle for the tile bbox."""
    import ee
    return ee.Geometry.Rectangle([
        tile["west"], tile["south"],
        tile["east"], tile["north"],
    ])


def _wait_for_task(task, timeout_seconds: int = 3600, poll_interval: int = 15, log: list | None = None):
    """Poll task until COMPLETED, FAILED, or timeout. Returns True if completed. Optionally append progress to log."""
    start = time.time()
    last_log_min = -1
    while time.time() - start < timeout_seconds:
        status = task.status()
        state = status.get("state")
        if state == "COMPLETED":
            if log is not None:
                elapsed = int(time.time() - start)
                log.append(f"  Export completed ({elapsed}s).")
            return True
        if state == "FAILED":
            raise RuntimeError(f"Export task failed: {status.get('error_message', status)}")
        # Log progress every minute
        elapsed_min = int((time.time() - start) / 60)
        if log is not None and elapsed_min > last_log_min and elapsed_min > 0:
            last_log_min = elapsed_min
            log.append(f"  Waiting for GEE export... {elapsed_min} min elapsed (can take 5–15 min per tile).")
        time.sleep(poll_interval)
    raise TimeoutError(f"Export task did not complete within {timeout_seconds}s")


def _download_from_drive(tile_id: str, folder_name: str, out_path: Path, log: list | None = None) -> bool:
    """
    Download the exported CSV from Google Drive. Uses application default credentials
    (run: gcloud auth application-default login with the same Google account that has the GEE exports).
    Searches for a file in the folder whose name contains the tile_id (e.g. SS_39_109).
    Returns True if download succeeded.
    """
    def _msg(s: str) -> None:
        if log is not None:
            log.append(s)

    try:
        from googleapiclient.discovery import build
        from googleapiclient.http import MediaIoBaseDownload
    except ImportError:
        _msg("  Drive API not installed: pip install google-api-python-client google-auth")
        return False

    SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
    try:
        import google.auth
        creds, _ = google.auth.default(scopes=SCOPES)
        if not creds:
            _msg("  No Drive credentials. Run: gcloud auth application-default login")
            return False
    except Exception as e:
        _msg(f"  Drive credentials failed: {e}")
        return False

    try:
        service = build("drive", "v3", credentials=creds)
    except Exception as e:
        _msg(f"  Drive API build failed: {e}")
        return False

    # Find folder by name (GEEFinal or custom)
    try:
        folders = service.files().list(
            q=f"mimeType='application/vnd.google-apps.folder' and name='{folder_name}' and trashed=false",
            fields="files(id, name)",
            pageSize=5,
        ).execute()
        folder_list = folders.get("files", [])
    except Exception as e:
        _msg(f"  Drive list folders failed: {e}")
        return False
    if not folder_list:
        _msg(f"  Drive folder '{folder_name}' not found. Create it or use the folder where GEE exports go.")
        return False
    folder_id = folder_list[0]["id"]

    # Find CSV whose name contains tile_id (e.g. camp_scan_SS_39_109.csv or SS_39_109.csv)
    # Order by modifiedTime desc to get the most recent export
    try:
        files = service.files().list(
            q=f"'{folder_id}' in parents and name contains '{tile_id}' and trashed=false and mimeType='text/csv'",
            fields="files(id, name, modifiedTime)",
            pageSize=10,
            orderBy="modifiedTime desc",
        ).execute()
        file_list = files.get("files", [])
    except Exception:
        try:
            files = service.files().list(
                q=f"'{folder_id}' in parents and name contains '{tile_id}' and trashed=false",
                fields="files(id, name, modifiedTime)",
                pageSize=10,
                orderBy="modifiedTime desc",
            ).execute()
            file_list = files.get("files", [])
        except Exception as e:
            _msg(f"  Drive list files failed: {e}")
            return False
    if not file_list:
        _msg(f"  No file containing '{tile_id}' found in folder '{folder_name}'.")
        return False
    file_id = file_list[0]["id"]

    try:
        request = service.files().get_media(fileId=file_id)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "wb") as fh:
            downloader = MediaIoBaseDownload(fh, request)
            done = False
            while not done:
                _, done = downloader.next_chunk()
        return True
    except Exception as e:
        _msg(f"  Drive download failed: {e}")
        return False


def run_tile_export_and_download(
    tile: dict, out_dir: Path, drive_folder: str = GEE_DRIVE_FOLDER, log: list | None = None
) -> Path | None:
    """
    Start GEE export for one tile, wait for completion, download CSV to out_dir.
    Returns path to downloaded CSV, or None if download failed (task still ran; user can get file from Drive).
    """
    import ee
    from country_scan import gee_scan_tile

    tile_id = tile["tile_id"]
    if log is not None:
        log.append(f"  Starting GEE export for {tile_id} (task submitted to Earth Engine).")
    aoi = _get_tile_geometry(tile)
    task = gee_scan_tile.start_export_task(aoi, tile_id, folder=drive_folder)
    task.start()
    if log is not None:
        log.append(f"  Waiting for export to finish (check Google Drive folder '{drive_folder}' when done)...")
    _wait_for_task(task, log=log)
    # Download: file name will be like camp_scan_SS_0_0.csv
    description = f"camp_scan_{tile_id}"[:100]
    csv_path = out_dir / f"scan_{tile_id}.csv"
    if log is not None:
        log.append(f"  Attempting to download CSV from Drive...")
    if _download_from_drive(tile_id, drive_folder, csv_path, log):
        if log is not None:
            log.append(f"  Downloaded -> {csv_path.name}")
        return csv_path
    if log is not None:
        log.append(f"  Auto-download skipped or failed; add scan_{tile_id}.csv to run dir if needed.")
    return None


def run_scoring(
    in_csv: Path,
    out_dir: Path,
    model_path: Path,
    columns_path: Path,
    top_pct: float = 10.0,
    threshold: float | None = None,
) -> Path:
    """Run existing 03_score_aoi.py on one CSV. Returns path to scored_grid.csv."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "03_score_aoi.py"),
        "--in_csv", str(in_csv),
        "--model", str(model_path),
        "--columns", str(columns_path),
        "--top_pct", str(top_pct),
        "--out_dir", str(out_dir),
    ]
    if threshold is not None:
        cmd.extend(["--threshold", str(threshold)])
    r = subprocess.run(cmd, cwd=str(SCRIPT_DIR), capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"Scoring failed: {r.stderr or r.stdout}")
    return out_dir / "scored_grid.csv"


def merge_scored_tiles(tile_dirs: list[tuple[str, Path]], out_csv: Path, out_geojson: Path | None = None):
    """
    Concatenate scored_grid.csv from each tile, add tile_id column, write combined_results.csv.
    tile_dirs: list of (tile_id, path_to_dir_containing_scored_grid.csv)
    """
    dfs = []
    for tile_id, d in tile_dirs:
        p = Path(d) / "scored_grid.csv"
        if not p.is_file():
            continue
        df = pd.read_csv(p)
        df["tile_id"] = tile_id
        dfs.append(df)
    if not dfs:
        raise ValueError("No scored tile CSVs found to merge")
    combined = pd.concat(dfs, ignore_index=True)
    combined.to_csv(out_csv, index=False)
    if out_geojson and "lon" in combined.columns and "lat" in combined.columns:
        try:
            props = ["tile_id", "grid_id", "p_camp", "predicted_label"]
            props = [c for c in props if c in combined.columns]
            gj = _df_to_geojson(combined, props)
            out_geojson.write_text(json.dumps(gj))
        except Exception:
            pass
    return out_csv


# Stricter bar for "detected camps" than the scoring threshold (0.53): only high-confidence detections.
DETECTED_CAMPS_MIN_P_CAMP = 0.70
# Among points above that bar, take only the top fraction by p_camp (keeps the list short).
DETECTED_CAMPS_TOP_FRACTION = 0.05  # top 5% of points that pass min_p_camp


def write_detected_camps(
    combined_csv: Path,
    out_csv: Path,
    out_geojson: Path | None = None,
    min_p_camp: float = DETECTED_CAMPS_MIN_P_CAMP,
    top_fraction: float = DETECTED_CAMPS_TOP_FRACTION,
) -> int:
    """
    From merged combined_results.csv (has p_camp), keep only high-confidence camps:
    - p_camp >= min_p_camp (default 0.70, stricter than the 0.53 scoring threshold),
    - then take the top top_fraction (default 10%) of those by p_camp.
    Writes detected_camps.csv and detected_camps.geojson. Returns count written.
    """
    df = pd.read_csv(combined_csv)
    if "p_camp" not in df.columns:
        df.to_csv(out_csv, index=False)
        if out_geojson and "lon" in df.columns and "lat" in df.columns:
            props = [c for c in ["tile_id", "grid_id"] if c in df.columns]
            out_geojson.write_text(json.dumps(_df_to_geojson(df, props)))
        return 0
    valid = df[df["p_camp"].notna()].copy()
    above = valid[valid["p_camp"] >= min_p_camp].sort_values("p_camp", ascending=False)
    n_above = len(above)
    if n_above == 0:
        above.to_csv(out_csv, index=False)
        if out_geojson and "lon" in above.columns and "lat" in above.columns:
            props = ["tile_id", "grid_id", "p_camp"]
            props = [c for c in props if c in above.columns]
            out_geojson.write_text(json.dumps(_df_to_geojson(above, props)))
        return 0
    keep_n = max(1, int(n_above * top_fraction))
    camps = above.head(keep_n)
    n = len(camps)
    camps.to_csv(out_csv, index=False)
    if out_geojson and "lon" in camps.columns and "lat" in camps.columns:
        props = ["tile_id", "grid_id", "p_camp", "predicted_label"]
        props = [c for c in props if c in camps.columns]
        out_geojson.write_text(json.dumps(_df_to_geojson(camps, props)))
    return n


def _df_to_geojson(df: pd.DataFrame, properties: list[str]) -> dict:
    """GeoJSON FeatureCollection from DataFrame with lon/lat."""
    features = []
    for _, row in df.iterrows():
        feat = {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [float(row["lon"]), float(row["lat"])]},
            "properties": {p: row.get(p) for p in properties if p in row.index},
        }
        features.append(feat)
    return {"type": "FeatureCollection", "features": features}


# Defaults for camp zones built from detected_camps only (liberal grouping)
CAMP_ZONE_EPS_M = 500.0
CAMP_ZONE_MIN_SAMPLES = 2
CAMP_ZONE_BUFFER_M = 500.0
CAMP_ZONE_ISOLATED_MIN_P_CAMP = 0.85


def _build_camp_zone_features_from_df(
    df: pd.DataFrame,
    eps_m: float = CAMP_ZONE_EPS_M,
    min_samples: int = CAMP_ZONE_MIN_SAMPLES,
    buffer_m: float = CAMP_ZONE_BUFFER_M,
    isolated_min_p_camp: float = CAMP_ZONE_ISOLATED_MIN_P_CAMP,
) -> list[dict]:
    """
    Build camp zone polygons from a DataFrame of points (lon, lat, p_camp).
    Used so that combined_camp_zones is based only on detected_camps (top-selected points), not all above-threshold.
    Returns list of GeoJSON Feature dicts.
    """
    try:
        from sklearn.cluster import DBSCAN
        from shapely.geometry import Point
        from shapely.ops import unary_union, transform as shp_transform
        import pyproj
    except ImportError:
        return []

    if "lon" not in df.columns or "lat" not in df.columns or "p_camp" not in df.columns or len(df) == 0:
        return []

    def _utm_zone(lon: float, lat: float) -> int:
        return int((lon + 180) / 6) + 1

    def _geo_serializable(geom) -> dict:
        d = geom.__geo_interface__
        def _convert(obj):
            if hasattr(obj, "item"):
                return float(obj)
            if isinstance(obj, dict):
                return {k: _convert(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return [_convert(x) for x in obj]
            return obj
        return _convert(d)

    coords = df[["lat", "lon"]].values.astype(float)
    eps_rad = (eps_m / 1000.0) / 6371.0
    clustering = DBSCAN(eps=eps_rad, min_samples=min_samples, algorithm="ball_tree", metric="haversine").fit(
        np.radians(coords)
    )
    labels = clustering.labels_
    df = df.copy()
    df["_cluster"] = labels

    lon_c, lat_c = float(df["lon"].mean()), float(df["lat"].mean())
    zone = _utm_zone(lon_c, lat_c)
    epsg_utm = 32600 + zone if lat_c >= 0 else 32700 + zone
    crs_wgs84 = pyproj.CRS.from_epsg(4326)
    crs_utm = pyproj.CRS.from_epsg(epsg_utm)
    transformer_to_utm = pyproj.Transformer.from_crs(crs_wgs84, crs_utm, always_xy=True)
    transformer_to_wgs = pyproj.Transformer.from_crs(crs_utm, crs_wgs84, always_xy=True)

    features = []
    isolated_idx = 0

    for label in set(labels):
        mask = labels == label
        sub = df.loc[mask]
        n_pts = len(sub)
        p_max = float(sub["p_camp"].max())

        if label == -1:
            for _, row in sub.iterrows():
                if row["p_camp"] < isolated_min_p_camp:
                    continue
                lon, lat = float(row["lon"]), float(row["lat"])
                x_utm, y_utm = transformer_to_utm.transform(lon, lat)
                pt = Point(x_utm, y_utm)
                buffered = pt.buffer(buffer_m)
                buffered_wgs = shp_transform(transformer_to_wgs.transform, buffered)
                props = {"zone_id": f"isolated_{isolated_idx}", "n_points": 1, "p_camp_max": round(float(row["p_camp"]), 4), "type": "isolated"}
                if "tile_id" in row.index:
                    props["tile_id"] = row["tile_id"]
                features.append({"type": "Feature", "geometry": _geo_serializable(buffered_wgs), "properties": props})
                isolated_idx += 1
            continue

        geoms_utm = []
        for _, row in sub.iterrows():
            lon, lat = float(row["lon"]), float(row["lat"])
            x_utm, y_utm = transformer_to_utm.transform(lon, lat)
            geoms_utm.append(Point(x_utm, y_utm).buffer(buffer_m))
        merged = unary_union(geoms_utm)
        if merged.is_empty:
            continue
        merged_wgs = shp_transform(transformer_to_wgs.transform, merged)
        if merged_wgs.geom_type == "MultiPolygon" and len(merged_wgs.geoms) == 1:
            merged_wgs = merged_wgs.geoms[0]
        props = {"zone_id": f"cluster_{label}", "n_points": n_pts, "p_camp_max": round(p_max, 4), "type": "cluster"}
        if "tile_id" in sub.columns:
            props["tile_id"] = sub["tile_id"].iloc[0]
        features.append({"type": "Feature", "geometry": _geo_serializable(merged_wgs), "properties": props})

    # Merge overlapping blobs into non-overlapping regions (union, then one feature per connected polygon)
    if len(features) <= 1:
        return features
    try:
        from shapely.geometry import shape
        geoms = []
        for f in features:
            g = shape(f["geometry"])
            if not g.is_empty:
                geoms.append(g)
        if not geoms:
            return features
        merged = unary_union(geoms)
        if merged.is_empty:
            return features
        if merged.geom_type == "Polygon":
            polys = [merged]
        elif merged.geom_type == "MultiPolygon":
            polys = list(merged.geoms)
        else:
            return features
        out = []
        for i, poly in enumerate(polys):
            if poly.is_empty:
                continue
            out.append({
                "type": "Feature",
                "geometry": _geo_serializable(poly),
                "properties": {"zone_id": f"merged_{i}", "n_points": 0, "p_camp_max": None, "type": "merged"},
            })
        return out
    except Exception:
        return features


def run_country_scan(
    tile_ids: list[str],
    run_dir: Path | None = None,
    model_path: Path = DEFAULT_MODEL,
    columns_path: Path = DEFAULT_COLS,
    top_pct: float = 10.0,
    drive_folder: str = GEE_DRIVE_FOLDER,
    skip_gee: bool = False,
    scan_csvs: dict[str, Path] | None = None,
    project: str | None = None,
    log_sink: list | None = None,
    threshold: float | None = None,
) -> dict:
    """
    Full pipeline for selected tiles.

    - If skip_gee is False: initialize EE, for each tile run export → wait → download (or use scan_csvs if provided).
    - For each tile CSV: run 03_score_aoi.py → tile-level outputs.
    - Merge all scored_grid.csv into combined_results.csv.

    scan_csvs: optional dict tile_id -> path to already-downloaded scan CSV (skips GEE for those).
    Returns dict with paths: run_dir, combined_csv, tile_results, log list.
    """
    import ee

    from country_scan.grid import generate_grid

    if run_dir is None:
        run_dir = COUNTRY_SCAN_DIR / f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    tiles_dir = run_dir / "tiles"
    tiles_dir.mkdir(exist_ok=True)
    log = []

    def _rel(p):
        return str(p.relative_to(SCRIPT_DIR)) if p.is_relative_to(SCRIPT_DIR) else str(p)

    if not tile_ids:
        return {"ok": False, "error": "No tiles selected", "run_dir": _rel(run_dir), "log": log}

    if log_sink is not None:
        log_sink.append(f"Pipeline started for {len(tile_ids)} tile(s) at {time.strftime('%H:%M:%S')}.")

    if not model_path.is_file() or not columns_path.is_file():
        return {"ok": False, "error": "Model or feature_columns.json not found. Train first.", "run_dir": _rel(run_dir), "log": log}

    # Earth Engine only needed when we run GEE exports (skip_gee=False).
    if not skip_gee:
        proj = project or os.environ.get("EARTHENGINE_PROJECT") or os.environ.get("GOOGLE_CLOUD_PROJECT")
        if not proj:
            return {"ok": False, "error": "Google Cloud project ID is required. Enter it on the Country scan page or set EARTHENGINE_PROJECT.", "run_dir": _rel(run_dir), "log": log}
        try:
            ee.Initialize(project=proj)
        except Exception as e:
            err = str(e)
            if "no project" in err.lower() or "project" in err.lower():
                err += " Use the project ID from Earth Engine Code Editor or Google Cloud Console."
            return {"ok": False, "error": f"Earth Engine init failed: {err}", "run_dir": _rel(run_dir), "log": log}

    # When log_sink is provided (e.g. background job), all appends go to it for live polling.
    if log_sink is not None:
        log = log_sink
    all_tiles = {t["tile_id"]: t for t in generate_grid()}
    tile_results = []
    csv_paths = dict(scan_csvs or {})
    total = len([tid for tid in tile_ids if all_tiles.get(tid)])
    done_count = 0

    def _log(msg: str) -> None:
        log.append(msg)

    for tile_id in tile_ids:
        tile = all_tiles.get(tile_id)
        if not tile:
            _log(f"Skip unknown tile_id: {tile_id}")
            continue
        tile_out = tiles_dir / tile_id
        tile_out.mkdir(exist_ok=True)
        done_count += 1
        _log(f"[{done_count}/{total}] Tile {tile_id}")

        # 1) Get scan CSV: from cache, or run GEE export + download
        if tile_id in csv_paths:
            scan_csv = Path(csv_paths[tile_id])
            if not scan_csv.is_file():
                _log(f"  Scan CSV not found: {scan_csv}")
                continue
            _log(f"  Using existing CSV: {scan_csv.name}")
        elif not skip_gee:
            _log(f"  GEE export + download...")
            scan_csv = run_tile_export_and_download(tile, run_dir, drive_folder, log=log)
            if scan_csv is None:
                scan_csv = run_dir / f"scan_{tile_id}.csv"
            if not Path(scan_csv).is_file():
                _log(f"  Download failed. The CSV was exported to your Google Drive folder '{drive_folder}'.")
                _log(f"  Download it from Drive; put it in run folder: {_rel(run_dir)}")
                _log(f"  Then use 'Upload folder & run score & merge' (select the Drive folder — we auto-detect names) or 'Score & merge only'.")
                continue
        else:
            _log(f"  No scan CSV provided; skipping.")
            continue

        # 2) Run existing scoring script
        _log(f"  Running scoring script (03_score_aoi.py)...")
        try:
            scored_path = run_scoring(
                scan_csv,
                tile_out,
                model_path,
                columns_path,
                top_pct,
                threshold=threshold,
            )
            tile_results.append((tile_id, tile_out))
            _log(f"  Scoring done -> {tile_out.name}/")
        except Exception as e:
            _log(f"  Scoring failed: {e}")
            continue

    if not tile_results:
        return {"ok": False, "error": "No tiles completed (export/download or scoring failed).", "run_dir": _rel(run_dir), "log": log}

    # 3) Merge
    combined_csv = run_dir / "combined_results.csv"
    combined_geojson = run_dir / "combined_results.geojson"
    try:
        _log("Merging tile results...")
        merge_scored_tiles(tile_results, combined_csv, combined_geojson)
        _log(f"Done. Merged {len(tile_results)} tiles -> {combined_csv.name}")
    except Exception as e:
        return {"ok": False, "error": str(e), "run_dir": _rel(run_dir), "log": log}

    # 4) Detect camps: filter merged results to predicted_label == 1, sorted by p_camp
    detected_csv = run_dir / "detected_camps.csv"
    detected_geojson = run_dir / "detected_camps.geojson"
    try:
        n_camps = write_detected_camps(combined_csv, detected_csv, detected_geojson)
        _log(f"Detected {n_camps} camp point(s) -> {detected_csv.name}")
    except Exception as e:
        _log(f"Warning: could not write detected camps: {e}")

    # 5) Camp zones from detected_camps only (top-selected points), not from all above-threshold
    combined_camp_zones = run_dir / "combined_camp_zones.geojson"
    try:
        if detected_csv.is_file():
            detected_df = pd.read_csv(detected_csv)
            zone_features = _build_camp_zone_features_from_df(
                detected_df,
                eps_m=CAMP_ZONE_EPS_M,
                min_samples=CAMP_ZONE_MIN_SAMPLES,
                buffer_m=CAMP_ZONE_BUFFER_M,
                isolated_min_p_camp=CAMP_ZONE_ISOLATED_MIN_P_CAMP,
            )
        else:
            zone_features = []
        combined_camp_zones.write_text(json.dumps({"type": "FeatureCollection", "features": zone_features}))
        _log(f"Camp zones (from detected_camps): {len(zone_features)} zone(s) -> {combined_camp_zones.name}")
    except Exception as e:
        _log(f"Warning: could not build camp zones: {e}")

    return {
        "ok": True,
        "run_dir": _rel(run_dir),
        "combined_csv": _rel(combined_csv),
        "combined_geojson": _rel(combined_geojson) if combined_geojson.is_file() else None,
        "detected_camps_csv": _rel(detected_csv) if detected_csv.is_file() else None,
        "detected_camps_geojson": _rel(detected_geojson) if detected_geojson.is_file() else None,
        "camp_zones_geojson": _rel(combined_camp_zones) if combined_camp_zones.is_file() else None,
        "tile_results": [_rel(d) for _, d in tile_results],
        "log": log,
    }
