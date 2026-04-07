"""
Background job: GEE focal GeoTIFF export + Drive download + score_raster.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = SCRIPT_DIR / "outputs"
RASTER_SCAN_ROOT = OUTPUTS_DIR / "raster_scan"
GEE_DRIVE_FOLDER = "GEEFinal"


def _drive_download_chunk_bytes() -> int:
    """MediaIoBaseDownload default is 1 MB — too many round trips for multi-GB GeoTIFFs."""
    try:
        mb = float(os.environ.get("CEECOWS_DRIVE_CHUNK_MB", "128").strip())
    except ValueError:
        mb = 128.0
    return max(1024 * 1024, int(mb * 1024 * 1024))


def _wait_for_task(task, timeout_seconds: int = 7200, poll_interval: int = 15, log: list | None = None) -> bool:
    start = time.time()
    last_log_min = -1
    while time.time() - start < timeout_seconds:
        status = task.status()
        state = status.get("state")
        if state == "COMPLETED":
            if log is not None:
                log.append(f"  GEE export completed ({int(time.time() - start)}s).")
            return True
        if state == "FAILED":
            err_msg = status.get("error_message", status)
            if log is not None:
                log.append("  GEE task FAILED — full status (for debugging):")
                try:
                    log.append(json.dumps(status, indent=2, default=str))
                except Exception:
                    log.append(str(status))
            raise RuntimeError(f"GEE export failed: {err_msg}")
        elapsed_min = int((time.time() - start) / 60)
        if log is not None and elapsed_min > last_log_min and elapsed_min > 0:
            last_log_min = elapsed_min
            log.append(f"  Waiting for GEE raster export... {elapsed_min} min elapsed.")
        time.sleep(poll_interval)
    raise TimeoutError(f"GEE export did not finish within {timeout_seconds}s")


def download_geotiff_from_drive(
    file_prefix: str,
    folder_name: str,
    out_path: Path,
    log: list | None = None,
    *,
    chunk_bytes: int | None = None,
) -> bool:
    """Find the most recent Drive file whose name contains file_prefix and ends with .tif, download to out_path."""
    chunk_bytes = chunk_bytes if chunk_bytes is not None else _drive_download_chunk_bytes()

    def _msg(s: str) -> None:
        if log is not None:
            log.append(s)

    try:
        from googleapiclient.discovery import build
        from googleapiclient.http import MediaIoBaseDownload
    except ImportError:
        _msg("  Drive API not installed: pip install google-api-python-client google-auth")
        return False

    try:
        import google.auth

        creds, _ = google.auth.default(
            scopes=["https://www.googleapis.com/auth/drive.readonly"],
        )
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
        _msg(f"  Drive folder '{folder_name}' not found.")
        return False
    folder_id = folder_list[0]["id"]

    q = (
        f"'{folder_id}' in parents and trashed=false and "
        f"name contains '{file_prefix}' and name contains '.tif'"
    )
    try:
        files = service.files().list(
            q=q,
            fields="files(id, name, modifiedTime)",
            pageSize=10,
            orderBy="modifiedTime desc",
        ).execute()
        file_list = files.get("files", [])
    except Exception as e:
        _msg(f"  Drive list files failed: {e}")
        return False
    if not file_list:
        _msg(f"  No .tif file containing '{file_prefix}' in '{folder_name}'. Download from Earth Engine Tasks if needed.")
        return False
    file_id = file_list[0]["id"]
    fname = file_list[0].get("name", file_id)
    _msg(f"  Downloading Drive file: {fname} (chunk {chunk_bytes // (1024 * 1024)} MB)")

    try:
        request = service.files().get_media(fileId=file_id)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "wb") as fh:
            downloader = MediaIoBaseDownload(fh, request, chunksize=chunk_bytes)
            done = False
            while not done:
                _, done = downloader.next_chunk()
        return True
    except Exception as e:
        _msg(f"  Drive download failed: {e}")
        return False


def run_raster_scan_pipeline(
    geojson: dict,
    project: str,
    job_dir: Path,
    drive_folder: str = GEE_DRIVE_FOLDER,
    scale_m: float = 30.0,
    log: list | None = None,
) -> dict:
    """
    ee.Initialize, export focal stack, wait, download GeoTIFF, run score_raster.py.
    Returns result dict with paths (relative to SCRIPT_DIR where useful).
    """
    import ee

    from gee_raster_export import (
        collect_export_diagnostics,
        diagnostics_log_lines,
        export_feature_raster_for_aoi_geojson,
        geometry_from_geojson,
    )

    def _log(msg: str) -> None:
        if log is not None:
            log.append(msg)

    job_dir.mkdir(parents=True, exist_ok=True)
    ee.Initialize(project=project)

    geom = geometry_from_geojson(geojson)
    debug_bundle: dict = {"ee_project": project, "drive_folder": drive_folder}
    try:
        debug_bundle["preflight"] = collect_export_diagnostics(geom, scale_m)
    except Exception as e:
        debug_bundle["preflight"] = {"error": str(e)}
    debug_path = job_dir / "raster_export_debug.json"
    try:
        debug_path.write_text(json.dumps(debug_bundle, indent=2, default=str), encoding="utf-8")
        _log(f"Wrote {debug_path.relative_to(SCRIPT_DIR)}")
    except Exception as e:
        _log(f"  Could not write raster_export_debug.json: {e}")
    for line in diagnostics_log_lines(debug_bundle.get("preflight", debug_bundle)):
        _log(line)

    _log("Starting GEE export: single multi-band stack at scale_m…")
    task, desc, fp = export_feature_raster_for_aoi_geojson(geojson, folder=drive_folder, scale_m=scale_m)
    task.start()
    _log(f"Export task: {desc} (prefix: {fp})")
    try:
        debug_bundle["gee_task_status_after_start"] = {"export": task.status()}
        debug_path.write_text(json.dumps(debug_bundle, indent=2, default=str), encoding="utf-8")
    except Exception as e:
        _log(f"  (debug) Could not read task.status after start: {e}")
    try:
        _wait_for_task(task, log=log)
    except Exception:
        try:
            debug_bundle["gee_task_status_on_failure"] = {"export": task.status()}
            debug_path.write_text(json.dumps(debug_bundle, indent=2, default=str), encoding="utf-8")
        except Exception:
            pass
        raise

    tif_path = job_dir / "feature_stack.tif"
    _log("Downloading GeoTIFF from Google Drive (large chunks)…")
    ok = download_geotiff_from_drive(fp, drive_folder, tif_path, log=log)
    if not ok:
        return {
            "ok": False,
            "error": "Drive download failed. Export may still be in Drive — download the GeoTIFF manually or run score_raster.py on feature_stack.tif.",
            "job_dir": str(job_dir.relative_to(SCRIPT_DIR)),
            "file_prefix": fp,
            "debug": debug_bundle,
            "debug_path": str(debug_path.relative_to(SCRIPT_DIR)),
        }

    model_path = OUTPUTS_DIR / "random_forest_model.joblib"
    cols_path = OUTPUTS_DIR / "feature_columns.json"
    if not model_path.is_file() or not cols_path.is_file():
        return {
            "ok": False,
            "error": "Train the model first (outputs/random_forest_model.joblib + feature_columns.json).",
            "job_dir": str(job_dir.relative_to(SCRIPT_DIR)),
            "debug": debug_bundle,
            "debug_path": str(debug_path.relative_to(SCRIPT_DIR)),
        }

    _log("Scoring raster with sklearn...")
    cmd = [
        sys.executable,
        str(SCRIPT_DIR / "score_raster.py"),
        "--in_tif",
        str(tif_path),
        "--out_dir",
        str(job_dir),
        "--model",
        str(model_path),
        "--columns",
        str(cols_path),
    ]
    r = subprocess.run(cmd, cwd=str(SCRIPT_DIR), capture_output=True, text=True)
    if r.returncode != 0:
        err = (r.stderr or "") + (r.stdout or "")
        return {
            "ok": False,
            "error": f"score_raster failed: {err[-2000:]}",
            "job_dir": str(job_dir.relative_to(SCRIPT_DIR)),
            "debug": debug_bundle,
            "debug_path": str(debug_path.relative_to(SCRIPT_DIR)),
        }
    if r.stdout:
        _log(r.stdout.strip()[-500:])
    return {
        "ok": True,
        "job_dir": str(job_dir.relative_to(SCRIPT_DIR)),
        "artifacts": {
            "feature_tif": str(job_dir.relative_to(SCRIPT_DIR) / "feature_stack.tif"),
            "p_camp": str(job_dir.relative_to(SCRIPT_DIR) / "p_camp.tif"),
            "camp_mask": str(job_dir.relative_to(SCRIPT_DIR) / "camp_mask.tif"),
            "candidates_geojson": str(job_dir.relative_to(SCRIPT_DIR) / "candidates.geojson"),
        },
        "debug": debug_bundle,
        "debug_path": str(debug_path.relative_to(SCRIPT_DIR)),
    }
