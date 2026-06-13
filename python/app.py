"""
Barebones webapp to train and score the camp model without using the command line.
- Train: upload training CSV → runs 02_train_model.py → outputs model, feature_columns, feature_importances.
- Score: upload scan CSV (+ optional model/columns) → runs 03_score_aoi.py → outputs scored grid + top candidates.
- Country scan: run pipeline in background; poll /country_scan/status/<job_id> for live log.
"""

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

import joblib

from io import BytesIO

from flask import Flask, request, jsonify, send_file, send_from_directory
from werkzeug.exceptions import RequestEntityTooLarge

# Paths relative to this file
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
UPLOADS_DIR = SCRIPT_DIR / "uploads"
OUTPUTS_DIR = SCRIPT_DIR / "outputs"
SCAN_RESULTS_DIR = OUTPUTS_DIR / "scan_results"

# Default Google Cloud / Earth Engine project when env and UI leave it blank
DEFAULT_EE_PROJECT = "research-survey-11aa2"

# Background jobs for country scan: job_id -> { "status": "running"|"done"|"error", "log": [], "result": {}|None, "error": str|None }
_country_scan_jobs = {}
# Focal raster export + score jobs
_raster_scan_jobs = {}
_jobs_lock = threading.Lock()

UPLOADS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)
SCAN_RESULTS_DIR.mkdir(exist_ok=True)


def _max_upload_bytes_from_env() -> int:
    """Per-request body limit (e.g. feature_stack.tif upload). Override: CEECOWS_MAX_UPLOAD_MB."""
    raw = os.environ.get("CEECOWS_MAX_UPLOAD_MB") or os.environ.get("MAX_CONTENT_LENGTH_MB")
    if raw:
        try:
            return int(float(raw.strip()) * 1024 * 1024)
        except ValueError:
            pass
    return 4096 * 1024 * 1024  # 4 GB default — large multi-band GeoTIFF uploads


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = _max_upload_bytes_from_env()


@app.errorhandler(RequestEntityTooLarge)
def _handle_upload_too_large(_e):
    """Werkzeug otherwise returns HTML for 413; the raster page expects JSON."""
    mb = max(1, app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024))
    return jsonify(
        {
            "ok": False,
            "error": (
                f"Upload too large (max {mb} MB per request). "
                "Set environment variable CEECOWS_MAX_UPLOAD_MB (e.g. 4096) and restart the app, "
                "or reduce file size (tile AOI, coarser export). "
                "If you use nginx/reverse proxy, raise its client_max_body_size too."
            ),
        }
    ), 413


def run_cmd(cmd: list[str], cwd: Path, timeout: int = 300) -> tuple[str, str, int]:
    """Run command, return (stdout, stderr, returncode)."""
    try:
        r = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return (r.stdout or "", r.stderr or "", r.returncode)
    except subprocess.TimeoutExpired:
        return ("", "Process timed out.", -1)
    except Exception as e:
        return ("", str(e), -1)


@app.route("/")
def index():
    r = send_from_directory(SCRIPT_DIR, "index.html")
    # Prevent caching so button handlers and fixes always load
    r.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    r.headers["Pragma"] = "no-cache"
    r.headers["Expires"] = "0"
    return r


def _rel_to_script(path: Path | None) -> str | None:
    """Return path relative to SCRIPT_DIR when possible for download links."""
    if path is None:
        return None
    try:
        return str(path.relative_to(SCRIPT_DIR))
    except ValueError:
        return str(path)


def _latest_file(*paths: Path) -> Path | None:
    """Newest existing file from a list of candidates."""
    existing = [p for p in paths if p and p.is_file()]
    if not existing:
        return None
    return max(existing, key=lambda p: p.stat().st_mtime)


def _recent_run_dirs(root: Path, limit: int = 5) -> list[dict]:
    """Most recent run directories under a root, including key output files when present."""
    if not root.is_dir():
        return []
    dirs = [p for p in root.iterdir() if p.is_dir()]
    dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    runs = []
    for d in dirs[:limit]:
        runs.append(
            {
                "name": d.name,
                "path": _rel_to_script(d),
                "updated_at": int(d.stat().st_mtime),
                "combined_csv": _rel_to_script(d / "combined_results.csv") if (d / "combined_results.csv").is_file() else None,
                "combined_geojson": _rel_to_script(d / "combined_results.geojson") if (d / "combined_results.geojson").is_file() else None,
                "scored_grid_csv": _rel_to_script(d / "scored_grid.csv") if (d / "scored_grid.csv").is_file() else None,
                "scored_grid_geojson": _rel_to_script(d / "scored_grid.geojson") if (d / "scored_grid.geojson").is_file() else None,
                "top_candidates_csv": _rel_to_script(d / "top_candidates.csv") if (d / "top_candidates.csv").is_file() else None,
                "top_candidates_geojson": _rel_to_script(d / "top_candidates.geojson") if (d / "top_candidates.geojson").is_file() else None,
                "detected_camps_csv": _rel_to_script(d / "detected_camps.csv") if (d / "detected_camps.csv").is_file() else None,
                "camp_zones_geojson": _rel_to_script(d / "combined_camp_zones.geojson") if (d / "combined_camp_zones.geojson").is_file() else None,
                "p_camp_tif": _rel_to_script(d / "p_camp.tif") if (d / "p_camp.tif").is_file() else None,
                "candidates_geojson": _rel_to_script(d / "candidates.geojson") if (d / "candidates.geojson").is_file() else None,
            }
        )
    return runs


@app.route("/pipeline_state")
def pipeline_state():
    """UI bootstrap: what is already trained, latest outputs, and quick links."""
    metrics_path = OUTPUTS_DIR / "train_metrics.json"
    model_path = OUTPUTS_DIR / "random_forest_model.joblib"
    columns_path = OUTPUTS_DIR / "feature_columns.json"
    feature_importances_path = OUTPUTS_DIR / "feature_importances.csv"
    latest_scan_csv = _latest_file(
        SCAN_RESULTS_DIR / "scored_grid.csv",
        *SCAN_RESULTS_DIR.glob("run_*/scored_grid.csv"),
    )
    latest_scan_geojson = _latest_file(
        SCAN_RESULTS_DIR / "scored_grid.geojson",
        *SCAN_RESULTS_DIR.glob("run_*/scored_grid.geojson"),
    )
    latest_top_candidates = _latest_file(
        SCAN_RESULTS_DIR / "top_candidates.csv",
        *SCAN_RESULTS_DIR.glob("run_*/top_candidates.csv"),
    )
    metrics = None
    if metrics_path.is_file():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            metrics = None

    return jsonify(
        {
            "ok": True,
            "project": os.environ.get("EARTHENGINE_PROJECT")
            or os.environ.get("GOOGLE_CLOUD_PROJECT")
            or DEFAULT_EE_PROJECT,
            "training": {
                "has_model": model_path.is_file(),
                "has_feature_columns": columns_path.is_file(),
                "has_feature_importances": feature_importances_path.is_file(),
                "metrics": metrics,
                "artifacts": {
                    "model": _rel_to_script(model_path) if model_path.is_file() else None,
                    "feature_columns": _rel_to_script(columns_path) if columns_path.is_file() else None,
                    "feature_importances": _rel_to_script(feature_importances_path) if feature_importances_path.is_file() else None,
                    "metrics": _rel_to_script(metrics_path) if metrics_path.is_file() else None,
                },
            },
            "testing": {
                "latest_score_csv": _rel_to_script(latest_scan_csv),
                "latest_score_geojson": _rel_to_script(latest_scan_geojson),
                "latest_top_candidates_csv": _rel_to_script(latest_top_candidates),
                "recent_single_runs": _recent_run_dirs(SCAN_RESULTS_DIR, limit=4),
                "recent_country_runs": _recent_run_dirs(OUTPUTS_DIR / "country_scan", limit=4),
                "recent_raster_runs": _recent_run_dirs(OUTPUTS_DIR / "raster_scan", limit=4),
            },
            "collection": {
                "docs": {
                    "run_guide": "python/RUN.md",
                    "gee_readme": "gee/README.md",
                    "survey_footprints": "Docs/survey_footprints.md",
                },
                "scripts": {
                    "training_extraction": "gee/01_training_data_extraction.js",
                    "scan_aoi": "gee/03_scan_aoi.js",
                    "export_feature_raster": "gee/04_export_feature_raster.js",
                },
            },
        }
    )


@app.route("/train", methods=["POST"])
def train():
    """Run training: expect 'training_csv' file. Saves to uploads/training.csv and runs 02_train_model.py."""
    if "training_csv" not in request.files:
        return jsonify({"ok": False, "error": "Missing file: training_csv"}), 400
    f = request.files["training_csv"]
    if not f.filename:
        return jsonify({"ok": False, "error": "No file selected"}), 400
    csv_path = UPLOADS_DIR / "training.csv"
    try:
        f.save(str(csv_path))
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500
    if not csv_path.is_file():
        return jsonify({"ok": False, "error": "Failed to save file"}), 500

    threshold_mode = (request.form.get("threshold_mode") or "auto").strip().lower()
    threshold_value = (request.form.get("threshold_value") or "").strip()

    test_csv_path = None
    if "test_csv" in request.files and request.files["test_csv"].filename:
        tf = request.files["test_csv"]
        test_csv_path = UPLOADS_DIR / "test.csv"
        tf.save(str(test_csv_path))

    python_exe = sys.executable
    cmd = [python_exe, str(SCRIPT_DIR / "02_train_model.py"), "--csv", str(csv_path)]
    if threshold_mode in ("auto", "constant"):
        cmd.extend(["--threshold_mode", threshold_mode])
    if threshold_mode == "constant" and threshold_value:
        try:
            t = float(threshold_value)
            if 0.0 <= t <= 1.0:
                cmd.extend(["--threshold_value", str(t)])
        except ValueError:
            pass
    if test_csv_path and test_csv_path.is_file():
        cmd.extend(["--test_csv", str(test_csv_path)])
    stdout, stderr, code = run_cmd(cmd, SCRIPT_DIR)
    log = (stdout + "\n" + stderr).strip()
    if code != 0:
        return jsonify({"ok": False, "log": log, "returncode": code}), 200

    def rel(p):
        return str(p.relative_to(SCRIPT_DIR)) if p.is_relative_to(SCRIPT_DIR) else str(p)
    metrics = None
    metrics_path = OUTPUTS_DIR / "train_metrics.json"
    if metrics_path.is_file():
        try:
            metrics = json.loads(metrics_path.read_text())
        except Exception:
            pass
    return jsonify({
        "ok": True,
        "log": log,
        "artifacts": {
            "model": rel(OUTPUTS_DIR / "random_forest_model.joblib"),
            "feature_columns": rel(OUTPUTS_DIR / "feature_columns.json"),
            "feature_importances": rel(OUTPUTS_DIR / "feature_importances.csv"),
        },
        "metrics": metrics,
    })


def _pure_class_spatial_groups(coords, y, n_splits: int, random_state: int = 42):
    """
    Build spatial clusters separately for camp vs non-camp so each group is class-pure.
    StratifiedGroupKFold can then assign groups to folds with balanced class counts.
    """
    import numpy as np
    from sklearn.cluster import KMeans

    groups = np.zeros(len(y), dtype=np.int64)
    next_gid = 0
    for label in (0, 1):
        mask = y == label
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            continue
        sub = coords[idxs]
        n_sub = len(idxs)
        n_g = max(n_splits, min(max(1, n_sub // 3), 60))
        n_g = min(n_g, n_sub)
        if n_g <= 1:
            labels_sub = np.zeros(n_sub, dtype=int)
        else:
            km = KMeans(n_clusters=n_g, random_state=random_state, n_init=10)
            labels_sub = km.fit_predict(sub)
        for j, row_idx in enumerate(idxs):
            groups[row_idx] = next_gid + int(labels_sub[j])
        next_gid += int(labels_sub.max()) + 1
    return groups


@app.route("/train_spatial_cv", methods=["POST"])
def train_spatial_cv():
    """
    5-fold stratified spatial cross-validation:
    - Build class-pure spatial groups (KMeans on lon/lat within camp and within non-camp)
    - StratifiedGroupKFold assigns whole groups to folds so each test fold has similar
      camp vs non-camp proportions (avoids empty-camp folds from a single mixed KMeans blob)
    This does NOT write model artifacts; it only returns fold metrics + summary + fold_geojson.
    """
    if "training_csv" not in request.files:
        return jsonify({"ok": False, "error": "Missing file: training_csv"}), 400
    f = request.files["training_csv"]
    if not f.filename:
        return jsonify({"ok": False, "error": "No file selected"}), 400

    threshold_mode = (request.form.get("threshold_mode") or "auto").strip().lower()
    threshold_value = (request.form.get("threshold_value") or "").strip()
    try:
        threshold_value_f = float(threshold_value) if threshold_value else 0.5
    except ValueError:
        threshold_value_f = 0.5

    try:
        import numpy as np
        import pandas as pd
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import (
            accuracy_score,
            balanced_accuracy_score,
            confusion_matrix,
            f1_score,
            precision_recall_curve,
            precision_score,
            recall_score,
            roc_auc_score,
        )
        from sklearn.model_selection import StratifiedGroupKFold

        # Reuse the same cleaning + feature logic as the CLI trainer to stay consistent.
        import importlib

        tm = importlib.import_module("02_train_model")
        LABEL_COL = tm.LABEL_COL
        FEATURE_COLS = tm.FEATURE_COLS

        # Read CSV from upload stream
        df = pd.read_csv(f.stream)
        # Mirror CLI cleaning steps
        debug_cols = [c for c in df.columns if str(c).startswith("debug_") or str(c).startswith("system:")]
        if debug_cols:
            df = df.drop(columns=debug_cols)
        tm._parse_geo_to_lonlat(df)
        for col in df.columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].replace(list(tm.NO_DATA_SENTINELS), np.nan)
        tm.add_combo_features(df)

        available = [c for c in FEATURE_COLS if c in df.columns]
        if LABEL_COL not in df.columns:
            return jsonify({"ok": False, "error": f"label column '{LABEL_COL}' not found in CSV"}), 400

        df, available, _lc_mode_spec = tm.expand_lc_mode_categorical(df, available)

        # Keep lon/lat for spatial clustering, but don't include them in X
        coord_cols = [c for c in ("lon", "lat", "longitude", "latitude") if c in df.columns]
        if not coord_cols:
            return jsonify({"ok": False, "error": "No lon/lat columns found (and no .geo to parse). Spatial CV requires coordinates."}), 400
        lon_col = "lon" if "lon" in df.columns else ("longitude" if "longitude" in df.columns else None)
        lat_col = "lat" if "lat" in df.columns else ("latitude" if "latitude" in df.columns else None)
        if lon_col is None or lat_col is None:
            return jsonify({"ok": False, "error": "Could not determine lon/lat columns for spatial CV."}), 400

        keep_cols = [LABEL_COL, lon_col, lat_col] + [c for c in available if c in df.columns]
        df = df[keep_cols].copy()
        available = [c for c in available if c in df.columns]

        # Drop NaNs in features (same as CLI)
        before = len(df)
        df = df.dropna(subset=available)
        dropped = before - len(df)
        if len(df) < 10:
            return jsonify({"ok": False, "error": f"Too few rows after cleaning ({len(df)})."}), 400

        coords = df[[lon_col, lat_col]].astype(float).values
        valid = ~(np.isnan(coords).any(axis=1))
        if valid.sum() < 10:
            return jsonify({"ok": False, "error": "Too few valid coordinate rows for spatial CV."}), 400

        y_all = df[LABEL_COL].values.astype(int)
        n_camp = int((y_all == 1).sum())
        n_non = int((y_all == 0).sum())
        n_splits = 5
        if n_camp < n_splits or n_non < n_splits:
            return jsonify(
                {
                    "ok": False,
                    "error": (
                        f"Stratified 5-fold CV needs at least {n_splits} samples in each class. "
                        f"Got camp={n_camp}, non-camp={n_non}."
                    ),
                }
            ), 400

        groups = _pure_class_spatial_groups(coords, y_all, n_splits=n_splits, random_state=42)
        n_groups = int(groups.max()) + 1 if len(groups) else 0

        # Which fold each row is tested in (each row appears in exactly one test fold)
        fold_of_row = np.full(len(df), -1, dtype=int)
        X_dummy = np.zeros((len(df), 1))
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
        try:
            split_iter = list(sgkf.split(X_dummy, y_all, groups))
        except ValueError as e:
            return jsonify({"ok": False, "error": f"Could not build stratified spatial folds: {e}"}), 400

        for fold_num, (_train_idx, test_idx) in enumerate(split_iter):
            fold_of_row[test_idx] = fold_num

        if (fold_of_row < 0).any():
            return jsonify({"ok": False, "error": "Internal error: not all rows assigned to a CV fold."}), 500

        def pick_threshold(y_true: np.ndarray, prob: np.ndarray) -> float:
            if threshold_mode == "constant":
                t = float(threshold_value_f)
                return t if 0.0 <= t <= 1.0 else 0.5
            # auto: optimize F1 on training set
            prec, rec, thresh = precision_recall_curve(y_true, prob, pos_label=1)
            if thresh.size == 0:
                return 0.5
            f1 = 2 * prec * rec / (prec + rec + 1e-12)
            # last element in prec/rec has no corresponding threshold
            best_idx = int(np.nanargmax(f1[:-1])) if f1.size > 1 else 0
            t = float(thresh[best_idx])
            return t if 0.0 < t < 1.0 else 0.5

        def fold_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict:
            y_pred = (y_prob >= threshold).astype(int)
            cm = confusion_matrix(y_true, y_pred).tolist()
            out = {
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
                "f1_camp": float(f1_score(y_true, y_pred, average="binary", pos_label=1)),
                "f1_non_camp": float(f1_score(y_true, y_pred, average="binary", pos_label=0)),
                "precision_camp": float(precision_score(y_true, y_pred, zero_division=0, pos_label=1)),
                "recall_camp": float(recall_score(y_true, y_pred, zero_division=0, pos_label=1)),
                "precision_non_camp": float(precision_score(y_true, y_pred, zero_division=0, pos_label=0)),
                "recall_non_camp": float(recall_score(y_true, y_pred, zero_division=0, pos_label=0)),
                "support_camp": int((y_true == 1).sum()),
                "support_non_camp": int((y_true == 0).sum()),
                "confusion_matrix": cm,
                "threshold": float(threshold),
                "threshold_mode": "constant" if threshold_mode == "constant" else "auto",
            }
            try:
                auc = float(roc_auc_score(y_true, y_prob))
                # Some degenerate folds can yield NaN; browsers reject NaN in JSON.
                out["auc"] = auc if np.isfinite(auc) else None
            except ValueError:
                out["auc"] = None
            return out

        folds = []
        # Model config matches CLI
        model_kwargs = dict(
            n_estimators=500,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )

        for k, (train_idx, test_idx) in enumerate(split_iter):
            train_df = df.iloc[train_idx]
            test_df = df.iloc[test_idx]
            X_train = train_df[available].values.astype(np.float64)
            y_train = train_df[LABEL_COL].values.astype(int)
            X_test = test_df[available].values.astype(np.float64)
            y_test = test_df[LABEL_COL].values.astype(int)

            clf = RandomForestClassifier(**model_kwargs)
            clf.fit(X_train, y_train)
            p_train = clf.predict_proba(X_train)[:, 1]
            t = pick_threshold(y_train, p_train)
            p_test = clf.predict_proba(X_test)[:, 1]
            m = fold_metrics(y_test, p_test, t)
            m["fold"] = k
            m["n_groups_train"] = int(len(np.unique(groups[train_idx])))
            m["n_groups_test"] = int(len(np.unique(groups[test_idx])))
            m["skipped"] = False
            folds.append(m)

        # GeoJSON for minimap: one point per row, colored by test fold; label encodes class
        features = []
        for i in range(len(df)):
            features.append(
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "Point",
                        "coordinates": [float(df.iloc[i][lon_col]), float(df.iloc[i][lat_col])],
                    },
                    "properties": {
                        "fold": int(fold_of_row[i]),
                        "label": int(y_all[i]),
                        "group": int(groups[i]),
                    },
                }
            )
        fold_geojson = {"type": "FeatureCollection", "features": features}

        # Summary across non-skipped folds
        valid_folds = [f for f in folds if not f.get("skipped")]
        def mean_std(key: str):
            vals = []
            for f in valid_folds:
                v = f.get(key)
                if v is None:
                    continue
                try:
                    vf = float(v)
                except (TypeError, ValueError):
                    continue
                if np.isfinite(vf):
                    vals.append(vf)
            if not vals:
                return {"mean": None, "std": None}
            arr = np.array(vals, dtype=float)
            return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0))}

        fold_balance = []
        for k in range(n_splits):
            test_mask = fold_of_row == k
            fold_balance.append(
                {
                    "fold": k,
                    "n_camp": int((y_all[test_mask] == 1).sum()),
                    "n_non_camp": int((y_all[test_mask] == 0).sum()),
                }
            )

        summary = {
            "n_rows": int(len(df)),
            "dropped_nan_rows": int(dropped),
            "n_splits": int(n_splits),
            "n_spatial_groups": int(n_groups),
            "cv_method": "stratified_group_kfold_pure_class_kmeans_groups",
            "fold_balance": fold_balance,
            "threshold_mode": "constant" if threshold_mode == "constant" else "auto",
            "threshold_value": float(threshold_value_f),
            "metrics": {
                "accuracy": mean_std("accuracy"),
                "balanced_accuracy": mean_std("balanced_accuracy"),
                "auc": mean_std("auc"),
                "f1_camp": mean_std("f1_camp"),
                "precision_camp": mean_std("precision_camp"),
                "recall_camp": mean_std("recall_camp"),
            },
        }

        return jsonify(
            {
                "ok": True,
                "folds": folds,
                "summary": summary,
                "features_used": available,
                "fold_geojson": fold_geojson,
            }
        )
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/score", methods=["POST"])
def score():
    """Run scoring: expect 'scan_csv' file; optional 'model_file', 'columns_file'; form: top_pct, new_folder."""
    if "scan_csv" not in request.files:
        return jsonify({"ok": False, "error": "Missing file: scan_csv"}), 400
    f = request.files["scan_csv"]
    if not f.filename:
        return jsonify({"ok": False, "error": "No file selected"}), 400
    scan_path = UPLOADS_DIR / "scan.csv"
    try:
        f.save(str(scan_path))
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500
    if not scan_path.is_file():
        return jsonify({"ok": False, "error": "Failed to save file"}), 500

    top_pct = request.form.get("top_pct", "10").strip()
    try:
        top_pct_f = float(top_pct)
    except ValueError:
        top_pct_f = 10.0
    threshold_mode = (request.form.get("threshold_mode") or "model").strip().lower()
    threshold_value = (request.form.get("threshold_value") or "").strip()
    threshold_arg = None
    if threshold_mode == "custom" and threshold_value:
        try:
            t = float(threshold_value)
            if 0.0 <= t <= 1.0:
                threshold_arg = t
        except ValueError:
            threshold_arg = None
    use_new_folder = request.form.get("new_folder", "").strip().lower() in ("1", "true", "yes")
    out_dir = SCAN_RESULTS_DIR
    if use_new_folder:
        import time
        sub = f"run_{time.strftime('%Y%m%d_%H%M%S')}"
        out_dir = SCAN_RESULTS_DIR / sub
        out_dir.mkdir(parents=True, exist_ok=True)

    model_path = OUTPUTS_DIR / "random_forest_model.joblib"
    columns_path = OUTPUTS_DIR / "feature_columns.json"
    if "model_file" in request.files and request.files["model_file"].filename:
        fp = request.files["model_file"]
        model_path = UPLOADS_DIR / "model.joblib"
        fp.save(str(model_path))
    if "columns_file" in request.files and request.files["columns_file"].filename:
        fp = request.files["columns_file"]
        columns_path = UPLOADS_DIR / "feature_columns.json"
        fp.save(str(columns_path))

    if not model_path.is_file():
        return jsonify({"ok": False, "error": "Model file not found. Train first or upload a model."}), 400
    if not columns_path.is_file():
        return jsonify({"ok": False, "error": "Feature columns file not found. Train first or upload feature_columns.json."}), 400

    python_exe = sys.executable
    cmd = [
        python_exe,
        str(SCRIPT_DIR / "03_score_aoi.py"),
        "--in_csv", str(scan_path),
        "--model", str(model_path),
        "--columns", str(columns_path),
        "--top_pct", str(top_pct_f),
        "--out_dir", str(out_dir),
    ]
    if threshold_arg is not None:
        cmd.extend(["--threshold", str(threshold_arg)])
    stdout, stderr, code = run_cmd(cmd, SCRIPT_DIR)
    log = (stdout + "\n" + stderr).strip()
    if code != 0:
        return jsonify({"ok": False, "log": log, "returncode": code}), 200

    def rel(p):
        return str(p.relative_to(SCRIPT_DIR)) if p.is_relative_to(SCRIPT_DIR) else str(p)
    return jsonify({
        "ok": True,
        "log": log,
        "out_dir": str(out_dir),
        "artifacts": {
            "scored_grid_csv": rel(out_dir / "scored_grid.csv"),
            "scored_grid_geojson": rel(out_dir / "scored_grid.geojson"),
            "top_candidates_csv": rel(out_dir / "top_candidates.csv"),
            "top_candidates_geojson": rel(out_dir / "top_candidates.geojson"),
        },
    })


# ---------------------------------------------------------------------------
# Country scan: automated tile-based GEE scan + scoring over South Sudan
# ---------------------------------------------------------------------------

@app.route("/raster_scan")
def raster_scan_page():
    """Focal GeoTIFF export + pixel-wise scoring (no grid gaps)."""
    r = send_from_directory(SCRIPT_DIR, "raster_scan.html")
    r.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    return r


def _run_raster_scan_job(job_id: str, geometry: dict, project: str, scale_m: float) -> None:
    log_sink = _raster_scan_jobs[job_id]["log"]
    try:
        from raster_scan_job import RASTER_SCAN_ROOT, run_raster_scan_pipeline

        job_dir = RASTER_SCAN_ROOT / job_id
        result = run_raster_scan_pipeline(
            geojson=geometry,
            project=project,
            job_dir=job_dir,
            scale_m=scale_m,
            log=log_sink,
        )
        with _jobs_lock:
            _raster_scan_jobs[job_id]["status"] = "done" if result.get("ok") else "error"
            _raster_scan_jobs[job_id]["result"] = result
            if not result.get("ok"):
                _raster_scan_jobs[job_id]["error"] = result.get("error")
            if result.get("debug") is not None:
                _raster_scan_jobs[job_id]["debug"] = result["debug"]
    except Exception as e:
        log_sink.append(f"Error: {e}")
        dbg_path = SCRIPT_DIR / "outputs" / "raster_scan" / job_id / "raster_export_debug.json"
        dbg = None
        if dbg_path.is_file():
            try:
                dbg = json.loads(dbg_path.read_text(encoding="utf-8"))
            except Exception:
                pass
        with _jobs_lock:
            _raster_scan_jobs[job_id]["status"] = "error"
            _raster_scan_jobs[job_id]["error"] = str(e)
            if dbg is not None:
                _raster_scan_jobs[job_id]["debug"] = dbg


@app.route("/raster_scan/run", methods=["POST"])
def raster_scan_run():
    """
    JSON body: { "geometry": GeoJSON geometry object, "project": "gcp-project-id",
                 "scale_m": optional export resolution in meters (default 30) }
    """
    import os

    try:
        data = request.get_json(force=True, silent=True) or {}
        geometry = data.get("geometry")
        project = (data.get("project") or "").strip() or None
        scale_m = float(data.get("scale_m") or 30.0)
    except Exception:
        return jsonify({"ok": False, "error": "Invalid JSON", "log": []}), 400
    if not geometry or not isinstance(geometry, dict):
        return jsonify({"ok": False, "error": "Missing geometry (GeoJSON object)", "log": []}), 400
    resolved_project = (
        project
        or os.environ.get("EARTHENGINE_PROJECT")
        or os.environ.get("GOOGLE_CLOUD_PROJECT")
        or DEFAULT_EE_PROJECT
    )

    job_id = str(uuid.uuid4())
    with _jobs_lock:
        _raster_scan_jobs[job_id] = {"status": "running", "log": [], "result": None, "error": None, "debug": None}
    thread = threading.Thread(
        target=_run_raster_scan_job,
        args=(job_id, geometry, resolved_project, scale_m),
    )
    thread.daemon = True
    thread.start()
    return jsonify({"ok": True, "job_id": job_id})


@app.route("/raster_scan/status/<job_id>")
def raster_scan_status(job_id):
    with _jobs_lock:
        job = _raster_scan_jobs.get(job_id)
    if not job:
        return jsonify({"ok": False, "error": "Unknown job_id", "status": None, "log": []}), 404
    return jsonify({
        "ok": True,
        "status": job["status"],
        "log": list(job["log"]),
        "result": job.get("result"),
        "error": job.get("error"),
        "debug": job.get("debug"),
    })


@app.route("/raster_scan/diagnostics", methods=["POST"])
def raster_scan_diagnostics():
    """
    Same body as /raster_scan/run (geometry, project, scale_m) but only runs EE preflight
    diagnostics (projections, AOI stats, kernel pixel math). Does not start an export task.
    """
    import os

    try:
        data = request.get_json(force=True, silent=True) or {}
        geometry = data.get("geometry")
        project = (data.get("project") or "").strip() or None
        scale_m = float(data.get("scale_m") or 30.0)
    except Exception:
        return jsonify({"ok": False, "error": "Invalid JSON"}), 400
    if not geometry or not isinstance(geometry, dict):
        return jsonify({"ok": False, "error": "Missing geometry (GeoJSON object)"}), 400

    resolved_project = (
        project
        or os.environ.get("EARTHENGINE_PROJECT")
        or os.environ.get("GOOGLE_CLOUD_PROJECT")
        or DEFAULT_EE_PROJECT
    )
    try:
        import ee

        from gee_raster_export import collect_export_diagnostics, geometry_from_geojson, static_raster_export_config

        ee.Initialize(project=resolved_project)
        geom = geometry_from_geojson(geometry)
        diag = collect_export_diagnostics(geom, scale_m)
        static_cfg = static_raster_export_config()
    except Exception as e:
        try:
            from gee_raster_export import static_raster_export_config as _sc

            static_cfg = _sc()
        except Exception:
            static_cfg = None
        return jsonify({"ok": False, "error": str(e), "static_config": static_cfg}), 500

    return jsonify(
        {
            "ok": True,
            "ee_project": resolved_project,
            "scale_m": scale_m,
            "static_config": static_cfg,
            "preflight": diag,
        }
    )


def _run_score_raster_in_job_dir(job_dir: Path, tif_path: Path) -> tuple[dict, int]:
    """Run score_raster.py on tif_path; return (json_payload_dict, http_status)."""
    model_path = OUTPUTS_DIR / "random_forest_model.joblib"
    columns_path = OUTPUTS_DIR / "feature_columns.json"
    if not model_path.is_file():
        return ({"ok": False, "error": "Train the model first (outputs/random_forest_model.joblib missing)."}, 400)
    if not columns_path.is_file():
        return ({"ok": False, "error": "feature_columns.json missing. Train first."}, 400)

    python_exe = sys.executable
    cmd = [
        python_exe,
        str(SCRIPT_DIR / "score_raster.py"),
        "--in_tif",
        str(tif_path),
        "--out_dir",
        str(job_dir),
        "--model",
        str(model_path),
        "--columns",
        str(columns_path),
    ]
    stdout, stderr, code = run_cmd(cmd, SCRIPT_DIR, timeout=3600)
    log = (stdout + "\n" + stderr).strip()

    def rel(p: Path) -> str:
        try:
            return str(p.relative_to(SCRIPT_DIR))
        except ValueError:
            return str(p)

    if code != 0:
        return (
            {"ok": False, "error": "score_raster failed", "log": log, "returncode": code},
            200,
        )

    return (
        {
            "ok": True,
            "log": log,
            "job_dir": rel(job_dir),
            "artifacts": {
                "feature_tif": rel(tif_path),
                "p_camp": rel(job_dir / "p_camp.tif"),
                "camp_mask": rel(job_dir / "camp_mask.tif"),
                "candidates_geojson": rel(job_dir / "candidates.geojson"),
            },
        },
        200,
    )


@app.route("/raster_scan/score_upload", methods=["POST"])
def raster_scan_score_upload():
    """
    Upload a multi-band feature-stack GeoTIFF (e.g. downloaded manually from Drive)
    and run score_raster.py only. Saves as outputs/raster_scan/manual_<timestamp>/feature_stack.tif
    """
    import time

    if "feature_tif" not in request.files:
        return jsonify({"ok": False, "error": "Missing file field: feature_tif"}), 400
    f = request.files["feature_tif"]
    if not f or not f.filename:
        return jsonify({"ok": False, "error": "No file selected"}), 400
    name = (f.filename or "").lower()
    if not (name.endswith(".tif") or name.endswith(".tiff")):
        return jsonify({"ok": False, "error": "Upload a GeoTIFF (.tif or .tiff)"}), 400

    sub = f"manual_{time.strftime('%Y%m%d_%H%M%S')}"
    job_dir = OUTPUTS_DIR / "raster_scan" / sub
    job_dir.mkdir(parents=True, exist_ok=True)
    tif_path = job_dir / "feature_stack.tif"
    try:
        f.save(str(tif_path))
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

    try:
        import rasterio

        from gee_raster_export import RASTER_BAND_NAMES

        with rasterio.open(tif_path) as src:
            n_bands = src.count
        expected = len(RASTER_BAND_NAMES)
        if n_bands != expected:
            return jsonify(
                {
                    "ok": False,
                    "error": (
                        f"This GeoTIFF has {n_bands} bands; scoring expects {expected}. "
                        "Export or download the full multi-band feature stack from Earth Engine "
                        "(same band order as gee_raster_export.RASTER_BAND_NAMES)."
                    ),
                }
            ), 400
    except Exception as e:
        return jsonify({"ok": False, "error": f"Could not read GeoTIFF bands: {e}"}), 400

    payload, status = _run_score_raster_in_job_dir(job_dir, tif_path)
    return jsonify(payload), status


@app.route("/country_scan")
def country_scan_page():
    """Serve the country-scan UI (minimap + tile selection)."""
    r = send_from_directory(SCRIPT_DIR, "country_scan.html")
    r.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    return r


@app.route("/country_scan/grid")
def country_scan_grid():
    """Return GeoJSON of South Sudan ~10 km tiles for the minimap."""
    from country_scan.grid import grid_to_geojson
    geojson = grid_to_geojson()
    return jsonify(geojson)


def _run_country_scan_job(job_id: str, tile_ids: list, project: str | None) -> None:
    """Run the pipeline in the background; update _country_scan_jobs[job_id] with log and result."""
    log_sink = _country_scan_jobs[job_id]["log"]
    try:
        from country_scan.run_scan import run_country_scan
        model_path = OUTPUTS_DIR / "random_forest_model.joblib"
        columns_path = OUTPUTS_DIR / "feature_columns.json"
        result = run_country_scan(
            tile_ids=tile_ids,
            model_path=model_path,
            columns_path=columns_path,
            top_pct=10.0,
            project=project,
            log_sink=log_sink,
        )
        with _jobs_lock:
            _country_scan_jobs[job_id]["status"] = "done"
            _country_scan_jobs[job_id]["result"] = result
    except Exception as e:
        log_sink.append(f"Error: {e}")
        with _jobs_lock:
            _country_scan_jobs[job_id]["status"] = "error"
            _country_scan_jobs[job_id]["error"] = str(e)


@app.route("/country_scan/run", methods=["POST"])
def country_scan_run():
    """
    Start pipeline for selected tiles in the background. Returns job_id; poll GET /country_scan/status/<job_id> for live log.
    Expects JSON body: { "tile_ids": ["SS_0_0", ...], "project": "your-google-cloud-project-id" }.
    Project is required (or set EARTHENGINE_PROJECT / GOOGLE_CLOUD_PROJECT in the environment).
    """
    import os
    try:
        data = request.get_json(force=True, silent=True) or {}
        tile_ids = data.get("tile_ids") or []
        project = (data.get("project") or "").strip() or None
    except Exception:
        return jsonify({"ok": False, "error": "Invalid JSON or missing tile_ids", "log": []}), 400
    if not isinstance(tile_ids, list):
        return jsonify({"ok": False, "error": "tile_ids must be a list", "log": []}), 400
    if not tile_ids:
        return jsonify({"ok": False, "error": "No tiles selected", "log": []}), 400
    resolved_project = (
        project
        or os.environ.get("EARTHENGINE_PROJECT")
        or os.environ.get("GOOGLE_CLOUD_PROJECT")
        or DEFAULT_EE_PROJECT
    )

    job_id = str(uuid.uuid4())
    with _jobs_lock:
        _country_scan_jobs[job_id] = {"status": "running", "log": [], "result": None, "error": None}
    thread = threading.Thread(target=_run_country_scan_job, args=(job_id, tile_ids, resolved_project))
    thread.daemon = True
    thread.start()
    return jsonify({"ok": True, "job_id": job_id})


def _tile_id_from_filename(name: str) -> str | None:
    """Extract tile_id (e.g. SS_39_109) from GEE export filename like camp_scan_SS_39_109.csv."""
    import re
    # Use basename in case path is included (e.g. from zip)
    base = name.replace("\\", "/").split("/")[-1]
    m = re.search(r"(SS_\d+_\d+)", base, re.IGNORECASE)
    return m.group(1) if m else None


@app.route("/country_scan/upload_scan_csvs", methods=["POST"])
def country_scan_upload_scan_csvs():
    """
    Upload CSVs from a Drive folder (or a zip of it): accept multiple files or one .zip.
    Extract tile_id from each filename (e.g. camp_scan_SS_39_109.csv -> SS_39_109),
    save as run_dir/scan_<tile_id>.csv.
    Form: run_dir (required), file(s) in request.files.
    """
    import zipfile

    run_dir_str = (request.form.get("run_dir") or "").strip()
    if not run_dir_str:
        return jsonify({"ok": False, "error": "Missing run_dir", "tile_ids": []}), 400
    run_dir = (SCRIPT_DIR / run_dir_str).resolve()
    try:
        run_dir.relative_to(SCRIPT_DIR)
    except ValueError:
        return jsonify({"ok": False, "error": "run_dir must be under project", "tile_ids": []}), 400
    run_dir.mkdir(parents=True, exist_ok=True)

    files = []
    for key in request.files:
        f = request.files.getlist(key) if request.files.getlist(key) else [request.files.get(key)]
        for one in f:
            if one and one.filename and one.filename.strip():
                files.append(one)
    if not files:
        return jsonify({"ok": False, "error": "No files uploaded", "tile_ids": []}), 400

    to_process = []
    # If single .zip file, extract and use CSVs from inside
    if len(files) == 1 and (files[0].filename or "").lower().endswith(".zip"):
        try:
            z = zipfile.ZipFile(files[0].stream, "r")
            for info in z.infolist():
                if info.filename.lower().endswith(".csv") and not info.is_dir():
                    to_process.append((info.filename, z.read(info.filename)))
            z.close()
        except Exception as e:
            return jsonify({"ok": False, "error": f"Failed to read zip: {e}", "tile_ids": []}), 400
    else:
        for f in files:
            name = (f.filename or "").strip()
            to_process.append((name, f))

    if not to_process:
        return jsonify({"ok": False, "error": "No CSV files found (or zip was empty)", "tile_ids": []}), 400

    saved = []
    skipped = []
    for item in to_process:
        name, content_or_file = item[0], item[1]
        name = (name or "").strip().replace("\\", "/")
        if not name.lower().endswith(".csv"):
            skipped.append(name)
            continue
        tile_id = _tile_id_from_filename(name)
        if not tile_id:
            skipped.append(name)
            continue
        out_path = run_dir / f"scan_{tile_id}.csv"
        try:
            if hasattr(content_or_file, "read"):
                out_path.write_bytes(content_or_file.read())
            else:
                out_path.write_bytes(content_or_file) if isinstance(content_or_file, bytes) else out_path.write_text(content_or_file, encoding="utf-8")
            saved.append({"tile_id": tile_id, "from": name})
        except Exception as e:
            skipped.append(f"{name}: {e}")
    if not saved:
        return jsonify({
            "ok": False,
            "error": "No CSV had a recognizable tile_id (e.g. SS_39_109) in the filename. GEE exports are usually named like camp_scan_SS_39_109.csv",
            "tile_ids": [],
            "skipped": skipped,
        }), 400
    return jsonify({
        "ok": True,
        "run_dir": run_dir_str,
        "tile_ids": [s["tile_id"] for s in saved],
        "saved": saved,
        "skipped": skipped[:10],
    })


def _discover_scan_tile_ids(run_dir: Path) -> list[str]:
    """Find scan_<tile_id>.csv in run_dir and return list of tile_ids."""
    import re
    tile_ids = []
    for p in run_dir.iterdir():
        if p.is_file() and p.suffix.lower() == ".csv" and p.name.startswith("scan_"):
            # scan_SS_39_109.csv -> SS_39_109
            stem = p.stem  # scan_SS_39_109
            if stem.startswith("scan_"):
                tid = stem[5:]  # SS_39_109
                if re.match(r"SS_\d+_\d+", tid, re.IGNORECASE):
                    tile_ids.append(tid)
    return sorted(tile_ids)


@app.route("/country_scan/score_only", methods=["POST"])
def country_scan_score_only():
    """
    Run scoring + merge only (no GEE). Expects JSON: { "run_dir": "outputs/country_scan/run_...", "tile_ids": optional }.
    If tile_ids is omitted or empty, discovers them from run_dir (files scan_<tile_id>.csv).
    """
    try:
        data = request.get_json(force=True, silent=True) or {}
        run_dir_str = (data.get("run_dir") or "").strip()
        tile_ids = data.get("tile_ids") if data.get("tile_ids") is not None else []
        threshold_mode = (data.get("threshold_mode") or "model").strip().lower()
        threshold_value = data.get("threshold_value")
    except Exception:
        return jsonify({"ok": False, "error": "Invalid JSON", "log": []}), 400
    if not run_dir_str:
        return jsonify({"ok": False, "error": "Missing run_dir", "log": []}), 400
    run_dir = (SCRIPT_DIR / run_dir_str).resolve()
    try:
        run_dir.relative_to(SCRIPT_DIR)
    except ValueError:
        return jsonify({"ok": False, "error": "run_dir must be under project", "log": []}), 400
    if not run_dir.is_dir():
        return jsonify({"ok": False, "error": f"Folder not found: {run_dir}", "log": []}), 400
    if not isinstance(tile_ids, list):
        return jsonify({"ok": False, "error": "tile_ids must be a list", "log": []}), 400
    # If no tile_ids given, discover from scan_<tile_id>.csv in run_dir
    if not tile_ids:
        tile_ids = _discover_scan_tile_ids(run_dir)
    scan_csvs = {}
    for tid in tile_ids:
        p = run_dir / f"scan_{tid}.csv"
        if p.is_file():
            scan_csvs[tid] = p
    if not scan_csvs:
        return jsonify({
            "ok": False,
            "error": f"No scan_<tile_id>.csv files found in {run_dir}. Put CSVs named scan_SS_xx_yy.csv in that folder, or upload them above.",
            "log": [],
        }), 400
    from country_scan.run_scan import run_country_scan
    threshold = None
    if threshold_mode == "custom" and threshold_value not in ("", None):
        try:
            t = float(threshold_value)
            if 0.0 <= t <= 1.0:
                threshold = t
        except (TypeError, ValueError):
            threshold = None
    model_path = OUTPUTS_DIR / "random_forest_model.joblib"
    columns_path = OUTPUTS_DIR / "feature_columns.json"
    result = run_country_scan(
        tile_ids=list(scan_csvs.keys()),
        run_dir=run_dir,
        model_path=model_path,
        columns_path=columns_path,
        top_pct=10.0,
        skip_gee=True,
        scan_csvs=scan_csvs,
        threshold=threshold,
    )
    return jsonify(result)


@app.route("/country_scan/status/<job_id>")
def country_scan_status(job_id):
    """Return current status and log for a country-scan job. Poll this for live progress."""
    with _jobs_lock:
        job = _country_scan_jobs.get(job_id)
    if not job:
        return jsonify({"ok": False, "error": "Unknown job_id", "status": None, "log": []}), 404
    return jsonify({
        "ok": True,
        "status": job["status"],
        "log": list(job["log"]),
        "result": job.get("result"),
        "error": job.get("error"),
    })


@app.route("/explain", methods=["POST"])
def explain():
    """
    Return SHAP feature contributions for a single scored point.
    Expects JSON: { "features": { "ndvi_med": 0.38, "bsi_med": 0.10, ... } }
    Uses the current random_forest_model.joblib + feature_columns.json.
    Returns: { "ok": true, "p_camp": float, "contributions": [{"feature": str, "shap": float}, ...] }
    """
    try:
        import numpy as np
        from explain_shap import compute_tree_shap
    except ImportError as e:
        return jsonify({"ok": False, "error": f"Missing dependency: {e}"}), 500

    data = request.get_json(force=True, silent=True) or {}
    features_in = data.get("features")
    if not features_in or not isinstance(features_in, dict):
        return jsonify({"ok": False, "error": "Missing 'features' dict in request body"}), 400

    model_path = OUTPUTS_DIR / "random_forest_model.joblib"
    cols_path = OUTPUTS_DIR / "feature_columns.json"
    if not model_path.is_file():
        return jsonify({"ok": False, "error": "No trained model found. Train first."}), 400
    if not cols_path.is_file():
        return jsonify({"ok": False, "error": "feature_columns.json not found. Train first."}), 400

    try:
        bundle = joblib.load(model_path)
        model = bundle["model"]
        scaler = bundle.get("scaler")
        feature_cols = json.loads(cols_path.read_text())

        row = [float(features_in.get(c, 0.0)) for c in feature_cols]
        X = np.array([row])
        if scaler is not None:
            X = scaler.transform(X)

        p_camp, contributions = compute_tree_shap(model, X, feature_cols)

        return jsonify({"ok": True, "p_camp": p_camp, "contributions": contributions})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


@app.route("/raster_scan/explain_pixel", methods=["POST"])
def raster_scan_explain_pixel():
    """
    SHAP at a lon/lat by sampling feature_stack.tif from a completed raster job.
    JSON: { "lon": float, "lat": float, "job_dir": "outputs/raster_scan/<uuid>" }
    """
    try:
        import numpy as np
        from gee_raster_export import RASTER_BAND_NAMES
        from explain_shap import compute_tree_shap
        from raster_feature_prep import (
            build_features_for_model,
            load_feature_cols,
            load_model_bundle,
            sample_geotiff_bands,
        )
    except ImportError as e:
        return jsonify({"ok": False, "error": str(e)}), 500

    data = request.get_json(force=True, silent=True) or {}
    try:
        lon = float(data["lon"])
        lat = float(data["lat"])
    except (KeyError, TypeError, ValueError):
        return jsonify({"ok": False, "error": "Missing or invalid lon, lat"}), 400
    job_dir_str = (data.get("job_dir") or "").strip().replace("\\", "/")
    if not job_dir_str:
        return jsonify({"ok": False, "error": "Missing job_dir"}), 400

    tif_path = (SCRIPT_DIR / job_dir_str / "feature_stack.tif").resolve()
    try:
        tif_path.relative_to(SCRIPT_DIR)
    except ValueError:
        return jsonify({"ok": False, "error": "Invalid job_dir path"}), 403
    if not tif_path.is_file():
        return jsonify({"ok": False, "error": f"feature_stack.tif not found under {job_dir_str}"}), 400

    model_path = OUTPUTS_DIR / "random_forest_model.joblib"
    cols_path = OUTPUTS_DIR / "feature_columns.json"
    if not model_path.is_file() or not cols_path.is_file():
        return jsonify({"ok": False, "error": "Train the model first."}), 400

    try:
        base = sample_geotiff_bands(tif_path, lon, lat, RASTER_BAND_NAMES)
        bundle = load_model_bundle(model_path)
        feature_cols = load_feature_cols(cols_path)
        X, _ = build_features_for_model(base, feature_cols, bundle)
        scaler = bundle.get("scaler")
        if scaler is not None:
            X = scaler.transform(X)
        p_camp, contributions = compute_tree_shap(bundle["model"], X, feature_cols)
        return jsonify({"ok": True, "p_camp": p_camp, "contributions": contributions, "lon": lon, "lat": lat})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


def _safe_file_under_script(rel: str) -> Optional[Path]:
    """Return resolved Path if rel points to a file under SCRIPT_DIR, else None."""
    if not rel or ".." in rel.replace("\\", "/"):
        return None
    rel = rel.replace("\\", "/").lstrip("/")
    p = (SCRIPT_DIR / rel).resolve()
    try:
        p.relative_to(SCRIPT_DIR)
    except ValueError:
        return None
    return p if p.is_file() else None


@app.route("/raster_preview/p_camp_bounds")
def raster_preview_pcamp_bounds():
    """WGS84 bounds [[south, west], [north, east]] for Leaflet imageOverlay."""
    path = request.args.get("path", "").strip()
    p = _safe_file_under_script(path)
    if p is None or p.suffix.lower() != ".tif":
        return jsonify({"ok": False, "error": "Invalid or missing path"}), 400
    try:
        import rasterio
        from rasterio.warp import transform_bounds
    except ImportError as e:
        return jsonify({"ok": False, "error": str(e)}), 500

    try:
        with rasterio.open(p) as src:
            b = src.bounds
            crs = src.crs
            if crs is None:
                west, south, east, north = b.left, b.bottom, b.right, b.top
            else:
                west, south, east, north = transform_bounds(crs, "EPSG:4326", b.left, b.bottom, b.right, b.top)
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

    return jsonify(
        {
            "ok": True,
            "bounds": [[south, west], [north, east]],
        }
    )


@app.route("/raster_preview/p_camp.png")
def raster_preview_pcamp_png():
    """RGBA PNG preview of band 1 (same colormap as the old GeoRasterLayer). Downsampled for speed."""
    path = request.args.get("path", "").strip()
    p = _safe_file_under_script(path)
    if p is None or p.suffix.lower() != ".tif":
        return "Invalid or missing path", 400
    try:
        import numpy as np
        import rasterio
        from rasterio.enums import Resampling
        from PIL import Image
    except ImportError as e:
        return str(e), 500

    max_dim = 2048
    try:
        with rasterio.open(p) as src:
            h, w = src.height, src.width
            scale = min(1.0, max_dim / max(h, w))
            out_h = max(1, int(round(h * scale)))
            out_w = max(1, int(round(w * scale)))
            data = src.read(1, out_shape=(out_h, out_w), resampling=Resampling.bilinear).astype(np.float32)
            nodata = src.nodata
        if nodata is not None:
            data = np.where(data == nodata, np.nan, data)
        valid = np.isfinite(data)
        t = np.clip(data, 0.0, 1.0)
        r = (40 + 215 * t).astype(np.uint8)
        g = (80 + 80 * (1.0 - t)).astype(np.uint8)
        b = (200 * (1.0 - t)).astype(np.uint8)
        alpha = (valid.astype(np.uint8) * 255)
        rgba = np.stack([r, g, b, alpha], axis=-1)
        buf = BytesIO()
        Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
        buf.seek(0)
    except Exception as e:
        return str(e), 500

    return send_file(buf, mimetype="image/png")


@app.route("/download")
def download():
    """Serve a file from the repo or python app subtree."""
    path = request.args.get("path", "")
    if not path:
        return "Missing path", 400
    p_script = (SCRIPT_DIR / path).resolve()
    p_root = (PROJECT_ROOT / path).resolve()
    p = None
    for candidate in (p_script, p_root):
        try:
            candidate.relative_to(PROJECT_ROOT)
        except ValueError:
            continue
        if candidate.is_file():
            p = candidate
            break
    if p is None:
        return "Not found", 404
    if not p.is_file():
        return "Not found", 404
    return send_from_directory(p.parent, p.name, as_attachment=True)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
