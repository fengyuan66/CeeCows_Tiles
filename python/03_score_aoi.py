"""
STEP 3 – Python: Score AOI grid
================================
Loads the CSV exported by the GEE scan-AOI script (03_scan_aoi.js),
applies the trained logistic-regression model from Step 2, and outputs:
  • Full scored CSV
  • Scored GeoJSON
  • Top-candidates subset (top X%, default 10%) ranked by probability
  • Camp zones: DBSCAN clusters + buffered polygons (for follow-up dense scans)

Usage:
    python 03_score_aoi.py --in_csv scan.csv
    python 03_score_aoi.py --in_csv scan.csv --top_pct 15 --out_dir results
"""

import argparse
import json
import pathlib
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
DEFAULT_MODEL = SCRIPT_DIR / "outputs" / "random_forest_model.joblib"
DEFAULT_COLS  = SCRIPT_DIR / "outputs" / "feature_columns.json"
DEFAULT_OUT   = SCRIPT_DIR / "outputs" / "scan_results"

NO_DATA_SENTINELS = {-9999, -9999.0}


# ---------------------------------------------------------------------------
# Cleaning (identical rules to Step 2)
# ---------------------------------------------------------------------------
def clean(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    # Drop debug / system / .geo columns
    drop = [c for c in df.columns if c.startswith("debug_") or c.startswith("system:")]
    if ".geo" in df.columns:
        drop.append(".geo")
    if drop:
        df = df.drop(columns=drop)

    for col in feature_cols:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].replace(list(NO_DATA_SENTINELS), np.nan)

    # Clamp 99999 water distances to 7500m (NOT missing)
    for c in ["dist_perm_water_m", "dist_seasonal_water_m"]:
        if c in df.columns:
            df[c] = df[c].replace(99999, 7500).replace(99999.0, 7500.0)

    return df


def add_combo_features(df: pd.DataFrame) -> None:
    """Add combination features from base columns (must match 02_train_model)."""
    d = df
    if "bsi_med" in d.columns and "slope_mean" in d.columns:
        df["bare_flat"] = d["bsi_med"] * (1 / (d["slope_mean"] + 1))
    if "low_ndvi_frac" in d.columns and "water_persist" in d.columns:
        df["open_wet"] = d["low_ndvi_frac"] * d["water_persist"]
    if "lc_grass_frac" in d.columns and "low_ndvi_frac" in d.columns:
        df["grass_open"] = d["lc_grass_frac"] * d["low_ndvi_frac"]
    # Water-proximity combos use dist_seasonal_water_m (dist_perm excluded from training)
    if "bsi_med" in d.columns and "dist_seasonal_water_m" in d.columns:
        df["bare_near_water"] = d["bsi_med"] / (d["dist_seasonal_water_m"] + 1)
    if "ndvi_med" in d.columns and "dist_seasonal_water_m" in d.columns:
        df["veg_near_water"] = d["ndvi_med"] / (d["dist_seasonal_water_m"] + 1)
    if "slope_mean" in d.columns and "dist_seasonal_water_m" in d.columns:
        df["flat_near_water"] = (1 / (d["slope_mean"] + 1)) * (1 / (d["dist_seasonal_water_m"] + 1))


# ---------------------------------------------------------------------------
# GeoJSON helper
# ---------------------------------------------------------------------------
def df_to_geojson(df: pd.DataFrame, properties: list[str]) -> dict:
    """Convert DataFrame with lon/lat to a GeoJSON FeatureCollection."""
    features = []
    for _, row in df.iterrows():
        props = {}
        for p in properties:
            v = row.get(p)
            if isinstance(v, (np.integer,)):
                v = int(v)
            elif isinstance(v, (np.floating,)):
                v = float(v)
            props[p] = v
        feat = {
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [float(row["lon"]), float(row["lat"])],
            },
            "properties": props,
        }
        features.append(feat)
    return {"type": "FeatureCollection", "features": features}


# ---------------------------------------------------------------------------
# Camp zones: DBSCAN + buffer polygons
# ---------------------------------------------------------------------------
def _utm_zone_from_lonlat(lon: float, lat: float) -> int:
    """UTM zone number (1–60) from longitude; hemisphere from lat."""
    return int((lon + 180) / 6) + 1


def _geo_interface_serializable(geom) -> dict:
    """Convert geometry __geo_interface__ to dict with native Python types for JSON."""
    d = geom.__geo_interface__
    def _convert(obj):
        if hasattr(obj, "item"):
            return float(obj) if hasattr(obj, "item") else obj
        if isinstance(obj, dict):
            return {k: _convert(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_convert(x) for x in obj]
        return obj
    return _convert(d)


def build_camp_zones(
    df_above: pd.DataFrame,
    threshold: float,
    dbscan_eps_m: float = 500.0,
    dbscan_min_samples: int = 2,
    buffer_m: float = 500.0,
    isolated_min_p_camp: float = 0.85,
) -> list[dict]:
    """
    Cluster points with p_camp >= threshold using DBSCAN (spatial distance).
    Convert each cluster to a buffered polygon (merge overlapping buffers).
    Keep isolated (noise) points only if p_camp >= isolated_min_p_camp.
    Returns list of GeoJSON-like features: {"type":"Feature", "geometry": {...}, "properties": {...}}.
    """
    try:
        from shapely.geometry import Point
        from shapely.ops import unary_union, transform as shp_transform
        import pyproj
    except ImportError as e:
        print(f"  Camp zones skipped (install shapely and pyproj): {e}")
        return []

    if "lon" not in df_above.columns or "lat" not in df_above.columns or "p_camp" not in df_above.columns:
        return []
    if len(df_above) == 0:
        return []

    coords = df_above[["lat", "lon"]].values.astype(float)
    # Haversine expects [lat, lon] in radians; eps in radians (m -> km -> rad)
    eps_rad = (dbscan_eps_m / 1000.0) / 6371.0
    clustering = DBSCAN(eps=eps_rad, min_samples=dbscan_min_samples, algorithm="ball_tree", metric="haversine").fit(
        np.radians(coords)
    )
    labels = clustering.labels_
    df_above = df_above.copy()
    df_above["_cluster"] = labels

    # UTM for buffering: use centroid of all points
    lon_c, lat_c = float(df_above["lon"].mean()), float(df_above["lat"].mean())
    zone = _utm_zone_from_lonlat(lon_c, lat_c)
    epsg_utm = 32600 + zone if lat_c >= 0 else 32700 + zone
    crs_wgs84 = pyproj.CRS.from_epsg(4326)
    crs_utm = pyproj.CRS.from_epsg(epsg_utm)
    transformer_to_utm = pyproj.Transformer.from_crs(crs_wgs84, crs_utm, always_xy=True)
    transformer_to_wgs = pyproj.Transformer.from_crs(crs_utm, crs_wgs84, always_xy=True)

    features = []
    isolated_idx = 0

    for label in set(labels):
        mask = labels == label
        sub = df_above.loc[mask]
        n_pts = len(sub)
        p_max = float(sub["p_camp"].max())

        if label == -1:
            # Noise: keep only if p_camp >= isolated_min_p_camp
            for _, row in sub.iterrows():
                if row["p_camp"] < isolated_min_p_camp:
                    continue
                lon, lat = float(row["lon"]), float(row["lat"])
                x_utm, y_utm = transformer_to_utm.transform(lon, lat)
                pt = Point(x_utm, y_utm)
                buffered = pt.buffer(buffer_m)
                buffered_wgs = shp_transform(transformer_to_wgs.transform, buffered)
                features.append({
                    "type": "Feature",
                    "geometry": _geo_interface_serializable(buffered_wgs),
                    "properties": {"zone_id": f"isolated_{isolated_idx}", "n_points": 1, "p_camp_max": round(float(row["p_camp"]), 4), "type": "isolated"},
                })
                isolated_idx += 1
            continue

        # Cluster: buffer each point, union
        geoms_utm = []
        for _, row in sub.iterrows():
            lon, lat = float(row["lon"]), float(row["lat"])
            x_utm, y_utm = transformer_to_utm.transform(lon, lat)
            geoms_utm.append(Point(x_utm, y_utm).buffer(buffer_m))
        merged = unary_union(geoms_utm)
        if merged.is_empty:
            continue
        # Convert back to WGS84 for GeoJSON
        merged_wgs = shp_transform(transformer_to_wgs.transform, merged)
        # Simplify to reduce vertex count if huge
        if merged_wgs.geom_type == "MultiPolygon" and len(merged_wgs.geoms) == 1:
            merged_wgs = merged_wgs.geoms[0]
        features.append({
            "type": "Feature",
            "geometry": _geo_interface_serializable(merged_wgs),
            "properties": {"zone_id": f"cluster_{label}", "n_points": n_pts, "p_camp_max": round(p_max, 4), "type": "cluster"},
        })

    return features


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Step 3: Score AOI grid with trained model")
    parser.add_argument("--in_csv",  type=str, required=True, help="Path to GEE-exported scan CSV")
    parser.add_argument("--model",   type=str, default=str(DEFAULT_MODEL), help="Path to model bundle (e.g. random_forest_model.joblib)")
    parser.add_argument("--columns", type=str, default=str(DEFAULT_COLS),  help="Path to feature_columns.json")
    parser.add_argument("--top_pct", type=float, default=10.0, help="Top percent to include in candidates (default 10)")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Cutoff for predicted camp and for top_candidates "
             "(default: use model's trained threshold, or 0.53 if missing)",
    )
    parser.add_argument("--out_dir", type=str, default=str(DEFAULT_OUT), help="Output directory")
    parser.add_argument("--dbscan_eps_m", type=float, default=500.0, help="DBSCAN max distance (m) for same cluster (default 500)")
    parser.add_argument("--dbscan_min_samples", type=int, default=2, help="DBSCAN min points to form a cluster (default 2)")
    parser.add_argument("--zone_buffer_m", type=float, default=500.0, help="Buffer radius (m) around points to form zone polygons (default 500)")
    parser.add_argument("--isolated_min_p_camp", type=float, default=0.85, help="Keep isolated points only if p_camp >= this (default 0.85)")
    args = parser.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- Load model + feature columns ----
    print("Loading model ...")
    bundle = joblib.load(args.model)
    model = bundle["model"]
    scaler = bundle.get("scaler")  # present for legacy logistic pipeline, absent for Random Forest
    model_threshold = bundle.get("threshold")
    if args.threshold is not None:
        threshold = float(args.threshold)
    elif model_threshold is not None:
        threshold = float(model_threshold)
    else:
        threshold = 0.53

    feature_cols = json.loads(pathlib.Path(args.columns).read_text())
    print(f"  {len(feature_cols)} feature columns expected")

    # ---- Load CSV ----
    df = pd.read_csv(args.in_csv)
    print(f"Loaded {len(df)} grid points from {args.in_csv}")

    # ---- Clean ----
    df = clean(df, feature_cols)
    add_combo_features(df)

    # ---- Expand lc_mode to one-hot if model was trained with categorical lc_mode ----
    lc_spec = bundle.get("lc_mode_onehot_spec")
    if lc_spec is not None and "lc_mode" in df.columns:
        # Round first to collapse GEE floating-point noise (e.g. 29.9999 → 30)
        lc_rounded = df["lc_mode"].round().astype("Int64")
        prefix = lc_spec.get("prefix", "lc_mode")
        for col in lc_spec.get("columns", []):
            if col in df.columns:
                continue
            suffix = col.replace(prefix + "_", "")
            try:
                cat = int(round(float(suffix)))
            except ValueError:
                cat = suffix
            df[col] = (lc_rounded == cat).astype(np.float64)
        if "lc_mode" in df.columns and "lc_mode" not in feature_cols:
            df.drop(columns=["lc_mode"], inplace=True)

    # ---- Validate columns ----
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        sys.exit(
            f"ERROR: {len(missing)} required feature column(s) missing from CSV:\n"
            f"  {missing}\n"
            "The GEE scan must export all columns listed in feature_columns.json."
        )

    # ---- Handle NaN ----
    X_raw = df[feature_cols].copy()
    nan_mask = X_raw.isna().any(axis=1)
    n_nan = nan_mask.sum()
    if n_nan:
        print(f"  {n_nan}/{len(df)} rows have NaN in features - will score as NaN")

    # Fill NaN temporarily for prediction (will be NaN-ed back after scoring)
    X_filled = X_raw.fillna(0).values
    if scaler is not None:
        X_pred = scaler.transform(X_filled)
    else:
        X_pred = X_filled

    # ---- Score ----
    probs = model.predict_proba(X_pred)[:, 1]
    probs[nan_mask.values] = np.nan  # restore NaN for incomplete rows

    df["p_camp"] = probs
    df["predicted_label"] = (probs >= threshold).astype(int)
    df.loc[nan_mask, "predicted_label"] = -1  # flag incomplete

    print(f"\n--- Score Summary ---")
    valid = df[df["p_camp"].notna()]
    print(f"  Scored rows:       {len(valid)}")
    print(f"  p_camp min/max:    {valid['p_camp'].min():.4f} / {valid['p_camp'].max():.4f}")
    print(f"  Predicted camp:    {(valid['predicted_label'] == 1).sum()}")
    print(f"  Predicted non-camp:{(valid['predicted_label'] == 0).sum()}")
    if n_nan:
        print(f"  Incomplete (NaN):  {n_nan}")

    # ---- Output: full scored CSV ----
    csv_path = out_dir / "scored_grid.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n  Full scored CSV   -> {csv_path}")

    # ---- Output: scored GeoJSON ----
    props = ["grid_id", "p_camp", "predicted_label"] + feature_cols
    props = [p for p in props if p in df.columns]
    geojson = df_to_geojson(df, props)
    geojson_path = out_dir / "scored_grid.geojson"
    geojson_path.write_text(json.dumps(geojson))
    print(f"  Scored GeoJSON    -> {geojson_path}")

    # ---- Output: top candidates (only rows with p_camp >= threshold) ----
    above_threshold = valid[valid["p_camp"] >= threshold]
    if len(above_threshold) == 0:
        top_df = df.head(0)
        print(f"  No rows with p_camp >= {threshold} - writing empty top_candidates")
    else:
        top_n = int(len(above_threshold) * args.top_pct / 100)
        if top_n == 0:
            top_df = df.head(0)
            print(f"  top_pct of above-threshold rows rounds to 0 - writing empty top_candidates")
        else:
            top_df = above_threshold.nlargest(top_n, "p_camp")
    top_csv = out_dir / "top_candidates.csv"
    top_df.to_csv(top_csv, index=False)
    print(f"  Top {args.top_pct}% CSV      -> {top_csv}  ({len(top_df)} rows)")

    top_geojson = df_to_geojson(top_df, props)
    top_geojson_path = out_dir / "top_candidates.geojson"
    top_geojson_path.write_text(json.dumps(top_geojson))
    print(f"  Top {args.top_pct}% GeoJSON  -> {top_geojson_path}")

    # ---- Camp zones: DBSCAN cluster + buffer -> polygons (for follow-up dense scans) ----
    above_threshold = valid[valid["p_camp"] >= threshold]
    if len(above_threshold) > 0:
        zone_features = build_camp_zones(
            above_threshold,
            threshold=threshold,
            dbscan_eps_m=args.dbscan_eps_m,
            dbscan_min_samples=args.dbscan_min_samples,
            buffer_m=args.zone_buffer_m,
            isolated_min_p_camp=args.isolated_min_p_camp,
        )
        zones_geojson = {"type": "FeatureCollection", "features": zone_features}
        zones_path = out_dir / "camp_zones.geojson"
        zones_path.write_text(json.dumps(zones_geojson))
        print(f"  Camp zones        -> {zones_path}  ({len(zone_features)} zone(s))")
    else:
        zones_path = out_dir / "camp_zones.geojson"
        zones_path.write_text(json.dumps({"type": "FeatureCollection", "features": []}))
        print(f"  Camp zones        -> {zones_path}  (0 zones, no points above threshold)")

    print("\n[OK] Step 3 complete.")


if __name__ == "__main__":
    main()
