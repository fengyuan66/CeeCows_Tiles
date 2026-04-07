"""
STEP 2: Train camp-likeness model
==================================
Loads the CSV exported by Step 1 (GEE), cleans nulls/sentinels,
trains a Random Forest model, prints feature importances,
and saves the model artifact + feature-column list.

Usage:
    python 02_train_model.py                         # default: look for CSV in ../data/
    python 02_train_model.py --csv path/to/file.csv  # explicit path
"""

import argparse
import json
import pathlib
import sys
import textwrap

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
LABEL_COL = "label"
NO_DATA_SENTINELS = {-9999, -9999.0}
# Distance columns that may use 99999 as "far" sentinel; clamp to max meaningful (m)
DISTANCE_SENTINEL = 99999
DISTANCE_SENTINEL_MAX_M = 7500
DISTANCE_COLS = ["dist_perm_water_m", "dist_seasonal_water_m"]

# Feature columns (must match Step 1 export, excluding debug_* and label)
# Combo features are computed in add_combo_features() from base columns
FEATURE_COLS = [
    # 150 m primary optical
    "ndvi_med", "ndre_med", "savi_med", "ndvi_p10", "low_ndvi_frac",
    "ndmi_med", "ndwi_med", "mndwi_med", "wetness_freq",
    "bsi_med", "nbr2_med",
    # 75 m core
    "ndvi_med_75", "bsi_med_75", "nbr2_med_75",
    # 40 m tight core
    "nbr2_med_40", "bsi_med_40",
    # 300 m NDVI
    "ndvi_med_300",
    # Contrast features
    "ndvi_300_minus_150", "ndvi_150_minus_75",
    "bsi_75_minus_150", "bsi_75_minus_40", "bsi_150_minus_40",
    "nbr2_75_minus_40", "nbr2_150_minus_75", "nbr2_150_minus_40",
    # SAR 150 m
    "s1_vv_med_150m", "s1_vh_med_150m", "s1_vv_vh_ratio_150m",
    # SAR 40 m
    "s1_vv_med_40m", "s1_vh_med_40m", "s1_vv_vh_ratio_40m",
    # Water (dist_perm_water_m excluded from training; kept in GEE export only)
    "dist_seasonal_water_m", "water_persist",
    # DEM
    "elev_mean", "slope_mean", "tpi_mean", "roughness_mean",
    # Land cover
    "lc_mode", "lc_grass_frac", "lc_wetland_frac",
    "lc_cropland_frac", "lc_tree_frac",
    # Combo features (derived in add_combo_features)
    "bare_flat", "open_wet", "grass_open",
    "bare_near_water", "veg_near_water", "flat_near_water",
]

OUT_DIR = pathlib.Path(__file__).resolve().parent / "outputs"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def find_csv(explicit_path: str | None) -> pathlib.Path:
    """Resolve the training CSV path."""
    if explicit_path:
        p = pathlib.Path(explicit_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"CSV not found: {p}")

    # Search common locations
    base = pathlib.Path(__file__).resolve().parent.parent
    candidates = [
        base / "data" / "camp_training_footprints.csv",
        base / "camp_training_footprints.csv",
        base / "python" / "camp_training_footprints.csv",
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(
        "Could not find camp_training_footprints.csv.  "
        "Pass --csv <path> or place the file in data/ or the project root."
    )


def _parse_geo_to_lonlat(df: pd.DataFrame) -> None:
    """If .geo column exists and lon/lat are missing, parse geometry into lon, lat columns; then drop .geo."""
    if ".geo" not in df.columns:
        return
    has_lon = "lon" in df.columns or "longitude" in df.columns
    has_lat = "lat" in df.columns or "latitude" in df.columns
    if has_lon and has_lat:
        df.drop(columns=[".geo"], inplace=True)
        return
    lons, lats = [], []
    for _, row in df.iterrows():
        val = row[".geo"]
        if pd.isna(val):
            lons.append(np.nan)
            lats.append(np.nan)
            continue
        try:
            if isinstance(val, str):
                import json
                geom = json.loads(val) if val.strip().startswith("{") else None
            else:
                geom = val
            if geom and "coordinates" in geom:
                coords = geom["coordinates"]
                if isinstance(coords[0], (int, float)):
                    lons.append(float(coords[0]))
                    lats.append(float(coords[1]))
                elif coords and isinstance(coords[0], (list, tuple)):
                    first = coords[0][0] if isinstance(coords[0][0], (list, tuple)) else coords[0]
                    lons.append(float(first[0]))
                    lats.append(float(first[1]))
                else:
                    lons.append(np.nan)
                    lats.append(np.nan)
            else:
                lons.append(np.nan)
                lats.append(np.nan)
        except Exception:
            lons.append(np.nan)
            lats.append(np.nan)
    if not has_lon:
        df["lon"] = lons
    if not has_lat:
        df["lat"] = lats
    df.drop(columns=[".geo"], inplace=True)
    print("  Parsed .geo into lon, lat columns")


def load_and_clean(csv_path: pathlib.Path) -> pd.DataFrame:
    """Load CSV, drop debug columns, parse .geo to lon/lat, replace sentinels with NaN."""
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} rows, {len(df.columns)} columns from {csv_path.name}")

    debug_cols = [c for c in df.columns if c.startswith("debug_") or c.startswith("system:")]
    if debug_cols:
        df.drop(columns=debug_cols, inplace=True)
        print(f"  Dropped {len(debug_cols)} debug/system columns")

    _parse_geo_to_lonlat(df)

    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].replace(list(NO_DATA_SENTINELS), np.nan)

    for col in DISTANCE_COLS:
        if col not in df.columns:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].replace(
                [DISTANCE_SENTINEL, float(DISTANCE_SENTINEL)],
                DISTANCE_SENTINEL_MAX_M,
            )

    return df


COMBO_FEATURE_NAMES = [
    "bare_flat", "open_wet", "grass_open",
    "bare_near_water", "veg_near_water", "flat_near_water",
]
COMBO_CLIP_LOW, COMBO_CLIP_HIGH = -5.0, 5.0


def add_combo_features(df: pd.DataFrame) -> None:
    """Add combination features from base columns. Only adds if required columns exist."""
    d = df
    if "bsi_med" in d.columns and "slope_mean" in d.columns:
        df["bare_flat"] = d["bsi_med"] * (1 / (d["slope_mean"] + 1))
    if "low_ndvi_frac" in d.columns and "water_persist" in d.columns:
        df["open_wet"] = d["low_ndvi_frac"] * d["water_persist"]
    if "lc_grass_frac" in d.columns and "low_ndvi_frac" in d.columns:
        df["grass_open"] = d["lc_grass_frac"] * d["low_ndvi_frac"]
    # Water-proximity combos now use dist_seasonal_water_m (dist_perm excluded from training)
    if "bsi_med" in d.columns and "dist_seasonal_water_m" in d.columns:
        df["bare_near_water"] = d["bsi_med"] / (d["dist_seasonal_water_m"] + 1)
    if "ndvi_med" in d.columns and "dist_seasonal_water_m" in d.columns:
        df["veg_near_water"] = d["ndvi_med"] / (d["dist_seasonal_water_m"] + 1)
    if "slope_mean" in d.columns and "dist_seasonal_water_m" in d.columns:
        df["flat_near_water"] = (1 / (d["slope_mean"] + 1)) * (1 / (d["dist_seasonal_water_m"] + 1))
    for col in COMBO_FEATURE_NAMES:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].clip(lower=COMBO_CLIP_LOW, upper=COMBO_CLIP_HIGH)


def spatial_cluster_split(
    df: pd.DataFrame,
    n_clusters: int = 5,
    test_fraction: float = 0.25,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Spatially separated train/test split using K-Means on coordinates.
    Expects lon/lat (or longitude/latitude) from .geo parsing or CSV. Falls back to stratified split.
    """
    lon_col = None
    for c in ("lon", "longitude", "long"):
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c]):
            lon_col = c
            break
    lat_col = None
    for c in ("lat", "latitude"):
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c]):
            lat_col = c
            break

    if lon_col is None or lat_col is None:
        print("  No coordinate columns (lon/lat) found - using stratified random split instead")
        from sklearn.model_selection import train_test_split
        return train_test_split(
            df, test_size=test_fraction, stratify=df[LABEL_COL],
            random_state=random_state,
        )

    from sklearn.cluster import KMeans

    coords = df[[lon_col, lat_col]].astype(float).values
    valid = ~(np.isnan(coords).any(axis=1))
    if valid.sum() < n_clusters * 2:
        print("  Too few valid coordinates - using stratified random split instead")
        from sklearn.model_selection import train_test_split
        return train_test_split(
            df, test_size=test_fraction, stratify=df[LABEL_COL],
            random_state=random_state,
        )
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    df = df.copy()
    df["_cluster"] = -1
    df.loc[valid, "_cluster"] = km.fit_predict(coords[valid])
    if (df["_cluster"] == -1).all():
        from sklearn.model_selection import train_test_split
        return train_test_split(
            df.drop(columns=["_cluster"]), test_size=test_fraction, stratify=df[LABEL_COL],
            random_state=random_state,
        )
    n_test_clusters = max(1, round(n_clusters * test_fraction))
    rng = np.random.RandomState(random_state)
    test_clusters = set(rng.choice(n_clusters, n_test_clusters, replace=False))
    mask = df["_cluster"].isin(test_clusters) & (df["_cluster"] >= 0)
    train_df = df[~mask].drop(columns=["_cluster"])
    test_df = df[mask].drop(columns=["_cluster"])
    print(f"  Spatial split: {len(train_df)} train, {len(test_df)} test "
          f"(clusters {sorted(test_clusters)} held out)")
    return train_df, test_df


def expand_lc_mode_categorical(df: pd.DataFrame, feature_list: list[str]) -> tuple[pd.DataFrame, list[str], dict | None]:
    """
    If lc_mode is in feature_list, one-hot encode it (categorical, not ordinal). Returns
    (df with lc_mode replaced by dummy columns), (updated feature list), (lc_mode_onehot_spec for joblib or None).
    GEE mode() reducers can introduce floating-point noise (e.g. 29.999999, 30.000001);
    round to nearest integer first so all variants of "30" collapse into a single column.
    """
    if "lc_mode" not in feature_list or "lc_mode" not in df.columns:
        return df, feature_list, None
    df = df.copy()
    df["lc_mode"] = df["lc_mode"].round().astype("Int64")
    dummies = pd.get_dummies(df["lc_mode"], prefix="lc_mode", dtype=float)
    categories = dummies.columns.tolist()
    df = df.drop(columns=["lc_mode"]).join(dummies)
    new_cols = [c for c in feature_list if c != "lc_mode"] + categories
    spec = {"columns": categories, "prefix": "lc_mode"}
    return df, new_cols, spec


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(
    csv_path_str: str | None = None,
    threshold_mode: str = "auto",
    threshold_value: float = 0.5,
    test_csv_str: str | None = None,
):
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = find_csv(csv_path_str)
    df = load_and_clean(csv_path)
    add_combo_features(df)

    available = [c for c in FEATURE_COLS if c in df.columns]
    missing = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        print(f"  WARNING: missing feature columns (will skip): {missing}")
    if LABEL_COL not in df.columns:
        sys.exit(f"ERROR: label column '{LABEL_COL}' not found in CSV")

    df, available, lc_mode_spec = expand_lc_mode_categorical(df, available)
    # Keep lon/lat alongside label + features so spatial_cluster_split can use them.
    # They are NOT in `available` so they will never appear in X_train / X_test.
    coord_cols = [c for c in ("lon", "lat", "longitude", "latitude") if c in df.columns]
    keep_cols = [LABEL_COL] + coord_cols + [c for c in available if c in df.columns]
    df = df[keep_cols].copy()
    available = [c for c in available if c in df.columns]

    nan_counts = df[available].isna().sum()
    nan_any = nan_counts[nan_counts > 0]
    if len(nan_any):
        print(f"\n  NaN counts per feature (after sentinel removal):")
        for col, cnt in nan_any.items():
            print(f"    {col}: {cnt}/{len(df)}")

    rows_before = len(df)
    df.dropna(subset=available, inplace=True)
    print(f"\n  Rows after dropping NaN: {len(df)} (dropped {rows_before - len(df)})")

    if len(df) < 10:
        sys.exit("ERROR: too few rows after cleaning - check the CSV")

    label_counts = df[LABEL_COL].value_counts()
    print(f"  Label distribution: {dict(label_counts)}")

    # ---- Train / Test split ----
    if test_csv_str:
        test_path = pathlib.Path(test_csv_str)
        if not test_path.is_file():
            sys.exit(f"ERROR: test CSV not found: {test_path}")
        print(f"\n--- External test set: {test_path.name} ---")
        test_df_raw = load_and_clean(test_path)
        add_combo_features(test_df_raw)

        # Apply lc_mode one-hot using the same spec built from training data.
        # Do NOT call expand_lc_mode_categorical again (available already has dummy cols,
        # not lc_mode, so the function would be a no-op and leave lc_mode_XX as NaN).
        if lc_mode_spec is not None and "lc_mode" in test_df_raw.columns:
            # Round to collapse GEE floating-point noise before matching against spec categories
            lc_rounded = test_df_raw["lc_mode"].round().astype("Int64")
            prefix = lc_mode_spec.get("prefix", "lc_mode")
            for col in lc_mode_spec.get("columns", []):
                if col in test_df_raw.columns:
                    continue
                suffix = col.replace(prefix + "_", "")
                try:
                    cat = int(round(float(suffix)))
                except ValueError:
                    cat = suffix
                test_df_raw[col] = (lc_rounded == cat).astype(np.float64)
            test_df_raw.drop(columns=["lc_mode"], inplace=True, errors="ignore")

        # Align to the exact same feature columns as training; fill genuinely missing with NaN
        for col in available:
            if col not in test_df_raw.columns:
                test_df_raw[col] = np.nan

        test_df = test_df_raw[[LABEL_COL] + [c for c in available if c in test_df_raw.columns]].copy()
        rows_before_test = len(test_df)
        test_df.dropna(subset=[c for c in available if c in test_df.columns], inplace=True)
        print(f"  External test rows after cleaning: {len(test_df)} (dropped {rows_before_test - len(test_df)})")
        if len(test_df) == 0:
            sys.exit("ERROR: external test CSV has 0 rows after cleaning — check column names match training CSV")
        print(f"  Label distribution: {dict(test_df[LABEL_COL].value_counts())}")
        # Train on ALL training data
        train_df = df
        print(f"  Training on full dataset ({len(train_df)} rows) — no internal split")
    else:
        print("\n--- Train / Test Split ---")
        train_df, test_df = spatial_cluster_split(df)

    X_train = train_df[available].values.astype(np.float64)
    y_train = train_df[LABEL_COL].values
    X_test = test_df[available].values.astype(np.float64)
    y_test = test_df[LABEL_COL].values

    minority_size = int(min(label_counts.min(), (y_train == 0).sum(), (y_train == 1).sum()))
    n_splits = min(5, max(2, minority_size // 2))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    model = RandomForestClassifier(
        n_estimators=500,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    cv_auc = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc")
    model.fit(X_train, y_train)

    print("\n--- Random Forest ---")
    print(f"  CV AUC (train): {cv_auc.mean():.3f} +/- {cv_auc.std():.3f}")

    # Train-optimized threshold on train set (max F1 over PR curve)
    prec_tr, rec_tr, thresh_tr = precision_recall_curve(
        y_train, model.predict_proba(X_train)[:, 1], pos_label=1
    )
    f1_scores = 2 * prec_tr * rec_tr / (prec_tr + rec_tr + 1e-12)
    best_idx = np.nanargmax(f1_scores[:-1]) if thresh_tr.size else None
    opt_threshold = (
        float(thresh_tr[best_idx])
        if best_idx is not None and 0 < float(thresh_tr[best_idx]) < 1
        else 0.5
    )

    # Choose threshold used for all reported metrics
    mode = (threshold_mode or "auto").lower()
    if mode == "constant":
        try:
            t = float(threshold_value)
        except (TypeError, ValueError):
            t = 0.5
        if not (0 < t < 1):
            t = 0.5
        threshold = t
        print(f"  Threshold (constant from args): {threshold:.3f}")
        print(f"  Train-optimized threshold (max F1, for reference): {opt_threshold:.3f}")
    else:
        mode = "auto"
        threshold = opt_threshold
        print(f"  Threshold (tuned on train, max F1): {threshold:.3f}")

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    print(f"  Test accuracy:  {accuracy_score(y_test, y_pred):.3f}")
    try:
        print(f"  Test AUC:       {roc_auc_score(y_test, y_prob):.3f}")
    except ValueError:
        print("  Test AUC:       N/A (only one class in test set)")
    print(f"\n{classification_report(y_test, y_pred, target_names=['non-camp','camp'])}")

    test_auc_val = None
    try:
        test_auc_val = float(roc_auc_score(y_test, y_prob))
    except ValueError:
        pass
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
    f1_binary = float(f1_score(y_test, y_pred, average="binary", pos_label=1))
    prec_camp = precision_score(y_test, y_pred, zero_division=0, pos_label=1)
    rec_camp = recall_score(y_test, y_pred, zero_division=0, pos_label=1)
    prec_non = precision_score(y_test, y_pred, zero_division=0, pos_label=0)
    rec_non = recall_score(y_test, y_pred, zero_division=0, pos_label=0)
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else None
    balanced_acc = float(balanced_accuracy_score(y_test, y_pred))
    prec, rec, thresh = precision_recall_curve(y_test, y_prob, pos_label=1)
    thresh = list(thresh) + [None]
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "test_auc": test_auc_val,
        "cv_auc_mean": float(cv_auc.mean()),
        "cv_auc_std": float(cv_auc.std()),
        "threshold": threshold,
        "threshold_mode": mode,
        "opt_threshold": opt_threshold,
        "external_test": bool(test_csv_str),
        "test_set_source": pathlib.Path(test_csv_str).name if test_csv_str else "internal_split",
        "f1_camp": f1_binary,
        "f1_non_camp": float(f1_score(y_test, y_pred, average="binary", pos_label=0)),
        "precision_camp": float(prec_camp),
        "recall_camp": float(rec_camp),
        "precision_non_camp": float(prec_non),
        "recall_non_camp": float(rec_non),
        "specificity": specificity,
        "balanced_accuracy": balanced_acc,
        "support_camp": int((y_test == 1).sum()),
        "support_non_camp": int((y_test == 0).sum()),
        "confusion_matrix": cm.tolist(),
        "pr_curve": {
            "precision": [float(x) for x in prec],
            "recall": [float(x) for x in rec],
            "thresholds": [float(x) if x is not None else None for x in thresh],
        },
    }
    metrics_path = OUT_DIR / "train_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"  Metrics saved to {metrics_path}")

    imp_df = pd.DataFrame({
        "feature": available,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)
    print("--- Random Forest Feature Importances ---")
    print(imp_df.to_string(index=False, float_format="{:.4f}".format))

    bundle = {
        "model": model,
        "threshold": threshold,
        "threshold_mode": mode,
        "opt_threshold": opt_threshold,
    }
    if lc_mode_spec is not None:
        bundle["lc_mode_onehot_spec"] = lc_mode_spec
    model_path = OUT_DIR / "random_forest_model.joblib"
    joblib.dump(bundle, model_path)
    print(f"\n  Model saved to {model_path}")

    cols_path = OUT_DIR / "feature_columns.json"
    cols_path.write_text(json.dumps(available, indent=2))
    print(f"  Feature columns saved to {cols_path}")

    imp_path = OUT_DIR / "feature_importances.csv"
    imp_df.to_csv(imp_path, index=False)
    print(f"  Feature importances saved to {imp_path}")

    print("\n[OK] Step 2 complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Step 2: Train camp-likeness model")
    parser.add_argument("--csv", type=str, default=None, help="Path to training CSV from Step 1")
    parser.add_argument(
        "--threshold_mode",
        type=str,
        choices=["auto", "constant"],
        default="auto",
        help="How to choose the decision threshold for evaluation: "
             "'auto' = optimize F1 on train (default), "
             "'constant' = use --threshold_value.",
    )
    parser.add_argument(
        "--threshold_value",
        type=float,
        default=0.5,
        help="Constant threshold to use when --threshold_mode=constant (0–1).",
    )
    parser.add_argument(
        "--test_csv",
        type=str,
        default=None,
        help="Optional external test CSV (same columns as training CSV). "
             "When provided, the model is trained on ALL training rows and evaluated on this file.",
    )
    args = parser.parse_args()
    main(
        args.csv,
        threshold_mode=args.threshold_mode,
        threshold_value=args.threshold_value,
        test_csv_str=args.test_csv,
    )
