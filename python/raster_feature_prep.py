"""
Shared preparation of model inputs from raw focal-stack band dicts (CSV row or raster pixel).
Matches 03_score_aoi.py / 02_train_model.add_combo_features.
"""
from __future__ import annotations

import json
import pathlib
from typing import Any

import joblib
import numpy as np

NO_DATA_SENTINELS = {-9999, -9999.0}
DISTANCE_SENTINEL = 99999
DISTANCE_SENTINEL_MAX_M = 7500
COMBO_CLIP_LOW, COMBO_CLIP_HIGH = -5.0, 5.0


def apply_sentinels_scalar(d: dict[str, float]) -> None:
    for col in list(d.keys()):
        v = d[col]
        if v is None:
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if fv in NO_DATA_SENTINELS or np.isclose(fv, -9999.0):
            d[col] = float("nan")
    for col in ("dist_perm_water_m", "dist_seasonal_water_m"):
        if col not in d:
            continue
        v = d[col]
        if v is None:
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if np.isclose(fv, float(DISTANCE_SENTINEL)):
            d[col] = float(DISTANCE_SENTINEL_MAX_M)


def add_combo_features_scalar(d: dict[str, float]) -> None:
    if "bsi_med" in d and "slope_mean" in d:
        d["bare_flat"] = d["bsi_med"] * (1.0 / (d["slope_mean"] + 1.0))
    if "low_ndvi_frac" in d and "water_persist" in d:
        d["open_wet"] = d["low_ndvi_frac"] * d["water_persist"]
    if "lc_grass_frac" in d and "low_ndvi_frac" in d:
        d["grass_open"] = d["lc_grass_frac"] * d["low_ndvi_frac"]
    if "bsi_med" in d and "dist_seasonal_water_m" in d:
        d["bare_near_water"] = d["bsi_med"] / (d["dist_seasonal_water_m"] + 1.0)
    if "ndvi_med" in d and "dist_seasonal_water_m" in d:
        d["veg_near_water"] = d["ndvi_med"] / (d["dist_seasonal_water_m"] + 1.0)
    if "slope_mean" in d and "dist_seasonal_water_m" in d:
        d["flat_near_water"] = (1.0 / (d["slope_mean"] + 1.0)) * (1.0 / (d["dist_seasonal_water_m"] + 1.0))
    for k in ("bare_flat", "open_wet", "grass_open", "bare_near_water", "veg_near_water", "flat_near_water"):
        if k in d and d[k] is not None and np.isfinite(d[k]):
            d[k] = float(np.clip(d[k], COMBO_CLIP_LOW, COMBO_CLIP_HIGH))


def one_hot_lc_scalar(lc_val: float | None, lc_spec: dict | None) -> dict[str, float]:
    out: dict[str, float] = {}
    if lc_spec is None:
        return out
    cols = lc_spec.get("columns", [])
    prefix = lc_spec.get("prefix", "lc_mode")
    valid = lc_val is not None and np.isfinite(lc_val)
    lc_round = int(np.round(float(lc_val))) if valid else None
    for col in cols:
        suffix = col.replace(prefix + "_", "")
        try:
            cat = int(round(float(suffix)))
        except ValueError:
            cat = int(suffix)
        out[col] = 1.0 if valid and lc_round == cat else 0.0
    return out


def sample_geotiff_bands(
    tif_path: pathlib.Path,
    lon: float,
    lat: float,
    band_names_fallback: list[str],
) -> dict[str, float]:
    """Read one pixel; band names from GeoTIFF descriptions or fallback order."""
    import rasterio

    out: dict[str, float] = {}
    with rasterio.open(tif_path) as src:
        use_wgs84 = True
        if src.crs:
            try:
                use_wgs84 = src.crs.to_epsg() == 4326
            except Exception:
                use_wgs84 = "4326" in str(src.crs).upper() or "WGS" in str(src.crs).upper()
        if not use_wgs84:
            from rasterio.warp import transform as warp_transform

            xs, ys = warp_transform("EPSG:4326", src.crs, [lon], [lat])
            x, y = xs[0], ys[0]
        else:
            x, y = float(lon), float(lat)
        desc_tuple = src.descriptions
        desc = [
            (desc_tuple[i] if desc_tuple and i < len(desc_tuple) else None)
            for i in range(src.count)
        ]
        names: list[str] = []
        for i in range(src.count):
            dn = desc[i]
            if dn and str(dn).strip():
                names.append(str(dn).strip())
            elif i < len(band_names_fallback):
                names.append(band_names_fallback[i])
            else:
                names.append(f"band_{i+1}")
        for val in src.sample([(x, y)]):
            for i, v in enumerate(val):
                key = names[i] if i < len(names) else f"band_{i+1}"
                try:
                    fv = float(v)
                except (TypeError, ValueError):
                    fv = float("nan")
                out[key] = fv
            break
    return out


def load_model_bundle(model_path: pathlib.Path) -> dict:
    return joblib.load(model_path)


def load_feature_cols(columns_path: pathlib.Path) -> list[str]:
    return json.loads(columns_path.read_text())


# --- Chunk scoring (numpy) for score_raster.py --------------------------------
NO_DATA_SENTINELS_ARR = {-9999, -9999.0}


def apply_sentinels_arrays(d: dict[str, np.ndarray]) -> None:
    for col in list(d.keys()):
        a = d[col]
        if not np.issubdtype(a.dtype, np.floating):
            a = a.astype(np.float64)
            d[col] = a
        for s in NO_DATA_SENTINELS_ARR:
            a[np.isclose(a, float(s))] = np.nan
    for col in ("dist_perm_water_m", "dist_seasonal_water_m"):
        if col not in d:
            continue
        a = d[col]
        a[np.isclose(a, float(DISTANCE_SENTINEL))] = DISTANCE_SENTINEL_MAX_M


def add_combo_numpy(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    o: dict[str, np.ndarray] = {}
    if "bsi_med" in d and "slope_mean" in d:
        o["bare_flat"] = d["bsi_med"] * (1.0 / (d["slope_mean"] + 1.0))
    if "low_ndvi_frac" in d and "water_persist" in d:
        o["open_wet"] = d["low_ndvi_frac"] * d["water_persist"]
    if "lc_grass_frac" in d and "low_ndvi_frac" in d:
        o["grass_open"] = d["lc_grass_frac"] * d["low_ndvi_frac"]
    if "bsi_med" in d and "dist_seasonal_water_m" in d:
        o["bare_near_water"] = d["bsi_med"] / (d["dist_seasonal_water_m"] + 1.0)
    if "ndvi_med" in d and "dist_seasonal_water_m" in d:
        o["veg_near_water"] = d["ndvi_med"] / (d["dist_seasonal_water_m"] + 1.0)
    if "slope_mean" in d and "dist_seasonal_water_m" in d:
        o["flat_near_water"] = (1.0 / (d["slope_mean"] + 1.0)) * (1.0 / (d["dist_seasonal_water_m"] + 1.0))
    for k, v in o.items():
        o[k] = np.clip(v, COMBO_CLIP_LOW, COMBO_CLIP_HIGH)
    return o


def one_hot_lc_arrays(lc: np.ndarray, lc_spec: dict) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    cols = lc_spec.get("columns", [])
    prefix = lc_spec.get("prefix", "lc_mode")
    valid = np.isfinite(lc)
    # Only round finite pixels; NaN -> int64 cast warns and is undefined for comparisons
    lc_round = np.zeros_like(lc, dtype=np.int64)
    if np.any(valid):
        lc_round[valid] = np.round(lc[valid]).astype(np.int64)
    for col in cols:
        suffix = col.replace(prefix + "_", "")
        try:
            cat = int(round(float(suffix)))
        except ValueError:
            cat = int(suffix)
        out[col] = (valid & (lc_round == cat)).astype(np.float64)
    return out


def build_features_for_model(
    base: dict[str, Any],
    feature_cols: list[str],
    bundle: dict,
) -> tuple[np.ndarray, bool]:
    """
    Single-row feature matrix aligned with model (combos + lc one-hot).
    Missing / NaN filled with 0 to match /explain and score_raster.
    """
    d: dict[str, Any] = dict(base)
    for k in list(d.keys()):
        v = d[k]
        if v is None:
            d[k] = float("nan")
        elif isinstance(v, (int, float, np.floating)):
            d[k] = float(v)
    apply_sentinels_scalar(d)
    add_combo_features_scalar(d)

    lc_spec = bundle.get("lc_mode_onehot_spec")
    if lc_spec is not None and "lc_mode" in d:
        for k, v in one_hot_lc_scalar(d.get("lc_mode"), lc_spec).items():
            d[k] = v
        if "lc_mode" not in feature_cols:
            d.pop("lc_mode", None)

    row: list[float] = []
    for c in feature_cols:
        v = d.get(c)
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            row.append(0.0)
        else:
            row.append(float(v))
    X = np.array([row], dtype=np.float64)
    return X, False
