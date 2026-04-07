"""
Score a multi-band GeoTIFF from gee_raster_export (focal feature stack) with the trained RF model.
Writes p_camp.tif, optional camp_mask.tif, vector candidates GeoJSON, and CSV summary.

Usage:
    python score_raster.py --in_tif features.tif --out_dir raster_results
    python score_raster.py --in_tif features.tif --model outputs/random_forest_model.joblib --chunk_rows 256
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import joblib
import numpy as np
import pandas as pd

# Reuse cleaning rules
from gee_raster_export import RASTER_BAND_NAMES

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
DEFAULT_MODEL = SCRIPT_DIR / "outputs" / "random_forest_model.joblib"
DEFAULT_COLS = SCRIPT_DIR / "outputs" / "feature_columns.json"
DEFAULT_OUT = SCRIPT_DIR / "outputs" / "raster_results"

NO_DATA_SENTINELS = {-9999, -9999.0}
DISTANCE_SENTINEL = 99999
DISTANCE_SENTINEL_MAX_M = 7500

COMBO_CLIP_LOW, COMBO_CLIP_HIGH = -5.0, 5.0


def _band_dict_from_chunk(
    chunk: np.ndarray,
    names: list[str],
) -> dict[str, np.ndarray]:
    """chunk shape (n_bands, h, w); return name -> (h*w,) array."""
    flat = chunk.reshape(chunk.shape[0], -1)
    out = {}
    for i, name in enumerate(names):
        if i < flat.shape[0]:
            out[name] = flat[i].astype(np.float64)
    return out


def _apply_sentinels(d: dict[str, np.ndarray]) -> None:
    for col in list(d.keys()):
        a = d[col]
        if not np.issubdtype(a.dtype, np.floating):
            a = a.astype(np.float64)
            d[col] = a
        for s in NO_DATA_SENTINELS:
            a[np.isclose(a, float(s))] = np.nan
    for col in ("dist_perm_water_m", "dist_seasonal_water_m"):
        if col not in d:
            continue
        a = d[col]
        a[np.isclose(a, float(DISTANCE_SENTINEL))] = DISTANCE_SENTINEL_MAX_M


def _add_combo_numpy(d: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    o = {}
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


def _one_hot_lc(
    lc: np.ndarray,
    lc_spec: dict,
) -> dict[str, np.ndarray]:
    out = {}
    cols = lc_spec.get("columns", [])
    prefix = lc_spec.get("prefix", "lc_mode")
    valid = np.isfinite(lc)
    lc_round = np.round(lc).astype(np.int64)
    for col in cols:
        suffix = col.replace(prefix + "_", "")
        try:
            cat = int(round(float(suffix)))
        except ValueError:
            cat = int(suffix)
        out[col] = (valid & (lc_round == cat)).astype(np.float64)
    return out


def score_raster(
    in_tif: pathlib.Path,
    out_dir: pathlib.Path,
    model_path: pathlib.Path,
    columns_path: pathlib.Path,
    chunk_rows: int = 256,
    threshold: float | None = None,
    candidate_stride: int = 5,
    max_candidates: int = 8000,
) -> dict:
    """Run prediction over raster; write outputs under out_dir."""
    import rasterio
    from rasterio.transform import xy
    from rasterio.windows import Window

    out_dir.mkdir(parents=True, exist_ok=True)

    bundle = joblib.load(model_path)
    model = bundle["model"]
    scaler = bundle.get("scaler")
    model_threshold = bundle.get("threshold")
    lc_spec = bundle.get("lc_mode_onehot_spec")
    thr = threshold if threshold is not None else (float(model_threshold) if model_threshold is not None else 0.53)

    feature_cols: list[str] = json.loads(columns_path.read_text())

    height = width = 0
    transform = None
    crs = None
    p_out = out_dir / "p_camp.tif"
    m_out = out_dir / "camp_mask.tif"

    with rasterio.open(in_tif) as src:
        count = src.count
        height, width = src.height, src.width
        transform = src.transform
        crs = src.crs

        desc = [src.descriptions[i] for i in range(1, count + 1)]
        names: list[str] = []
        for i in range(count):
            d = desc[i]
            if d and str(d).strip():
                names.append(str(d).strip())
            elif i < len(RASTER_BAND_NAMES):
                names.append(RASTER_BAND_NAMES[i])
            else:
                names.append(f"band_{i+1}")

        if count != len(RASTER_BAND_NAMES):
            print(
                f"WARNING: expected {len(RASTER_BAND_NAMES)} bands, got {count}. "
                f"Using descriptions / fallback names.",
                file=sys.stderr,
            )

        profile_pc = src.profile.copy()
        profile_pc.update({"count": 1, "dtype": "float32", "nodata": None})

        profile_bin = src.profile.copy()
        profile_bin.update({"count": 1, "dtype": "uint8", "nodata": 255})

        with rasterio.open(p_out, "w", **profile_pc) as dst_p, rasterio.open(m_out, "w", **profile_bin) as dst_m:
            for row0 in range(0, height, chunk_rows):
                h = min(chunk_rows, height - row0)
                data = src.read(indexes=list(range(1, count + 1)), window=Window(0, row0, width, h))
                bd = _band_dict_from_chunk(data, names)
                _apply_sentinels(bd)
                bd.update(_add_combo_numpy(bd))

                if lc_spec is not None and "lc_mode" in bd:
                    bd.update(_one_hot_lc(bd["lc_mode"], lc_spec))

                n_pix = h * width
                n_feat = len(feature_cols)
                X = np.zeros((n_pix, n_feat), dtype=np.float64)
                nan_mask = np.zeros(n_pix, dtype=bool)
                missing_any = False
                for j, c in enumerate(feature_cols):
                    if c not in bd:
                        missing_any = True
                        break
                    col = bd[c].ravel()
                    if col.shape[0] != n_pix:
                        missing_any = True
                        break
                    X[:, j] = col
                    nan_mask |= ~np.isfinite(col)
                if missing_any:
                    nan_mask[:] = True

                X_fill = np.nan_to_num(X, nan=0.0)
                if scaler is not None:
                    X_fill = scaler.transform(X_fill)
                probs = model.predict_proba(X_fill)[:, 1].astype(np.float64)
                probs[nan_mask] = np.nan

                pred = (probs >= thr).astype(np.uint8)
                pred[np.isnan(probs)] = 255

                dst_p.write(probs.reshape(h, width).astype(np.float32), 1, window=Window(0, row0, width, h))
                dst_m.write(pred.reshape(h, width), 1, window=Window(0, row0, width, h))

    # Candidates: subsample pixels with p >= thr
    cand_list: list[dict] = []
    st = max(1, candidate_stride)
    with rasterio.open(p_out) as src_p:
        for row0 in range(0, height, chunk_rows):
            h = min(chunk_rows, height - row0)
            pr = src_p.read(1, window=Window(0, row0, width, h))
            for rr in range(0, h, st):
                r_abs = row0 + rr
                for cc in range(0, width, st):
                    p = float(pr[rr, cc])
                    if not np.isfinite(p) or p < thr:
                        continue
                    lon, lat = xy(transform, r_abs, cc, offset="center")
                    cand_list.append({"lon": float(lon), "lat": float(lat), "p_camp": p})
                    if len(cand_list) >= max_candidates:
                        break
                if len(cand_list) >= max_candidates:
                    break
            if len(cand_list) >= max_candidates:
                break

    cand_list.sort(key=lambda x: -x["p_camp"])
    fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [c["lon"], c["lat"]]},
                "properties": {"p_camp": round(c["p_camp"], 5)},
            }
            for c in cand_list
        ],
    }
    (out_dir / "candidates.geojson").write_text(json.dumps(fc))
    meta = {
        "threshold": thr,
        "width": width,
        "height": height,
        "crs": str(crs) if crs else None,
        "candidate_count": len(fc["features"]),
    }
    (out_dir / "raster_score_meta.json").write_text(json.dumps(meta, indent=2))
    return {"ok": True, "out_dir": str(out_dir), "p_camp": str(p_out), "meta": meta}


def main():
    p = argparse.ArgumentParser(description="Score focal feature GeoTIFF with RF model")
    p.add_argument("--in_tif", type=str, required=True)
    p.add_argument("--out_dir", type=str, default=str(DEFAULT_OUT))
    p.add_argument("--model", type=str, default=str(DEFAULT_MODEL))
    p.add_argument("--columns", type=str, default=str(DEFAULT_COLS))
    p.add_argument("--chunk_rows", type=int, default=256)
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--candidate_stride", type=int, default=5)
    p.add_argument("--max_candidates", type=int, default=8000)
    args = p.parse_args()
    in_tif = pathlib.Path(args.in_tif)
    if not in_tif.is_file():
        sys.exit(f"Not found: {in_tif}")
    score_raster(
        in_tif,
        pathlib.Path(args.out_dir),
        pathlib.Path(args.model),
        pathlib.Path(args.columns),
        chunk_rows=args.chunk_rows,
        threshold=args.threshold,
        candidate_stride=args.candidate_stride,
        max_candidates=args.max_candidates,
    )
    print("[OK] score_raster complete.")


if __name__ == "__main__":
    main()
