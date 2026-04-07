"""
Focal raster export for camp feature stack — full parity with gee/03_scan_aoi.js (all bands).
Each band is the raster equivalent of reduceRegions with circular buffers (focal_* / neighborhood).

Export: GeoTIFF to Drive. Dates and radii match 03_scan_aoi.js.
"""
from __future__ import annotations

import json
import math
import uuid
from pathlib import Path

import ee

# Match gee/03_scan_aoi.js
SCAN_START = "2024-04-25"
SCAN_END = "2024-12-30"
S2_CLOUD_THRESH = 30
LOW_NDVI_THRESH = 0.2
WETNESS_THRESH = 0
SCALE_S1 = 10
# GSW distance() uses a 7500 m search radius. Kernel size in pixels must stay ≤512.
# Reproject masks to Web Mercator at this scale (m) BEFORE distance(). Using S2's CRS for
# that reproject can let EE fuse the graph and still evaluate distance at export scale (~10 m)
# → ~1501 px kernel error. Metric CRS + reproject-back breaks fusion.
DIST_WATER_COMPUTE_SCALE_M = 50
RADIUS_40 = 40
RADIUS_75 = 75
RADIUS_150 = 150
RADIUS_300 = 300
RADIUS_100 = 100
NO_DATA = -9999

# GEE hard cap on neighborhood kernel width/height (pixels); distance/focal use this budget.
GEE_KERNEL_LIMIT_PX = 512


def geometry_from_geojson(g: dict) -> ee.Geometry:
    """GeoJSON Geometry, Feature, or FeatureCollection → ee.Geometry."""
    t = g.get("type")
    if t == "Feature":
        return ee.Geometry(g["geometry"])
    if t == "FeatureCollection" and g.get("features"):
        return ee.FeatureCollection(g["features"]).geometry()
    return ee.Geometry(g)


def static_raster_export_config() -> dict:
    """No Earth Engine calls — safe to read anytime."""
    return {
        "gee_raster_export_py": str(Path(__file__).resolve()),
        "scan_window": {"start": SCAN_START, "end": SCAN_END},
        "s2_cloud_thresh": S2_CLOUD_THRESH,
        "wetness_thresh": WETNESS_THRESH,
        "low_ndvi_thresh": LOW_NDVI_THRESH,
        "scale_s1_stack_m": SCALE_S1,
        "dist_water_kernel_radius_m": 7500,
        "dist_water_compute_scale_m": DIST_WATER_COMPUTE_SCALE_M,
        "dist_water_prereproject_crs": "EPSG:3857",
        "export_strategy": "split_two_tasks",
        "export_task_a": f"{N_BANDS_WITHOUT_DISTANCE}-band stack at user scale_m (Sentinel-2 / SAR / DEM / LC)",
        "export_task_b": f"2-band water distance only, crs EPSG:3857, scale {DIST_WATER_COMPUTE_SCALE_M} m",
        "merge": "local rasterio: warp distance bands to task A grid → 43-band GeoTIFF",
        "gee_kernel_limit_px": GEE_KERNEL_LIMIT_PX,
        "focal_radii_m": {
            "RADIUS_40": RADIUS_40,
            "RADIUS_75": RADIUS_75,
            "RADIUS_100": RADIUS_100,
            "RADIUS_150": RADIUS_150,
            "RADIUS_300": RADIUS_300,
        },
        "raster_band_names": list(RASTER_BAND_NAMES),
        "raster_band_count": len(RASTER_BAND_NAMES),
    }


def collect_export_diagnostics(aoi_geom: ee.Geometry, scale_m: float) -> dict:
    """
    Live Earth Engine metadata for debugging exports (projections, AOI size, kernel math).
    Does not call getInfo() on the full multi-band image or on distance() outputs — those can
    hit the same server-side kernel limits as Export.
    """
    aoi_geom = ee.Geometry(aoi_geom)
    scale_m = float(scale_m)
    est = {
        "euclidean_7500m_at_export_scale_px_radius": int(math.ceil(7500 / max(scale_m, 1e-9))),
        "euclidean_7500m_at_s2_stack_scale_px_radius": int(math.ceil(7500 / max(float(SCALE_S1), 1e-9))),
        "euclidean_7500m_at_dist_prereproject_scale_px_radius": int(
            math.ceil(7500 / max(float(DIST_WATER_COMPUTE_SCALE_M), 1e-9))
        ),
        "compare_to_gee_limit": f"Kernel width ~ 2*radius+1; if >> {GEE_KERNEL_LIMIT_PX}, GEE may reject.",
    }
    out: dict = {
        "static_config": static_raster_export_config(),
        "export_request": {
            "scale_m": scale_m,
            "max_pixels": 1e13,
            "file_format": "GeoTIFF",
        },
        "kernel_pixel_estimates": est,
        "notes": [
            "AOI size does not change per-pixel kernel width; huge AOIs only increase runtime/quota.",
            "If you see 'Kernel is too large: 1501 pixels', the 7500 m distance kernel was likely evaluated at ~10 m → ~750 px radius.",
            "distance() graphs are not sampled here via getInfo (can trigger the same error as Export).",
        ],
    }
    errors: list[dict] = []

    def _catch(step: str, fn):
        try:
            return fn()
        except Exception as e:
            errors.append({"step": step, "error": str(e)})
            return {"error": str(e), "step": step}

    out["aoi"] = _catch(
        "aoi",
        lambda: {
            "type": aoi_geom.type().getInfo(),
            "bounds": aoi_geom.bounds(1).getInfo(),
            "area_m2": aoi_geom.area(1).getInfo(),
            "centroid": aoi_geom.centroid(1).getInfo(),
        },
    )
    out["s2_median_composite_band0"] = _catch(
        "s2_projection",
        lambda: {
            "projection": _get_s2_composite(SCAN_START, SCAN_END)
            .select(0)
            .projection()
            .getInfo(),
        },
    )
    out["jrc_gsw_occurrence_band0"] = _catch(
        "jrc_projection",
        lambda: {
            "projection": ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select(0).projection().getInfo(),
        },
    )
    out["perm_water_binary_reproject_only_no_distance"] = _catch(
        "perm_reproject",
        lambda: {
            "description": "JRC perm water mask reprojected to EPSG:3857 before distance(); projection only",
            "scale_m": DIST_WATER_COMPUTE_SCALE_M,
            "projection": ee.Image("JRC/GSW1_4/GlobalSurfaceWater")
            .select("occurrence")
            .gte(99)
            .unmask(0)
            .reproject(crs=ee.Projection("EPSG:3857"), scale=DIST_WATER_COMPUTE_SCALE_M)
            .select(0)
            .projection()
            .getInfo(),
        },
    )
    if errors:
        out["getinfo_errors"] = errors
    return out


def diagnostics_log_lines(diag: dict) -> list[str]:
    """Human-readable lines for job log / console."""
    lines = [
        "--- raster export diagnostics (full JSON also in raster_export_debug.json) ---",
        json.dumps(diag, indent=2, default=str),
        "--- end diagnostics ---",
    ]
    return lines


# Band order = 03_scan_aoi.js exportColumns (excluding grid_id, lon, lat)
RASTER_BAND_NAMES = [
    "ndvi_med",
    "ndre_med",
    "savi_med",
    "ndvi_p10",
    "low_ndvi_frac",
    "ndmi_med",
    "ndwi_med",
    "mndwi_med",
    "wetness_freq",
    "bsi_med",
    "nbr2_med",
    "ndvi_med_75",
    "bsi_med_75",
    "nbr2_med_75",
    "nbr2_med_40",
    "bsi_med_40",
    "ndvi_med_300",
    "ndvi_300_minus_150",
    "ndvi_150_minus_75",
    "bsi_75_minus_150",
    "bsi_75_minus_40",
    "bsi_150_minus_40",
    "nbr2_75_minus_40",
    "nbr2_150_minus_75",
    "nbr2_150_minus_40",
    "s1_vv_med_150m",
    "s1_vh_med_150m",
    "s1_vv_vh_ratio_150m",
    "s1_vv_med_40m",
    "s1_vh_med_40m",
    "s1_vv_vh_ratio_40m",
    "dist_perm_water_m",
    "dist_seasonal_water_m",
    "water_persist",
    "elev_mean",
    "slope_mean",
    "tpi_mean",
    "roughness_mean",
    "lc_mode",
    "lc_grass_frac",
    "lc_wetland_frac",
    "lc_cropland_frac",
    "lc_tree_frac",
]

N_FEATURE_BANDS_TOTAL = len(RASTER_BAND_NAMES)
N_BANDS_WITHOUT_DISTANCE = N_FEATURE_BANDS_TOTAL - 2
DIST_BAND_INDEX_0 = RASTER_BAND_NAMES.index("dist_perm_water_m")


def _add_s2_indices(img):
    b = img.select(["B2", "B3", "B4", "B5", "B6", "B8", "B8A", "B11", "B12"])
    ndvi = b.expression("(B8 - B4) / (B8 + B4)", {"B8": b.select("B8"), "B4": b.select("B4")}).rename("ndvi")
    ndre = b.expression("(B8A - B5) / (B8A + B5)", {"B8A": b.select("B8A"), "B5": b.select("B5")}).rename("ndre")
    savi = b.expression("1.5 * (B8 - B4) / (B8 + B4 + 0.5)", {"B8": b.select("B8"), "B4": b.select("B4")}).rename("savi")
    ndmi = b.expression("(B8 - B11) / (B8 + B11)", {"B8": b.select("B8"), "B11": b.select("B11")}).rename("ndmi")
    ndwi = b.expression("(B3 - B8) / (B3 + B8)", {"B3": b.select("B3"), "B8": b.select("B8")}).rename("ndwi")
    mndwi = b.expression("(B3 - B11) / (B3 + B11)", {"B3": b.select("B3"), "B11": b.select("B11")}).rename("mndwi")
    bsi = b.expression(
        "((B11+B4)-(B8+B2))/((B11+B4)+(B8+B2))",
        {"B11": b.select("B11"), "B4": b.select("B4"), "B8": b.select("B8"), "B2": b.select("B2")},
    ).rename("bsi")
    nbr2 = b.expression("(B11 - B12) / (B11 + B12)", {"B11": b.select("B11"), "B12": b.select("B12")}).rename("nbr2")
    return img.addBands(ndvi).addBands(ndre).addBands(savi).addBands(ndmi).addBands(ndwi).addBands(mndwi).addBands(bsi).addBands(nbr2)


def _get_s2_composite(start, end):
    col = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", S2_CLOUD_THRESH))
        .map(lambda img: img.divide(10000).copyProperties(img, ["system:time_start"]))
        .map(_add_s2_indices)
    )
    return col.median()


def _get_wetness_freq(start, end):
    def to_wet(img):
        img = img.divide(10000)
        img = _add_s2_indices(img)
        wet = img.select("ndwi").max(img.select("mndwi")).gt(WETNESS_THRESH)
        return wet.rename("wet").set("system:time_start", img.get("system:time_start"))

    col = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterDate(start, end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", S2_CLOUD_THRESH))
        .map(to_wet)
    )
    count = col.count()
    wet_count = col.sum()
    return wet_count.divide(count.max(1)).rename("wetness_freq").unmask(0)


def build_split_feature_images(aoi_geom: ee.Geometry) -> tuple[ee.Image, ee.Image]:
    """
    Two images for separate Earth Engine exports (avoids kernel fusion at 10 m on distance()):
    - First: 41 bands (all predictors except the two water-distance bands), export at user scale (~10 m).
    - Second: 2 bands (dist_perm_water_m, dist_seasonal_water_m) in EPSG:3857 at DIST_WATER_COMPUTE_SCALE_M.

    Merge locally (rasterio) into one 43-band GeoTIFF before scoring.
    """
    aoi_geom = ee.Geometry(aoi_geom)
    k150 = ee.Kernel.circle(RADIUS_150, "meters")

    s2_raw = _get_s2_composite(SCAN_START, SCAN_END).select(
        ["ndvi", "ndre", "savi", "ndmi", "ndwi", "mndwi", "bsi", "nbr2"],
        ["ndvi_med", "ndre_med", "savi_med", "ndmi_med", "ndwi_med", "mndwi_med", "bsi_med", "nbr2_med"],
    )
    s2_150 = s2_raw.focal_median(RADIUS_150, "circle", "meters")

    ndvi_p10 = (
        s2_raw.select("ndvi_med")
        .reduceNeighborhood(ee.Reducer.percentile([10]), k150)
        .rename("ndvi_p10")
    )
    low_ndvi_frac = (
        s2_raw.select("ndvi_med")
        .lt(LOW_NDVI_THRESH)
        .float()
        .focal_mean(RADIUS_150, "circle", "meters")
        .rename("low_ndvi_frac")
    )

    wetness_freq_img = _get_wetness_freq(SCAN_START, SCAN_END)
    wetness_freq = wetness_freq_img.focal_mean(RADIUS_150, "circle", "meters").rename("wetness_freq")

    gsw = ee.Image("JRC/GSW1_4/GlobalSurfaceWater")
    occurrence = gsw.select("occurrence")
    seasonality = gsw.select("seasonality")
    recurrence = gsw.select("recurrence")
    dist_kernel = ee.Kernel.euclidean(7500, "meters")
    proj_dist_metric = ee.Projection("EPSG:3857")
    perm_water1 = occurrence.gte(99).unmask(0)
    seasonal_water1 = recurrence.gt(0).Or(seasonality.gt(0)).unmask(0)
    perm_coarse = perm_water1.reproject(crs=proj_dist_metric, scale=DIST_WATER_COMPUTE_SCALE_M)
    seasonal_coarse = seasonal_water1.reproject(crs=proj_dist_metric, scale=DIST_WATER_COMPUTE_SCALE_M)
    dist_perm_water_raw = perm_coarse.distance(dist_kernel).rename("dist_perm_water_m")
    dist_seasonal_water_raw = seasonal_coarse.distance(dist_kernel).rename("dist_seasonal_water_m")
    dist_perm_coarse = dist_perm_water_raw.unmask(99999).rename("dist_perm_water_m")
    dist_seasonal_coarse = dist_seasonal_water_raw.unmask(99999).rename("dist_seasonal_water_m")

    water_persist_img = occurrence.rename("water_persist").unmask(0)
    water_persist = water_persist_img.focal_mean(RADIUS_150, "circle", "meters").rename("water_persist")

    ndvi_med_75 = s2_raw.select("ndvi_med").focal_median(RADIUS_75, "circle", "meters").rename("ndvi_med_75")
    bsi_med_75 = s2_raw.select("bsi_med").focal_median(RADIUS_75, "circle", "meters").rename("bsi_med_75")
    nbr2_med_75 = s2_raw.select("nbr2_med").focal_median(RADIUS_75, "circle", "meters").rename("nbr2_med_75")
    nbr2_med_40 = s2_raw.select("nbr2_med").focal_median(RADIUS_40, "circle", "meters").rename("nbr2_med_40")
    bsi_med_40 = s2_raw.select("bsi_med").focal_median(RADIUS_40, "circle", "meters").rename("bsi_med_40")
    ndvi_med_300 = s2_raw.select("ndvi_med").focal_median(RADIUS_300, "circle", "meters").rename("ndvi_med_300")

    ndvi_med = s2_150.select("ndvi_med")
    bsi_med = s2_150.select("bsi_med")
    nbr2_med = s2_150.select("nbr2_med")

    ndvi_300_minus_150 = ndvi_med_300.subtract(ndvi_med).rename("ndvi_300_minus_150")
    ndvi_150_minus_75 = ndvi_med.subtract(ndvi_med_75).rename("ndvi_150_minus_75")
    bsi_75_minus_150 = bsi_med_75.subtract(bsi_med).rename("bsi_75_minus_150")
    bsi_75_minus_40 = bsi_med_75.subtract(bsi_med_40).rename("bsi_75_minus_40")
    bsi_150_minus_40 = bsi_med.subtract(bsi_med_40).rename("bsi_150_minus_40")
    nbr2_75_minus_40 = nbr2_med_75.subtract(nbr2_med_40).rename("nbr2_75_minus_40")
    nbr2_150_minus_75 = nbr2_med.subtract(nbr2_med_75).rename("nbr2_150_minus_75")
    nbr2_150_minus_40 = nbr2_med.subtract(nbr2_med_40).rename("nbr2_150_minus_40")

    s1_col = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterDate(SCAN_START, SCAN_END)
        .filterBounds(aoi_geom)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .select(["VV", "VH"])
    )
    s1_med = s1_col.mean()
    vv_u = s1_med.select("VV").unmask(NO_DATA)
    vh_u = s1_med.select("VH").unmask(NO_DATA)
    s1_vv_150 = vv_u.focal_mean(RADIUS_150, "circle", "meters").rename("s1_vv_med_150m")
    s1_vh_150 = vh_u.focal_mean(RADIUS_150, "circle", "meters").rename("s1_vh_med_150m")
    s1_ratio_150 = s1_vv_150.subtract(s1_vh_150).rename("s1_vv_vh_ratio_150m")
    s1_vv_40 = vv_u.focal_mean(RADIUS_40, "circle", "meters").rename("s1_vv_med_40m")
    s1_vh_40 = vh_u.focal_mean(RADIUS_40, "circle", "meters").rename("s1_vh_med_40m")
    s1_ratio_40 = s1_vv_40.subtract(s1_vh_40).rename("s1_vv_vh_ratio_40m")

    dem = ee.ImageCollection("COPERNICUS/DEM/GLO30").mosaic().select("DEM")
    slope = ee.Terrain.slope(dem)
    dem_kernel_m = 90
    tpi = dem.subtract(dem.focal_mean(dem_kernel_m, "circle", "meters"))
    roughness = dem.reduceNeighborhood(
        reducer=ee.Reducer.stdDev(),
        kernel=ee.Kernel.circle(dem_kernel_m, "meters"),
    ).multiply(2)
    dem_stack = ee.Image.cat(
        [
            dem.rename("elev_mean"),
            slope.rename("slope_mean"),
            tpi.rename("tpi_mean"),
            roughness.rename("roughness_mean"),
        ]
    )
    elev_m = dem_stack.select("elev_mean").focal_mean(RADIUS_100, "circle", "meters").rename("elev_mean")
    slope_m = dem_stack.select("slope_mean").focal_mean(RADIUS_100, "circle", "meters").rename("slope_mean")
    tpi_m = dem_stack.select("tpi_mean").focal_mean(RADIUS_100, "circle", "meters").rename("tpi_mean")
    rough_m = dem_stack.select("roughness_mean").focal_mean(RADIUS_100, "circle", "meters").rename("roughness_mean")

    lc = ee.ImageCollection("ESA/WorldCover/v100").first().select("Map")
    lc_mode = lc.float().reduceNeighborhood(ee.Reducer.mode(), k150).rename("lc_mode")
    lc_grass = lc.eq(30).float().focal_mean(RADIUS_150, "circle", "meters").rename("lc_grass_frac")
    lc_wet = lc.eq(90).add(lc.eq(95)).float().focal_mean(RADIUS_150, "circle", "meters").rename("lc_wetland_frac")
    lc_crop = lc.eq(40).float().focal_mean(RADIUS_150, "circle", "meters").rename("lc_cropland_frac")
    lc_tree = lc.eq(10).float().focal_mean(RADIUS_150, "circle", "meters").rename("lc_tree_frac")

    layers = [
        s2_150.select("ndvi_med"),
        s2_150.select("ndre_med"),
        s2_150.select("savi_med"),
        ndvi_p10,
        low_ndvi_frac,
        s2_150.select("ndmi_med"),
        s2_150.select("ndwi_med"),
        s2_150.select("mndwi_med"),
        wetness_freq,
        s2_150.select("bsi_med"),
        s2_150.select("nbr2_med"),
        ndvi_med_75,
        bsi_med_75,
        nbr2_med_75,
        nbr2_med_40,
        bsi_med_40,
        ndvi_med_300,
        ndvi_300_minus_150,
        ndvi_150_minus_75,
        bsi_75_minus_150,
        bsi_75_minus_40,
        bsi_150_minus_40,
        nbr2_75_minus_40,
        nbr2_150_minus_75,
        nbr2_150_minus_40,
        s1_vv_150,
        s1_vh_150,
        s1_ratio_150,
        s1_vv_40,
        s1_vh_40,
        s1_ratio_40,
        dist_perm_coarse,
        dist_seasonal_coarse,
        water_persist,
        elev_m,
        slope_m,
        tpi_m,
        rough_m,
        lc_mode,
        lc_grass,
        lc_wet,
        lc_crop,
        lc_tree,
    ]
    features_only = ee.Image.cat(layers[:DIST_BAND_INDEX_0] + layers[DIST_BAND_INDEX_0 + 2 :])
    distance_only = ee.Image.cat([layers[DIST_BAND_INDEX_0], layers[DIST_BAND_INDEX_0 + 1]])
    return (
        features_only.clip(aoi_geom).float(),
        distance_only.clip(aoi_geom).float(),
    )


def start_split_raster_export_tasks(
    aoi_geom: ee.Geometry,
    folder: str = "GEEFinal",
    description: str | None = None,
    scale_m: float = 30.0,
    file_prefix: str | None = None,
) -> tuple[tuple[ee.batch.Task, str, str], tuple[ee.batch.Task, str, str]]:
    """
    Two Drive exports: (1) 41-band stack at scale_m, (2) 2-band water distance at coarse 3857 scale.
    """
    if description is None:
        description = f"camp_raster_{uuid.uuid4().hex[:12]}"
    if file_prefix is None:
        file_prefix = description
    feats, dist_img = build_split_feature_images(aoi_geom)
    desc_feat = f"{description}_features"[:100]
    desc_dist = f"{description}_dist"[:100]
    fp_feat = f"{file_prefix}_features"[:100]
    fp_dist = f"{file_prefix}_dist"[:100]
    task_feat = ee.batch.Export.image.toDrive(
        image=feats,
        description=desc_feat,
        folder=folder,
        fileNamePrefix=fp_feat,
        region=aoi_geom,
        scale=scale_m,
        maxPixels=1e13,
        fileFormat="GeoTIFF",
    )
    task_dist = ee.batch.Export.image.toDrive(
        image=dist_img,
        description=desc_dist,
        folder=folder,
        fileNamePrefix=fp_dist,
        region=aoi_geom,
        crs="EPSG:3857",
        scale=DIST_WATER_COMPUTE_SCALE_M,
        maxPixels=1e13,
        fileFormat="GeoTIFF",
    )
    return (task_feat, desc_feat, fp_feat), (task_dist, desc_dist, fp_dist)


def export_feature_raster_for_aoi_geojson(
    geojson: dict,
    folder: str = "GEEFinal",
    scale_m: float = 30.0,
) -> tuple[tuple[ee.batch.Task, str, str], tuple[ee.batch.Task, str, str]]:
    geom = geometry_from_geojson(geojson)
    return start_split_raster_export_tasks(geom, folder=folder, scale_m=scale_m)
