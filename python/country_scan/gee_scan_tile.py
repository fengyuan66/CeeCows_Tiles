"""
GEE point-grid scan for one tile: mirrors gee/03_scan_aoi.js (buffers, reducers, EXPORT_COLUMNS).

Country scan uses this for per-tile CSV exports. Raster scan (gee_raster_export) is the preferred
production path; this stack is kept aligned with 03_scan_aoi.js for regression testing and QA.
"""
from __future__ import annotations

import ee

# Same configuration as gee/03_scan_aoi.js (keep in sync when that script changes)
SCAN_START = "2024-04-25"
SCAN_END = "2024-12-30"
S2_CLOUD_THRESH = 30
LOW_NDVI_THRESH = 0.2
WETNESS_THRESH = 0
SCALE_S2 = 10
SCALE_S1 = 10
RADIUS_20 = 20
RADIUS_75 = 75
RADIUS_150 = 150
RADIUS_300 = 300
RADIUS_100 = 100
TILE_SCALE = 4
CELL_SIZE_M = 300
NO_DATA = -9999

# Same order as gee/03_scan_aoi.js exportColumns (grid scan CSV ↔ training / scoring column names)
EXPORT_COLUMNS = [
    "grid_id",
    "lon",
    "lat",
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
    "nbr2_med_20",
    "bsi_med_20",
    "ndvi_med_300",
    "ndvi_300_minus_150",
    "ndvi_150_minus_75",
    "bsi_75_minus_150",
    "bsi_75_minus_20",
    "bsi_150_minus_20",
    "nbr2_75_minus_20",
    "nbr2_150_minus_75",
    "nbr2_150_minus_20",
    "s1_vv_med_150m",
    "s1_vh_med_150m",
    "s1_vv_vh_ratio_150m",
    "s1_vv_med_20m",
    "s1_vh_med_20m",
    "s1_vv_vh_ratio_20m",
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


def _add_s2_indices(img):
    """Sentinel-2 indices (identical to Step 1 / 03_scan_aoi.js)."""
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


def build_scan_fc(aoi_geom, tile_id: str):
    """
    Build the scan FeatureCollection for the given AOI (tile geometry).
    Same logic as gee/03_scan_aoi.js: grid of CELL_SIZE_M cells, buffers 20/75/150/300/100 m,
    same reducers and contrast formulas. Returns ee.FeatureCollection ready for export.
    """
    # Grid over AOI (same as JS makeGrid + GRID_POINTS)
    proj = ee.Projection("EPSG:4326").atScale(CELL_SIZE_M)
    grid = aoi_geom.coveringGrid(proj)

    def set_grid_id(cell):
        return ee.Feature(cell.geometry().centroid(1), {"grid_id": cell.id()})

    grid_points = grid.map(set_grid_id)
    n = grid_points.size()

    # S2 composite and bands (renamed to _med for reducer output)
    s2_img = _get_s2_composite(SCAN_START, SCAN_END).select(
        ["ndvi", "ndre", "savi", "ndmi", "ndwi", "mndwi", "bsi", "nbr2"],
        ["ndvi_med", "ndre_med", "savi_med", "ndmi_med", "ndwi_med", "mndwi_med", "bsi_med", "nbr2_med"],
    )
    s2_bands = [
        "ndvi_med", "ndre_med", "savi_med", "ndmi_med", "ndwi_med", "mndwi_med", "bsi_med", "nbr2_med",
    ]
    wetness_freq_img = _get_wetness_freq(SCAN_START, SCAN_END)

    # JRC GSW (water_persist only; no GSW distance bands)
    gsw = ee.Image("JRC/GSW1_4/GlobalSurfaceWater")
    occurrence = gsw.select("occurrence")
    water_persist_img = occurrence.rename("water_persist").unmask(0)

    # DEM
    dem = ee.ImageCollection("COPERNICUS/DEM/GLO30").mosaic().select("DEM")
    slope = ee.Terrain.slope(dem)
    dem_kernel_m = 90
    tpi = dem.subtract(dem.focal_mean(dem_kernel_m, "circle", "meters"))
    roughness = (
        dem.reduceNeighborhood(
            reducer=ee.Reducer.stdDev(),
            kernel=ee.Kernel.circle(dem_kernel_m, "meters"),
        ).multiply(2)
    )
    dem_img = ee.Image.cat([
        dem.rename("elev_mean"),
        slope.rename("slope_mean"),
        tpi.rename("tpi_mean"),
        roughness.rename("roughness_mean"),
    ])

    # Land cover
    lc = ee.ImageCollection("ESA/WorldCover/v100").first().select("Map")
    lc_img = ee.Image.cat([
        lc.rename("lc_mode"),
        lc.eq(30).rename("lc_grass_frac"),
        lc.eq(90).add(lc.eq(95)).rename("lc_wetland_frac"),
        lc.eq(40).rename("lc_cropland_frac"),
        lc.eq(10).rename("lc_tree_frac"),
    ])

    # Buffer collections (same radii as JS)
    def buf(r):
        def _buf(f):
            return ee.Feature(f.geometry().buffer(r), f.toDictionary())

        return grid_points.map(_buf)

    pts20 = buf(RADIUS_20)
    pts75 = buf(RADIUS_75)
    pts150 = buf(RADIUS_150)
    pts300 = buf(RADIUS_300)
    pts100 = buf(RADIUS_100)

    # Merge helpers (same as JS)
    def merge_prop(fc_a, fc_b, prop_name, key_b):
        list_a = fc_a.toList(n)
        list_b = fc_b.toList(n)
        def _merge(i):
            fa = ee.Feature(list_a.get(i))
            fb = ee.Feature(list_b.get(i))
            val = fb.get(key_b) if key_b else ee.List(fb.toDictionary().values()).get(0)
            return fa.set(prop_name, val)
        return ee.FeatureCollection(ee.List.sequence(0, n.subtract(1)).map(_merge))

    def merge_prop_multi(fc_a, fc_b, prop_name, keys_list):
        keys = ee.List(keys_list)
        list_a = fc_a.toList(n)
        list_b = fc_b.toList(n)
        def _merge(i):
            fa = ee.Feature(list_a.get(i))
            fb = ee.Feature(list_b.get(i))
            v0 = fb.get(keys.get(0))
            v1 = ee.Algorithms.If(keys.size().gt(1), fb.get(keys.get(1)), None)
            v2 = ee.Algorithms.If(keys.size().gt(2), fb.get(keys.get(2)), None)
            val = ee.Algorithms.If(
                ee.Algorithms.IsEqual(v0, None),
                ee.Algorithms.If(ee.Algorithms.IsEqual(v1, None), v2, v1),
                v0,
            )
            return fa.set(prop_name, val)
        return ee.FeatureCollection(ee.List.sequence(0, n.subtract(1)).map(_merge))

    # 150 m optical
    fc = s2_img.select(s2_bands).reduceRegions(
        collection=pts150,
        reducer=ee.Reducer.median(),
        scale=SCALE_S2,
        maxPixelsPerRegion=1e9,
        tileScale=TILE_SCALE,
    )
    fc_p10 = s2_img.select("ndvi_med").reduceRegions(
        collection=pts150,
        reducer=ee.Reducer.percentile([10]),
        scale=SCALE_S2,
        maxPixelsPerRegion=1e9,
        tileScale=TILE_SCALE,
    )
    fc = merge_prop_multi(fc, fc_p10, "ndvi_p10", ["p10", "ndvi_med_p10", "ndvi_med"])

    low_ndvi_bin = s2_img.select("ndvi_med").lt(LOW_NDVI_THRESH).multiply(1).toFloat()
    fc_low_ndvi = low_ndvi_bin.reduceRegions(
        collection=pts150, reducer=ee.Reducer.mean(), scale=SCALE_S2, maxPixelsPerRegion=1e9, tileScale=TILE_SCALE,
    )
    fc = merge_prop(fc, fc_low_ndvi, "low_ndvi_frac", "mean")

    fc_wet = wetness_freq_img.reduceRegions(
        collection=pts150, reducer=ee.Reducer.mean(), scale=SCALE_S2, maxPixelsPerRegion=1e9, tileScale=TILE_SCALE,
    )
    fc = merge_prop_multi(fc, fc_wet, "wetness_freq", ["wetness_freq", "mean"])

    fc_wp = water_persist_img.reduceRegions(
        collection=pts150, reducer=ee.Reducer.mean(), scale=30, maxPixelsPerRegion=1e9, tileScale=TILE_SCALE,
    )
    fc = merge_prop_multi(fc, fc_wp, "water_persist", ["mean", "water_persist", "occurrence"])

    # 20 m tight core: NBR2, BSI (same as 03_scan_aoi.js)
    fc_20_nbr2 = s2_img.select("nbr2_med").reduceRegions(
        collection=pts20,
        reducer=ee.Reducer.median().setOutputs(["nbr2_med_20"]),
        scale=SCALE_S2,
        maxPixelsPerRegion=1e9,
        tileScale=TILE_SCALE,
    )
    fc_20_bsi = s2_img.select("bsi_med").reduceRegions(
        collection=pts20,
        reducer=ee.Reducer.median().setOutputs(["bsi_med_20"]),
        scale=SCALE_S2,
        maxPixelsPerRegion=1e9,
        tileScale=TILE_SCALE,
    )
    fc = merge_prop(fc, fc_20_nbr2, "nbr2_med_20", "nbr2_med_20")
    fc = merge_prop(fc, fc_20_bsi, "bsi_med_20", "bsi_med_20")

    # 75 m core: NDVI, BSI, NBR2
    fc_75_ndvi = s2_img.select("ndvi_med").reduceRegions(
        collection=pts75,
        reducer=ee.Reducer.median().setOutputs(["ndvi_med_75"]),
        scale=SCALE_S2,
        maxPixelsPerRegion=1e9,
        tileScale=TILE_SCALE,
    )
    fc_75_bsi = s2_img.select("bsi_med").reduceRegions(
        collection=pts75,
        reducer=ee.Reducer.median().setOutputs(["bsi_med_75"]),
        scale=SCALE_S2,
        maxPixelsPerRegion=1e9,
        tileScale=TILE_SCALE,
    )
    fc_75_nbr2 = s2_img.select("nbr2_med").reduceRegions(
        collection=pts75,
        reducer=ee.Reducer.median().setOutputs(["nbr2_med_75"]),
        scale=SCALE_S2,
        maxPixelsPerRegion=1e9,
        tileScale=TILE_SCALE,
    )
    fc = merge_prop(fc, fc_75_ndvi, "ndvi_med_75", "ndvi_med_75")
    fc = merge_prop(fc, fc_75_bsi, "bsi_med_75", "bsi_med_75")
    fc = merge_prop(fc, fc_75_nbr2, "nbr2_med_75", "nbr2_med_75")

    # 300 m NDVI
    fc_300_ndvi = s2_img.select("ndvi_med").reduceRegions(
        collection=pts300,
        reducer=ee.Reducer.median().setOutputs(["ndvi_med_300"]),
        scale=SCALE_S2,
        maxPixelsPerRegion=1e9,
        tileScale=TILE_SCALE,
    )
    fc = merge_prop(fc, fc_300_ndvi, "ndvi_med_300", "ndvi_med_300")

    def _diff(a, b):
        return ee.Algorithms.If(
            ee.Algorithms.IsEqual(a, None),
            NO_DATA,
            ee.Algorithms.If(
                ee.Algorithms.IsEqual(b, None),
                NO_DATA,
                ee.Number(a).subtract(ee.Number(b)),
            ),
        )

    def add_contrasts(f):
        n300 = f.get("ndvi_med_300")
        n150 = f.get("ndvi_med")
        n75 = f.get("ndvi_med_75")
        b150 = f.get("bsi_med")
        b75 = f.get("bsi_med_75")
        b20 = f.get("bsi_med_20")
        nb150 = f.get("nbr2_med")
        nb75 = f.get("nbr2_med_75")
        nb20 = f.get("nbr2_med_20")
        return (
            f.set("ndvi_300_minus_150", _diff(n300, n150))
            .set("ndvi_150_minus_75", _diff(n150, n75))
            .set("bsi_75_minus_150", _diff(b75, b150))
            .set("bsi_75_minus_20", _diff(b75, b20))
            .set("bsi_150_minus_20", _diff(b150, b20))
            .set("nbr2_75_minus_20", _diff(nb75, nb20))
            .set("nbr2_150_minus_75", _diff(nb150, nb75))
            .set("nbr2_150_minus_20", _diff(nb150, nb20))
        )

    fc = fc.map(add_contrasts)

    # SAR 150 m
    s1_col = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterDate(SCAN_START, SCAN_END)
        .filterBounds(grid_points)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .select(["VV", "VH"])
    )
    s1_med = s1_col.mean()
    fc_s1_vv = s1_med.select("VV").reduceRegions(
        collection=pts150,
        reducer=ee.Reducer.mean().setOutputs(["s1_vv_med_150m"]),
        scale=SCALE_S1,
        maxPixelsPerRegion=1e9,
        tileScale=TILE_SCALE,
    )
    fc_s1_vh = s1_med.select("VH").reduceRegions(
        collection=pts150,
        reducer=ee.Reducer.mean().setOutputs(["s1_vh_med_150m"]),
        scale=SCALE_S1,
        maxPixelsPerRegion=1e9,
        tileScale=TILE_SCALE,
    )
    fc = merge_prop(fc, fc_s1_vv, "s1_vv_med_150m", "s1_vv_med_150m")
    fc = merge_prop(fc, fc_s1_vh, "s1_vh_med_150m", "s1_vh_med_150m")

    def add_ratio_150(f):
        vv = f.get("s1_vv_med_150m")
        vh = f.get("s1_vh_med_150m")
        ratio = ee.Algorithms.If(
            ee.Algorithms.IsEqual(vv, None),
            NO_DATA,
            ee.Algorithms.If(
                ee.Algorithms.IsEqual(vh, None),
                NO_DATA,
                ee.Number(vv).subtract(ee.Number(vh)),
            ),
        )
        return f.set("s1_vv_vh_ratio_150m", ratio)

    fc = fc.map(add_ratio_150)

    # SAR 20 m
    fc_s1_vv_20 = s1_med.select("VV").reduceRegions(
        collection=pts20,
        reducer=ee.Reducer.mean().setOutputs(["s1_vv_med_20m"]),
        scale=SCALE_S1,
        maxPixelsPerRegion=1e9,
        tileScale=TILE_SCALE,
    )
    fc_s1_vh_20 = s1_med.select("VH").reduceRegions(
        collection=pts20,
        reducer=ee.Reducer.mean().setOutputs(["s1_vh_med_20m"]),
        scale=SCALE_S1,
        maxPixelsPerRegion=1e9,
        tileScale=TILE_SCALE,
    )
    fc = merge_prop(fc, fc_s1_vv_20, "s1_vv_med_20m", "s1_vv_med_20m")
    fc = merge_prop(fc, fc_s1_vh_20, "s1_vh_med_20m", "s1_vh_med_20m")

    def add_ratio_20(f):
        vv = f.get("s1_vv_med_20m")
        vh = f.get("s1_vh_med_20m")
        ratio = ee.Algorithms.If(
            ee.Algorithms.IsEqual(vv, None),
            NO_DATA,
            ee.Algorithms.If(
                ee.Algorithms.IsEqual(vh, None),
                NO_DATA,
                ee.Number(vv).subtract(ee.Number(vh)),
            ),
        )
        return f.set("s1_vv_vh_ratio_20m", ratio)

    fc = fc.map(add_ratio_20)

    # DEM 100 m
    fc_dem = dem_img.reduceRegions(
        collection=pts100,
        reducer=ee.Reducer.mean(),
        scale=30,
        maxPixelsPerRegion=1e9,
        tileScale=TILE_SCALE,
    )
    def merge_dem(i):
        fa = ee.Feature(fc.toList(n).get(i))
        fb = ee.Feature(fc_dem.toList(n).get(i))
        return fa.set(fb.toDictionary())
    fc = ee.FeatureCollection(ee.List.sequence(0, n.subtract(1)).map(merge_dem))

    # Land cover
    fc_lc_mode = lc_img.select("lc_mode").reduceRegions(
        collection=pts150,
        reducer=ee.Reducer.mode(),
        scale=10,
        maxPixelsPerRegion=1e9,
        tileScale=TILE_SCALE,
    )
    fc_lc_frac = lc_img.select(
        ["lc_grass_frac", "lc_wetland_frac", "lc_cropland_frac", "lc_tree_frac"]
    ).reduceRegions(
        collection=pts150,
        reducer=ee.Reducer.mean(),
        scale=10,
        maxPixelsPerRegion=1e9,
        tileScale=TILE_SCALE,
    )
    fc = merge_prop_multi(fc, fc_lc_mode, "lc_mode", ["lc_mode", "mode", "Map"])

    def merge_lc_frac(i):
        fa = ee.Feature(fc.toList(n).get(i))
        fb = ee.Feature(fc_lc_frac.toList(n).get(i))
        return (
            fa.set("lc_grass_frac", fb.get("lc_grass_frac"))
            .set("lc_wetland_frac", fb.get("lc_wetland_frac"))
            .set("lc_cropland_frac", fb.get("lc_cropland_frac"))
            .set("lc_tree_frac", fb.get("lc_tree_frac"))
        )
    fc = ee.FeatureCollection(ee.List.sequence(0, n.subtract(1)).map(merge_lc_frac))

    # lon/lat WGS84
    def add_lonlat(f):
        pt = f.geometry().centroid(1).transform("EPSG:4326", 1)
        coords = pt.coordinates()
        return f.set("lon", coords.get(0)).set("lat", coords.get(1))

    fc = fc.map(add_lonlat)
    return fc


def start_export_task(aoi_geom, tile_id: str, folder: str = "GEEFinal", description_prefix: str = "camp_scan"):
    """
    Build scan FC for the tile AOI and start an Earth Engine export task to Drive.
    Returns the ee.batch.Task. Caller must task.start() and poll task.status() until complete,
    then download the CSV from Drive (folder, file named by description).
    """
    fc = build_scan_fc(aoi_geom, tile_id)
    description = f"{description_prefix}_{tile_id}"[:100]  # Drive description length limit
    task = ee.batch.Export.table.toDrive(
        collection=fc,
        description=description,
        folder=folder,
        fileFormat="CSV",
        selectors=EXPORT_COLUMNS,
    )
    return task
