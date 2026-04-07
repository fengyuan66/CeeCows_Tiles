/**
 * STEP 3 – GEE: Scan AOI
 * =======================
 * Creates a square grid over an AOI polygon, computes the EXACT same
 * predictor features as Step 1 at each grid centroid, and exports a CSV
 * that matches feature_columns.json + lon, lat, grid_id.
 *
 * HOW TO USE:
 *   1. Draw or paste your AOI polygon below.
 *   2. Set CELL_SIZE_M (default 300 m, range 250–500 m).
 *   3. Run the script, then start the export task in the Tasks tab.
 */

// ============== CONFIGURATION (same as Step 1) ==============
var SCAN_START = '2024-04-25';
var SCAN_END   = '2024-12-30';
var S2_CLOUD_THRESH = 30;
var LOW_NDVI_THRESH = 0.2;
var WETNESS_THRESH  = 0;
var SCALE_S2 = 10;
var SCALE_S1 = 10;
/** GSW distance(): see gee_raster_export.py */
var DIST_WATER_COMPUTE_SCALE_M = 50;
var PROJ_DIST_METRIC = ee.Projection('EPSG:3857');
var RADIUS_40  = 40;
var RADIUS_75  = 75;
var RADIUS_150 = 150;
var RADIUS_300 = 300;
var RADIUS_100 = 100;
var TILE_SCALE = 4;

// Grid cell size in meters (250–500). Default 300.
var CELL_SIZE_M = 300;

// ============== AOI — DRAW OR PASTE YOUR POLYGON HERE ==============
// Example: rectangle around a small area. Replace with your own.
var AOI = ee.Geometry.Rectangle([33.0, 6.75, 33.1, 6.90]);
// Or paste a GeoJSON: var AOI = ee.Geometry({"type":"Polygon","coordinates":[...]});

Map.centerObject(AOI, 12);
Map.addLayer(AOI, { color: 'red' }, 'AOI');

// ============== GRID GENERATION ==============
function makeGrid(aoi, cellSizeM) {
  // Convert meters to approximate degrees (equatorial ≈ 111320 m/deg)
  var proj = ee.Projection('EPSG:4326').atScale(cellSizeM);
  var grid = aoi.coveringGrid(proj);
  return grid;
}

var grid = makeGrid(AOI, CELL_SIZE_M);
// Centroid of each grid cell → point FeatureCollection
var GRID_POINTS = grid.map(function(cell, idx) {
  var centroid = cell.geometry().centroid(1);
  return ee.Feature(centroid, { grid_id: cell.id() });
});
print('Grid cells', GRID_POINTS.size());
Map.addLayer(GRID_POINTS, { color: 'cyan' }, 'Grid centroids');

// ============== SENTINEL-2 INDICES (identical to Step 1) ==============
function addS2Indices(img) {
  var b = img.select(['B2','B3','B4','B5','B6','B8','B8A','B11','B12']);
  var ndvi = b.expression('(B8 - B4) / (B8 + B4)', { B8: b.select('B8'), B4: b.select('B4') }).rename('ndvi');
  var ndre = b.expression('(B8A - B5) / (B8A + B5)', { B8A: b.select('B8A'), B5: b.select('B5') }).rename('ndre');
  var savi = b.expression('1.5 * (B8 - B4) / (B8 + B4 + 0.5)', { B8: b.select('B8'), B4: b.select('B4') }).rename('savi');
  var ndmi = b.expression('(B8 - B11) / (B8 + B11)', { B8: b.select('B8'), B11: b.select('B11') }).rename('ndmi');
  var ndwi = b.expression('(B3 - B8) / (B3 + B8)', { B3: b.select('B3'), B8: b.select('B8') }).rename('ndwi');
  var mndwi = b.expression('(B3 - B11) / (B3 + B11)', { B3: b.select('B3'), B11: b.select('B11') }).rename('mndwi');
  var bsi = b.expression('((B11+B4)-(B8+B2))/((B11+B4)+(B8+B2))', {
    B11: b.select('B11'), B4: b.select('B4'), B8: b.select('B8'), B2: b.select('B2')
  }).rename('bsi');
  var nbr2 = b.expression('(B11 - B12) / (B11 + B12)', { B11: b.select('B11'), B12: b.select('B12') }).rename('nbr2');
  return img.addBands(ndvi).addBands(ndre).addBands(savi).addBands(ndmi).addBands(ndwi).addBands(mndwi).addBands(bsi).addBands(nbr2);
}

function getS2Composite(start, end) {
  return ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterDate(start, end)
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', S2_CLOUD_THRESH))
    .map(function(img) { return img.divide(10000).copyProperties(img, ['system:time_start']); })
    .map(addS2Indices)
    .median();
}

var s2Img = getS2Composite(SCAN_START, SCAN_END)
  .select(['ndvi','ndre','savi','ndmi','ndwi','mndwi','bsi','nbr2'],
          ['ndvi_med','ndre_med','savi_med','ndmi_med','ndwi_med','mndwi_med','bsi_med','nbr2_med']);
var s2Bands = ['ndvi_med','ndre_med','savi_med','ndmi_med','ndwi_med','mndwi_med','bsi_med','nbr2_med'];

// Wetness frequency (identical to Step 1)
function getWetnessFreq(start, end) {
  var col = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterDate(start, end)
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', S2_CLOUD_THRESH))
    .map(function(img) {
      img = img.divide(10000);
      img = addS2Indices(img);
      var wet = img.select('ndwi').max(img.select('mndwi')).gt(WETNESS_THRESH);
      return wet.rename('wet').set('system:time_start', img.get('system:time_start'));
    });
  var count = col.count();
  var wetCount = col.sum();
  return wetCount.divide(count.max(1)).rename('wetness_freq').unmask(0);
}
var wetnessFreqImg = getWetnessFreq(SCAN_START, SCAN_END);

// ============== JRC GSW WATER (identical to Step 1) ==============
var gsw = ee.Image('JRC/GSW1_4/GlobalSurfaceWater');
var occurrence = gsw.select('occurrence');
var seasonality = gsw.select('seasonality');
var recurrence = gsw.select('recurrence');
var DIST_KERNEL = ee.Kernel.euclidean(7500, 'meters');
var projS2 = s2Img.select(0).projection();
var permWater1 = occurrence.gte(99).unmask(0);
var seasonalWater1 = recurrence.gt(0).or(seasonality.gt(0)).unmask(0);
var permCoarse = permWater1.reproject({ crs: PROJ_DIST_METRIC, scale: DIST_WATER_COMPUTE_SCALE_M });
var seasonalCoarse = seasonalWater1.reproject({ crs: PROJ_DIST_METRIC, scale: DIST_WATER_COMPUTE_SCALE_M });
var distPermWaterRaw = permCoarse.distance(DIST_KERNEL).rename('dist_perm_water_m');
var distSeasonalWaterRaw = seasonalCoarse.distance(DIST_KERNEL).rename('dist_seasonal_water_m');
var distPermWater = distPermWaterRaw.unmask(99999).reproject({ crs: projS2, scale: SCALE_S2 });
var distPermMasked = distPermWaterRaw.mask().not().unmask(0).reproject({ crs: projS2, scale: SCALE_S2 }).rename('dist_perm_masked');
var distSeasonalWater = distSeasonalWaterRaw.unmask(99999).reproject({ crs: projS2, scale: SCALE_S2 });
var distSeasonalMasked = distSeasonalWaterRaw.mask().not().unmask(0).reproject({ crs: projS2, scale: SCALE_S2 }).rename('dist_seasonal_masked');
var waterPersistImg = occurrence.rename('water_persist').unmask(0);

// ============== DEM (identical to Step 1) ==============
var dem = ee.ImageCollection('COPERNICUS/DEM/GLO30').mosaic().select('DEM');
var slope = ee.Terrain.slope(dem);
var DEM_KERNEL_M = 90;
var tpi = dem.subtract(dem.focal_mean(DEM_KERNEL_M, 'circle', 'meters'));
var roughness = dem.reduceNeighborhood({
  reducer: ee.Reducer.stdDev(),
  kernel: ee.Kernel.circle(DEM_KERNEL_M, 'meters')
}).multiply(2);
var demImg = ee.Image.cat([
  dem.rename('elev_mean'), slope.rename('slope_mean'),
  tpi.rename('tpi_mean'), roughness.rename('roughness_mean')
]);

// ============== LAND COVER (identical to Step 1) ==============
var lc = ee.ImageCollection('ESA/WorldCover/v100').first().select('Map');
var lcImg = ee.Image.cat([
  lc.rename('lc_mode'),
  lc.eq(30).rename('lc_grass_frac'),
  lc.eq(90).add(lc.eq(95)).rename('lc_wetland_frac'),
  lc.eq(40).rename('lc_cropland_frac'),
  lc.eq(10).rename('lc_tree_frac')
]);

// ============== BUFFER COLLECTIONS ==============
var pts40  = GRID_POINTS.map(function(f) { return ee.Feature(f.geometry().buffer(RADIUS_40),  f.toDictionary()); });
var pts75  = GRID_POINTS.map(function(f) { return ee.Feature(f.geometry().buffer(RADIUS_75),  f.toDictionary()); });
var pts150 = GRID_POINTS.map(function(f) { return ee.Feature(f.geometry().buffer(RADIUS_150), f.toDictionary()); });
var pts300 = GRID_POINTS.map(function(f) { return ee.Feature(f.geometry().buffer(RADIUS_300), f.toDictionary()); });
var pts100 = GRID_POINTS.map(function(f) { return ee.Feature(f.geometry().buffer(RADIUS_100), f.toDictionary()); });
var n = GRID_POINTS.size();

// ============== MERGE HELPERS (identical to Step 1) ==============
function mergeProp(fcA, fcB, propName, keyB) {
  var listA = fcA.toList(n);
  var listB = fcB.toList(n);
  return ee.FeatureCollection(ee.List.sequence(0, n.subtract(1)).map(function(i) {
    var fa = ee.Feature(listA.get(i));
    var fb = ee.Feature(listB.get(i));
    var val = keyB ? fb.get(keyB) : ee.List(fb.toDictionary().values()).get(0);
    return fa.set(propName, val);
  }));
}

function mergePropMultiKey(fcA, fcB, propName, keysList, debugName) {
  var keys = ee.List(keysList);
  var listA = fcA.toList(n);
  var listB = fcB.toList(n);
  return ee.FeatureCollection(ee.List.sequence(0, n.subtract(1)).map(function(i) {
    var fa = ee.Feature(listA.get(i));
    var fb = ee.Feature(listB.get(i));
    var v0 = fb.get(keys.get(0));
    var v1 = ee.Algorithms.If(keys.size().gt(1), fb.get(keys.get(1)), null);
    var v2 = ee.Algorithms.If(keys.size().gt(2), fb.get(keys.get(2)), null);
    var val = ee.Algorithms.If(ee.Algorithms.IsEqual(v0, null),
      ee.Algorithms.If(ee.Algorithms.IsEqual(v1, null), v2, v1), v0);
    return fa.set(propName, val);
  }));
}

// ============== REDUCE AT GRID POINTS (identical formulas to Step 1) ==============

// ----- 150 m optical -----
var fc = s2Img.select(s2Bands).reduceRegions({ collection: pts150, reducer: ee.Reducer.median(), scale: SCALE_S2, maxPixelsPerRegion: 1e9, tileScale: TILE_SCALE });
var fcP10 = s2Img.select('ndvi_med').reduceRegions({ collection: pts150, reducer: ee.Reducer.percentile([10]), scale: SCALE_S2, maxPixelsPerRegion: 1e9, tileScale: TILE_SCALE });
fc = mergePropMultiKey(fc, fcP10, 'ndvi_p10', ['p10', 'ndvi_med_p10', 'ndvi_med']);

// low_ndvi_frac
var lowNdviBin = s2Img.select('ndvi_med').lt(LOW_NDVI_THRESH).multiply(1).toFloat();
var fcLowNdvi = lowNdviBin.reduceRegions({ collection: pts150, reducer: ee.Reducer.mean(), scale: SCALE_S2, maxPixelsPerRegion: 1e9, tileScale: TILE_SCALE });
fc = mergeProp(fc, fcLowNdvi, 'low_ndvi_frac', 'mean');

// wetness_freq
var fcWet = wetnessFreqImg.reduceRegions({ collection: pts150, reducer: ee.Reducer.mean(), scale: SCALE_S2, maxPixelsPerRegion: 1e9, tileScale: TILE_SCALE });
fc = mergePropMultiKey(fc, fcWet, 'wetness_freq', ['wetness_freq', 'mean']);

// water_persist
var fcWp = waterPersistImg.reduceRegions({ collection: pts150, reducer: ee.Reducer.mean(), scale: 30, maxPixelsPerRegion: 1e9, tileScale: TILE_SCALE });
fc = mergePropMultiKey(fc, fcWp, 'water_persist', ['mean', 'water_persist', 'occurrence']);

// ----- 40 m tight core: NBR2, BSI -----
var fc40nbr2 = s2Img.select('nbr2_med').reduceRegions({ collection: pts40, reducer: ee.Reducer.median().setOutputs(['nbr2_med_40']), scale: SCALE_S2, maxPixelsPerRegion: 1e9, tileScale: TILE_SCALE });
var fc40bsi  = s2Img.select('bsi_med').reduceRegions({  collection: pts40, reducer: ee.Reducer.median().setOutputs(['bsi_med_40']),  scale: SCALE_S2, maxPixelsPerRegion: 1e9, tileScale: TILE_SCALE });
fc = mergeProp(fc, fc40nbr2, 'nbr2_med_40', 'nbr2_med_40');
fc = mergeProp(fc, fc40bsi,  'bsi_med_40',  'bsi_med_40');

// ----- 75 m core: NDVI, BSI, NBR2 -----
var fc75ndvi = s2Img.select('ndvi_med').reduceRegions({ collection: pts75, reducer: ee.Reducer.median().setOutputs(['ndvi_med_75']), scale: SCALE_S2, maxPixelsPerRegion: 1e9, tileScale: TILE_SCALE });
var fc75bsi  = s2Img.select('bsi_med').reduceRegions({  collection: pts75, reducer: ee.Reducer.median().setOutputs(['bsi_med_75']),  scale: SCALE_S2, maxPixelsPerRegion: 1e9, tileScale: TILE_SCALE });
var fc75nbr2 = s2Img.select('nbr2_med').reduceRegions({ collection: pts75, reducer: ee.Reducer.median().setOutputs(['nbr2_med_75']), scale: SCALE_S2, maxPixelsPerRegion: 1e9, tileScale: TILE_SCALE });
fc = mergeProp(fc, fc75ndvi, 'ndvi_med_75', 'ndvi_med_75');
fc = mergeProp(fc, fc75bsi,  'bsi_med_75',  'bsi_med_75');
fc = mergeProp(fc, fc75nbr2, 'nbr2_med_75', 'nbr2_med_75');

// ----- 300 m: single NDVI -----
var fc300ndvi = s2Img.select('ndvi_med').reduceRegions({ collection: pts300, reducer: ee.Reducer.median().setOutputs(['ndvi_med_300']), scale: SCALE_S2, maxPixelsPerRegion: 1e9, tileScale: TILE_SCALE });
fc = mergeProp(fc, fc300ndvi, 'ndvi_med_300', 'ndvi_med_300');

// ----- Contrasts across radii -----
var NO_DATA = -9999;
function diff(a, b) {
  return ee.Algorithms.If(ee.Algorithms.IsEqual(a, null), NO_DATA,
    ee.Algorithms.If(ee.Algorithms.IsEqual(b, null), NO_DATA,
      ee.Number(a).subtract(ee.Number(b))));
}
fc = fc.map(function(f) {
  var n300  = f.get('ndvi_med_300');
  var n150  = f.get('ndvi_med');
  var n75   = f.get('ndvi_med_75');
  var b150  = f.get('bsi_med');
  var b75   = f.get('bsi_med_75');
  var b40   = f.get('bsi_med_40');
  var nb150 = f.get('nbr2_med');
  var nb75  = f.get('nbr2_med_75');
  var nb40  = f.get('nbr2_med_40');
  return f
    .set('ndvi_300_minus_150', diff(n300, n150))
    .set('ndvi_150_minus_75',  diff(n150, n75))
    .set('bsi_75_minus_150',   diff(b75,  b150))
    .set('bsi_75_minus_40',    diff(b75,  b40))
    .set('bsi_150_minus_40',   diff(b150, b40))
    .set('nbr2_75_minus_40',   diff(nb75,  nb40))
    .set('nbr2_150_minus_75',  diff(nb150, nb75))
    .set('nbr2_150_minus_40',  diff(nb150, nb40));
});

// ----- SAR 150 m (S1 GRD is already in dB — identical to Step 1) -----
var s1Col = ee.ImageCollection('COPERNICUS/S1_GRD')
  .filterDate(SCAN_START, SCAN_END)
  .filterBounds(GRID_POINTS)
  .filter(ee.Filter.eq('instrumentMode', 'IW'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
  .select(['VV','VH']);
print('S1 count', s1Col.size());
var s1Med = s1Col.mean();
var fcS1vv = s1Med.select('VV').reduceRegions(
  { collection: pts150, reducer: ee.Reducer.mean().setOutputs(['s1_vv_med_150m']), scale: SCALE_S1, maxPixelsPerRegion: 1e9, tileScale: TILE_SCALE });
var fcS1vh = s1Med.select('VH').reduceRegions(
  { collection: pts150, reducer: ee.Reducer.mean().setOutputs(['s1_vh_med_150m']), scale: SCALE_S1, maxPixelsPerRegion: 1e9, tileScale: TILE_SCALE });
fc = mergeProp(fc, fcS1vv, 's1_vv_med_150m', 's1_vv_med_150m');
fc = mergeProp(fc, fcS1vh, 's1_vh_med_150m', 's1_vh_med_150m');
fc = fc.map(function(f) {
  var vv = f.get('s1_vv_med_150m');
  var vh = f.get('s1_vh_med_150m');
  var ratio = ee.Algorithms.If(
    ee.Algorithms.IsEqual(vv, null), NO_DATA,
    ee.Algorithms.If(ee.Algorithms.IsEqual(vh, null), NO_DATA,
      ee.Number(vv).subtract(ee.Number(vh))));
  return f.set('s1_vv_vh_ratio_150m', ratio);
});

// ----- SAR 40 m -----
var fcS1vv40 = s1Med.select('VV').reduceRegions(
  { collection: pts40, reducer: ee.Reducer.mean().setOutputs(['s1_vv_med_40m']), scale: SCALE_S1, maxPixelsPerRegion: 1e9, tileScale: TILE_SCALE });
var fcS1vh40 = s1Med.select('VH').reduceRegions(
  { collection: pts40, reducer: ee.Reducer.mean().setOutputs(['s1_vh_med_40m']), scale: SCALE_S1, maxPixelsPerRegion: 1e9, tileScale: TILE_SCALE });
fc = mergeProp(fc, fcS1vv40, 's1_vv_med_40m', 's1_vv_med_40m');
fc = mergeProp(fc, fcS1vh40, 's1_vh_med_40m', 's1_vh_med_40m');
fc = fc.map(function(f) {
  var vv = f.get('s1_vv_med_40m');
  var vh = f.get('s1_vh_med_40m');
  var ratio = ee.Algorithms.If(
    ee.Algorithms.IsEqual(vv, null), NO_DATA,
    ee.Algorithms.If(ee.Algorithms.IsEqual(vh, null), NO_DATA,
      ee.Number(vv).subtract(ee.Number(vh))));
  return f.set('s1_vv_vh_ratio_40m', ratio);
});

// ----- Water distances (point) -----
var fcDist = ee.Image.cat([distPermWater, distSeasonalWater, distPermMasked, distSeasonalMasked]).reduceRegions({
  collection: GRID_POINTS, reducer: ee.Reducer.first(), scale: 30, maxPixelsPerRegion: 1e9, tileScale: TILE_SCALE
});
fc = ee.FeatureCollection(ee.List.sequence(0, n.subtract(1)).map(function(i) {
  var fa = ee.Feature(fc.toList(n).get(i));
  var fb = ee.Feature(fcDist.toList(n).get(i));
  return fa
    .set('dist_perm_water_m', fb.get('dist_perm_water_m'))
    .set('dist_seasonal_water_m', fb.get('dist_seasonal_water_m'));
}));

// ----- DEM (100 m) -----
var fcDem = demImg.reduceRegions({ collection: pts100, reducer: ee.Reducer.mean(), scale: 30, maxPixelsPerRegion: 1e9, tileScale: TILE_SCALE });
fc = ee.FeatureCollection(ee.List.sequence(0, n.subtract(1)).map(function(i) {
  var fa = ee.Feature(fc.toList(n).get(i));
  var fb = ee.Feature(fcDem.toList(n).get(i));
  return fa.set(fb.toDictionary());
}));

// ----- Land cover (150 m) -----
var fcLcMode = lcImg.select('lc_mode').reduceRegions({ collection: pts150, reducer: ee.Reducer.mode(), scale: 10, maxPixelsPerRegion: 1e9, tileScale: TILE_SCALE });
var fcLcFrac = lcImg.select(['lc_grass_frac','lc_wetland_frac','lc_cropland_frac','lc_tree_frac'])
  .reduceRegions({ collection: pts150, reducer: ee.Reducer.mean(), scale: 10, maxPixelsPerRegion: 1e9, tileScale: TILE_SCALE });
fc = mergePropMultiKey(fc, fcLcMode, 'lc_mode', ['lc_mode', 'mode', 'Map']);
fc = ee.FeatureCollection(ee.List.sequence(0, n.subtract(1)).map(function(i) {
  var fa = ee.Feature(fc.toList(n).get(i));
  var fb = ee.Feature(fcLcFrac.toList(n).get(i));
  return fa.set('lc_grass_frac', fb.get('lc_grass_frac'))
           .set('lc_wetland_frac', fb.get('lc_wetland_frac'))
           .set('lc_cropland_frac', fb.get('lc_cropland_frac'))
           .set('lc_tree_frac', fb.get('lc_tree_frac'));
}));

// ----- Add lon/lat in WGS84 degrees -----
fc = fc.map(function(f) {
  var pt = f.geometry().centroid(1).transform('EPSG:4326', 1);
  var coords = pt.coordinates();
  return f.set('lon', coords.get(0))
          .set('lat', coords.get(1));
});


// ============== EXPORT ==============
var exportColumns = [
  'grid_id', 'lon', 'lat',
  // 150 m primary optical
  'ndvi_med','ndre_med','savi_med','ndvi_p10','low_ndvi_frac',
  'ndmi_med','ndwi_med','mndwi_med','wetness_freq',
  'bsi_med','nbr2_med',
  // 75 m core
  'ndvi_med_75','bsi_med_75','nbr2_med_75',
  // 40 m tight core
  'nbr2_med_40','bsi_med_40',
  // 300 m NDVI
  'ndvi_med_300',
  // Contrast features
  'ndvi_300_minus_150','ndvi_150_minus_75',
  'bsi_75_minus_150','bsi_75_minus_40','bsi_150_minus_40',
  'nbr2_75_minus_40','nbr2_150_minus_75','nbr2_150_minus_40',
  // SAR 150 m
  's1_vv_med_150m','s1_vh_med_150m','s1_vv_vh_ratio_150m',
  // SAR 40 m
  's1_vv_med_40m','s1_vh_med_40m','s1_vv_vh_ratio_40m',
  // Water & terrain
  'dist_perm_water_m','dist_seasonal_water_m','water_persist',
  'elev_mean','slope_mean','tpi_mean','roughness_mean',
  // Land cover
  'lc_mode','lc_grass_frac','lc_wetland_frac','lc_cropland_frac','lc_tree_frac'
];

Export.table.toDrive({
  collection: fc,
  description: 'camp_scan_aoi',
  folder: 'GEEFinal',
  fileFormat: 'CSV',
  selectors: exportColumns
});

print('Scan table sample', fc.limit(3));
print('Total grid points', n);
