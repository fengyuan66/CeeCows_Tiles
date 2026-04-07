/**
 * STEP 1: Training data extraction (GEE)
 * Extracts buffered environmental footprints at labeled points for camp-likeness modeling.
 * Predictors and radii follow Docs/survey_footprints.md exactly.
 *
 * INPUT: FeatureCollection of points with property "label" (1 = camp, 0 = non-camp).
 * OUTPUT: CSV table exported to Drive (or Task list for batch export).
 */

// ============== CONFIGURATION ==============
var TRAIN_START = '2020-01-01';
var TRAIN_END   = '2024-12-31';
var BASELINE_START = '2017-01-01';  // For S1 anomaly baseline (same-season)
var BASELINE_END   = '2019-12-31';
var S2_CLOUD_THRESH = 30;
var LOW_NDVI_THRESH = 0.2;
var WETNESS_THRESH  = 0;      // NDWI or MNDWI > this for wetness_freq
var S1_ANOM_THRESH  = 0.5;    // dB; for sar_disturb_persist
var SCALE_S2 = 10;
var SCALE_S1 = 10;
var RADIUS_300 = 300;
var RADIUS_500 = 500;
var RADIUS_100 = 100;
var TILE_SCALE = 4;  // 2–16: more = faster (uses more parallel workers), higher quota use

// ---------- PASTE YOUR COORDINATES AND LABELS HERE ----------
// One row per point: [ longitude, latitude, label ]
// label: 1 = camp,  0 = non-camp
var PASTE_ROWS = [
  [32.58102654407659, 6.478459063207499, 0],
  [32.56205762461045, 6.644179128118676, 0],
  [32.5251475356802, 6.753730888740248, 0],
  [33.71825371878293, 6.6338446948188405, 0],
  [33.71821426659609, 6.615730200952261, 0],
  [33.661445314604165, 6.600124300844027, 0],
  [33.62531947379284, 6.687844076553372, 0],
  [32.214074499310726, 7.004335576553576, 0],
  [30.65716585107675, 7.294467710396375, 0],
  [30.638565499917288, 7.294218871164579, 0],
  [30.66268846159069, 7.480369314106149, 0],
  [30.664226837321852, 7.715118291938267, 0],
  [31.982172910339095, 7.768852144191925, 0],
  [31.617879796000825, 7.714387644287961, 0],
  [31.614007118812292, 7.817339751849664, 0],
  [31.526227480575795, 7.431122758380776, 0],
  [31.566983416399992, 6.206733601300863, 0],
  [31.577690627589867, 6.201705829650813, 0],
  [31.56577124692304, 6.238442562852143, 0],
  [31.83971385386397, 5.965801657281469, 0],
  [32.438567540612226, 7.145172808680282, 0],
  [32.52380540419697, 7.053596773646227, 0],
  [32.58062601711691, 7.003417155967096, 0],
  [35.42766170890654, 7.934589167025359, 0],
  [35.39772239321896, 7.972113396920995, 0],
  [35.35115216070565, 7.96750009632572, 0],
  [35.38054229425543, 8.050745544868178, 0],
  [35.20588085950396, 8.056864911276662, 0],
  [35.263129928717824, 8.0862740870031, 0],
  [35.290529667458706, 8.183648707997335, 0],
  [33.437653283874425, 10.140924183609066, 0],
  [33.35305976695167, 10.14618985293441, 0],
  [31.531024651182225, 8.501710613282185, 0],
  [31.45397213156978, 8.514335759705913, 0],
  [31.453135402728048, 8.55080114867517, 0],
  [31.474385355248028, 8.59714516870145, 0],
  [31.473055612383728, 8.599268826721572, 0],
  [32.57715068560127, 6.997145214123063, 0],
  [32.58099465205081, 6.997091553695636, 0],
  [32.58594599509214, 7.000029286729152, 0],
  [32.58251276755308, 7.00047653881433, 0],
  [32.576332957982764, 7.00222294761285, 0],
  [30.725920384382352, 7.336514541082396, 0],
  [30.741155331586942, 7.3330668431133565, 0],
  [30.71643247618841, 7.38057250852452, 0],
  [30.701377059460143, 7.446688376339911, 0],
  [30.69146073065537, 7.446875040484166, 0],
  [30.61365959371228, 7.45314673082581, 0],
  [30.579613518898853, 7.4959995950677465, 0],
  [30.619693932065122, 7.52827014856757, 0],
  [31.58634402428539, 6.221243397929907, 0],
  [31.582875272311053, 6.1682341066373185, 0],
  [31.55806622650243, 6.194620340836848, 0],
  [32.43454080054927, 8.22360844116983, 0],
  [32.3948144071844, 8.233965203990078, 0],
  [32.64047594776029, 7.809577141763039, 0],
  [32.610707962652704, 7.809583752762183, 0],
  [32.57311119105149, 7.814551558487136, 0],
  [32.97558121887686, 7.718262876386527, 0],
  [32.98287367466126, 7.727953972278786, 0],
  [32.982800219280485, 7.7098672964491834, 0],
  [32.96878542480279, 7.71235285501418, 0],
  [32.96893562850762, 7.722915182564019, 0],
  [32.96155082764804, 7.717745947997406, 0],
  [32.93500652768149, 7.722647769074928, 0],
  [33.07952538529571, 7.729828587444071, 0],
  [33.09016622753137, 7.7252509736721855, 0],
  [33.08409370632165, 7.724379192911191, 0],
  [33.08678298106471, 7.7345796938494065, 0],
  [33.08807044139186, 7.730965061264774, 0],
  [33.08201937785426, 7.73934245654964, 0],
  [33.7748760251533, 7.440701816567574, 0],
  [33.71989694240298, 7.451123030259894, 0],
  [34.719560042816596, 6.077739437044288, 0],
  [34.664120119017404, 6.077730458980055, 0],
  [34.63521892553482, 6.071283491675461, 0],
  [34.61095716017815, 6.082077191252412, 0],
  [34.64499406172679, 6.104818627375957, 0]
];





var LABELED_POINTS = ee.FeatureCollection(PASTE_ROWS.map(function(row) {
  return ee.Feature(ee.Geometry.Point([row[0], row[1]]), { label: row[2] });
}));
// -------------------------------------------------------------------

// ============== SENTINEL-2 INDICES (300 m) ==============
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

// S2 single composite for median/p10/fraction (training period)
var s2Img = getS2Composite(TRAIN_START, TRAIN_END)
  .select(['ndvi','ndre','savi','ndmi','ndwi','mndwi','bsi','nbr2'],
          ['ndvi_med','ndre_med','savi_med','ndmi_med','ndwi_med','mndwi_med','bsi_med','nbr2_med']);
var s2Bands = ['ndvi_med','ndre_med','savi_med','ndmi_med','ndwi_med','mndwi_med','bsi_med','nbr2_med'];

// Wetness over time: fraction of dates where NDWI or MNDWI > threshold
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
var wetnessFreqImg = getWetnessFreq(TRAIN_START, TRAIN_END);

// ============== SENTINEL-1 (500 m) ==============
// Use both orbits (no orbit filter) so we get coverage in regions where only one pass exists.
function getS1Composite(start, end, bounds) {
  var col = ee.ImageCollection('COPERNICUS/S1_GRD')
    .filterDate(start, end)
    .filterBounds(bounds)
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
    .filter(ee.Filter.eq('instrumentMode', 'IW'))
    .select(['VV','VH']);
  return col.median();
}

// Add epsilon to avoid log(0)=-Inf which masks VV/VH in low-backscatter areas
function toDb(img) {
  return ee.Image(10).multiply(img.max(1e-10).log10());
}

var s1Bounds = LABELED_POINTS.geometry().bounds();
var s1Current = getS1Composite(TRAIN_START, TRAIN_END, s1Bounds);
var s1Baseline = getS1Composite(BASELINE_START, BASELINE_END, s1Bounds);

var s1CurrentDb = toDb(s1Current);
var s1BaselineDb = toDb(s1Baseline);

var vvMed = s1CurrentDb.select('VV').rename('s1_vv_med');
var vhMed = s1CurrentDb.select('VH').rename('s1_vh_med');
var ratioCurrent = s1Current.select('VV').divide(s1Current.select('VH'));
var ratioBaseline = s1Baseline.select('VV').divide(s1Baseline.select('VH'));
var ratioCurrentDb = toDb(ratioCurrent).rename('s1_vv_vh_ratio');
var vvAnom = s1CurrentDb.select('VV').subtract(s1BaselineDb.select('VV')).rename('s1_vv_anom');
var vhAnom = s1CurrentDb.select('VH').subtract(s1BaselineDb.select('VH')).rename('s1_vh_anom');
var ratioAnom = ratioCurrentDb.subtract(toDb(ratioBaseline)).rename('s1_ratio_anom');

// SAR disturb persistence: fraction of time windows where anomaly > threshold (simplified: use single current vs baseline)
// Full version would loop over multiple windows; here we output the single-window anomaly and a placeholder or same value
var sarDisturbPersist = vvAnom.abs().max(vhAnom.abs()).gt(S1_ANOM_THRESH).multiply(1).rename('sar_disturb_persist');

var s1Img = ee.Image.cat([vvMed, vhMed, ratioCurrentDb, vvAnom, vhAnom, ratioAnom, sarDisturbPersist]);

// ============== JRC GSW WATER (0 m distance, 300 m water_persist) ==============
var gsw = ee.Image('JRC/GSW1_4/GlobalSurfaceWater');
var occurrence = gsw.select('occurrence');
var seasonality = gsw.select('seasonality');
var recurrence = gsw.select('recurrence');

// Permanent water: high occurrence (e.g. >99%). Kernel radius must fit GEE 512-pixel limit (~7.5 km at 30m).
var DIST_KERNEL = ee.Kernel.euclidean(7500, 'meters');
var permWater1 = occurrence.gte(99).unmask(0);  // 1 at water, 0 elsewhere
var distPermWaterRaw = permWater1.distance(DIST_KERNEL).rename('dist_perm_water_m');
var distPermWater = distPermWaterRaw.unmask(99999);  // beyond 7.5 km -> 99999
var distPermMasked = distPermWaterRaw.mask().not().unmask(0).rename('dist_perm_masked');  // 1 = beyond range

// Seasonal water: any recurrence or seasonality
var seasonalWater1 = recurrence.gt(0).or(seasonality.gt(0)).unmask(0);
var distSeasonalWaterRaw = seasonalWater1.distance(DIST_KERNEL).rename('dist_seasonal_water_m');
var distSeasonalWater = distSeasonalWaterRaw.unmask(99999);
var distSeasonalMasked = distSeasonalWaterRaw.mask().not().unmask(0).rename('dist_seasonal_masked');

// Water persistence in buffer: mean occurrence in 300m (0-100 scale). Unmask so no nulls.
var waterPersistImg = occurrence.rename('water_persist').unmask(0);

// ============== DEM (100 m) ==============
// GLO30 is an ImageCollection; mosaic to get one global DEM
var dem = ee.ImageCollection('COPERNICUS/DEM/GLO30').mosaic().select('DEM');
var slope = ee.Terrain.slope(dem);
var tpi = dem.subtract(dem.focal_mean(3, 'circle', 'meters'));
var roughness = dem.reduceNeighborhood({
  reducer: ee.Reducer.stdDev(),
  kernel: ee.Kernel.circle(3, 'meters')
}).multiply(2);  // approximate TRI-style

var elevMean = dem.rename('elev_mean');
var slopeMean = slope.rename('slope_mean');
var tpiMean = tpi.rename('tpi_mean');
var roughnessMean = roughness.rename('roughness_mean');
var demImg = ee.Image.cat([elevMean, slopeMean, tpiMean, roughnessMean]);

// ============== LAND COVER ESA WorldCover (300 m) ==============
// Class values: 10=Tree, 20=Shrubland, 30=Grassland, 40=Cropland, 50=Built-up, 60=Bare, 70=Snow, 80=Water, 90=Wetland, 95=Mangroves, 100=Moss
var lc = ee.ImageCollection('ESA/WorldCover/v100').first().select('Map');
var lcTree = lc.eq(10);
var lcGrass = lc.eq(30);
var lcWetland = lc.eq(90).add(lc.eq(95));
var lcCropland = lc.eq(40);
var lcMode = lc.rename('lc_mode');
var lcGrassFrac = lcGrass.rename('lc_grass_frac');
var lcWetlandFrac = lcWetland.rename('lc_wetland_frac');
var lcCroplandFrac = lcCropland.rename('lc_cropland_frac');
var lcTreeFrac = lcTree.rename('lc_tree_frac');
var lcImg = ee.Image.cat([lcMode, lcGrassFrac, lcWetlandFrac, lcCroplandFrac, lcTreeFrac]);

// ============== REDUCE AT POINTS (batch: all points at once = faster) ==============
// Task time is from these calculations; export to Asset is quick. We use reduceRegions
// (one call per layer) + tileScale so GEE processes all points in batch with more workers.
var pts300 = LABELED_POINTS.map(function(f) { return ee.Feature(f.geometry().buffer(RADIUS_300), f.toDictionary()); });
var pts500 = LABELED_POINTS.map(function(f) { return ee.Feature(f.geometry().buffer(RADIUS_500), f.toDictionary()); });
var pts100 = LABELED_POINTS.map(function(f) { return ee.Feature(f.geometry().buffer(RADIUS_100), f.toDictionary()); });
var n = LABELED_POINTS.size();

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

// Merge one property with fallback to first reducer value, and set debug_*_why when null.
function mergePropWithDebug(fcA, fcB, propName, keyB, debugName) {
  var listA = fcA.toList(n);
  var listB = fcB.toList(n);
  return ee.FeatureCollection(ee.List.sequence(0, n.subtract(1)).map(function(i) {
    var fa = ee.Feature(listA.get(i));
    var fb = ee.Feature(listB.get(i));
    var dict = fb.toDictionary();
    var val = keyB ? fb.get(keyB) : ee.List(dict.values()).get(0);
    var valFallback = ee.List(dict.values()).get(0);
    var finalVal = ee.Algorithms.If(ee.Algorithms.IsEqual(val, null), valFallback, val);
    var why = ee.Algorithms.If(ee.Algorithms.IsEqual(val, null), 'null_or_key_mismatch', 'ok');
    return fa.set(propName, finalVal).set(debugName, why);
  }));
}

// Merge one property trying multiple keys (GEE reducer output keys can vary).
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
    var why = ee.Algorithms.If(ee.Algorithms.IsEqual(val, null), 'null_all_keys_tried', 'ok');
    return fa.set(propName, val).set(debugName, why);
  }));
}

// 300 m: S2 medians (one reduceRegions)
var fc = s2Img.select(s2Bands).reduceRegions({
  collection: pts300,
  reducer: ee.Reducer.median(),
  scale: SCALE_S2,
  maxPixelsPerRegion: 1e9,
  tileScale: TILE_SCALE
});

// 300 m: ndvi_p10 (percentile reducer outputs 'p10' by default)
var fcP10 = s2Img.select('ndvi_med').reduceRegions({
  collection: pts300,
  reducer: ee.Reducer.percentile([10]),
  scale: SCALE_S2,
  maxPixelsPerRegion: 1e9,
  tileScale: TILE_SCALE
});
fc = mergePropMultiKey(fc, fcP10, 'ndvi_p10', ['p10', 'ndvi_med_p10', 'ndvi_med'], 'debug_ndvi_p10_why');

// 300 m: low_ndvi_frac (fraction of pixels with NDVI < 0.2). Mean reducer outputs key 'mean'.
var lowNdviBinary = s2Img.select('ndvi_med').lt(LOW_NDVI_THRESH).multiply(1).toFloat().rename('low_ndvi_frac');
var fcLow = lowNdviBinary.reduceRegions({
  collection: pts300,
  reducer: ee.Reducer.mean(),
  scale: SCALE_S2,
  maxPixelsPerRegion: 1e9,
  tileScale: TILE_SCALE
});
fc = mergePropMultiKey(fc, fcLow, 'low_ndvi_frac', ['mean', 'low_ndvi_frac', 'ndvi_med'], 'debug_low_ndvi_frac_why');
var fcWet = wetnessFreqImg.reduceRegions({
  collection: pts300,
  reducer: ee.Reducer.mean(),
  scale: SCALE_S2,
  maxPixelsPerRegion: 1e9,
  tileScale: TILE_SCALE
});
fc = mergePropMultiKey(fc, fcWet, 'wetness_freq', ['wetness_freq', 'mean'], 'debug_wetness_freq_why');

// 300 m: water_persist (with debug)
var fcWp = waterPersistImg.reduceRegions({
  collection: pts300,
  reducer: ee.Reducer.mean(),
  scale: 30,
  maxPixelsPerRegion: 1e9,
  tileScale: TILE_SCALE
});
fc = mergePropMultiKey(fc, fcWp, 'water_persist', ['water_persist', 'occurrence'], 'debug_water_persist_why');

// 500 m: S1 (with debug: no coverage or masked -> debug_s1_why)
var fcS1 = s1Img.reduceRegions({
  collection: pts500,
  reducer: ee.Reducer.median(),
  scale: SCALE_S1,
  maxPixelsPerRegion: 1e9,
  tileScale: TILE_SCALE
});
fc = ee.FeatureCollection(ee.List.sequence(0, n.subtract(1)).map(function(i) {
  var fa = ee.Feature(fc.toList(n).get(i));
  var fb = ee.Feature(fcS1.toList(n).get(i));
  var updated = fa.set(fb.toDictionary());
  var s1Why = ee.Algorithms.If(ee.Algorithms.IsEqual(updated.get('s1_vv_med'), null), 'no_s1_coverage_or_masked', 'ok');
  return updated.set('debug_s1_why', s1Why);
}));

// Point: water distances (unmasked so we get 99999 beyond 7.5 km); debug = why null or beyond range
var fcDist = ee.Image.cat([distPermWater, distSeasonalWater, distPermMasked, distSeasonalMasked]).reduceRegions({
  collection: LABELED_POINTS,
  reducer: ee.Reducer.first(),
  scale: 30,
  maxPixelsPerRegion: 1e9,
  tileScale: TILE_SCALE
});
fc = ee.FeatureCollection(ee.List.sequence(0, n.subtract(1)).map(function(i) {
  var fa = ee.Feature(fc.toList(n).get(i));
  var fb = ee.Feature(fcDist.toList(n).get(i));
  var permM = ee.Number(fb.get('dist_perm_masked')).eq(1);
  var seasonM = ee.Number(fb.get('dist_seasonal_masked')).eq(1);
  var permWhy = ee.Algorithms.If(permM, 'beyond_7.5km_filled_99999', 'ok');
  var seasonWhy = ee.Algorithms.If(seasonM, 'beyond_7.5km_filled_99999', 'ok');
  return fa
    .set('dist_perm_water_m', fb.get('dist_perm_water_m'))
    .set('dist_seasonal_water_m', fb.get('dist_seasonal_water_m'))
    .set('debug_dist_perm_water_m_why', permWhy)
    .set('debug_dist_seasonal_water_m_why', seasonWhy);
}));

// 100 m: DEM
var fcDem = demImg.reduceRegions({
  collection: pts100,
  reducer: ee.Reducer.mean(),
  scale: 30,
  maxPixelsPerRegion: 1e9,
  tileScale: TILE_SCALE
});
fc = ee.FeatureCollection(ee.List.sequence(0, n.subtract(1)).map(function(i) {
  var fa = ee.Feature(fc.toList(n).get(i));
  var fb = ee.Feature(fcDem.toList(n).get(i));
  return fa.set(fb.toDictionary());
}));

// 300 m: land cover (mode + fraction means)
var fcLcMode = lcImg.select('lc_mode').reduceRegions({
  collection: pts300,
  reducer: ee.Reducer.mode(),
  scale: 10,
  maxPixelsPerRegion: 1e9,
  tileScale: TILE_SCALE
});
var lcFrac = lcImg.select(['lc_grass_frac','lc_wetland_frac','lc_cropland_frac','lc_tree_frac']);
var fcLcFrac = lcFrac.reduceRegions({
  collection: pts300,
  reducer: ee.Reducer.mean(),
  scale: 10,
  maxPixelsPerRegion: 1e9,
  tileScale: TILE_SCALE
});
fc = mergePropMultiKey(fc, fcLcMode, 'lc_mode', ['lc_mode', 'mode', 'Map'], 'debug_lc_mode_why');
fc = ee.FeatureCollection(ee.List.sequence(0, n.subtract(1)).map(function(i) {
  var fa = ee.Feature(fc.toList(n).get(i));
  var fb = ee.Feature(fcLcFrac.toList(n).get(i));
  return fa.set('lc_grass_frac', fb.get('lc_grass_frac')).set('lc_wetland_frac', fb.get('lc_wetland_frac'))
    .set('lc_cropland_frac', fb.get('lc_cropland_frac')).set('lc_tree_frac', fb.get('lc_tree_frac'));
}));

var trainingTable = fc;

// ============== EXPORT (choose one) ==============
var exportColumns = [
  'label',
  'ndvi_med','ndre_med','savi_med','ndvi_p10','low_ndvi_frac',
  'ndmi_med','ndwi_med','mndwi_med','wetness_freq',
  'bsi_med','nbr2_med',
  's1_vv_med','s1_vh_med','s1_vv_vh_ratio','s1_vv_anom','s1_vh_anom','s1_ratio_anom','sar_disturb_persist',
  'dist_perm_water_m','dist_seasonal_water_m','water_persist',
  'elev_mean','slope_mean','tpi_mean','roughness_mean',
  'lc_mode','lc_grass_frac','lc_wetland_frac','lc_cropland_frac','lc_tree_frac',
  'debug_ndvi_p10_why','debug_low_ndvi_frac_why','debug_wetness_freq_why','debug_s1_why','debug_dist_perm_water_m_why','debug_dist_seasonal_water_m_why','debug_water_persist_why','debug_lc_mode_why'
];

// --- Export to Google Drive (CSV)
// Run the script, then run the "camp_training_footprints" task in the Tasks tab.
// The CSV will appear in your Drive folder.
Export.table.toDrive({
  collection: trainingTable,
  description: 'camp_training_footprints',
  folder: 'GEEFinal',
  fileFormat: 'CSV',
  selectors: exportColumns
});

// --- Option A (Asset): Export to GEE Asset instead - uncomment below and comment out above
// Export.table.toAsset({
//   collection: trainingTable,
//   description: 'camp_training_footprints',
//   assetId: 'users/fengyuan66/camp_training_footprints'
// });

// --- Option C: Export to Google Cloud Storage (needs a GCS bucket; often fast)
// Export.table.toCloudStorage({
//   collection: trainingTable,
//   description: 'camp_training_footprints',
//   bucket: 'your-gcs-bucket-name',
//   fileNamePrefix: 'GEEFinal/camp_training_footprints',
//   fileFormat: 'CSV',
//   selectors: exportColumns
// });

print('Training table sample', trainingTable.limit(3));
print('Total points', trainingTable.size());
Map.addLayer(LABELED_POINTS, { color: 'blue' }, 'Labeled points');


