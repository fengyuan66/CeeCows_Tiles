/**
 * STEP 1: Training data extraction (GEE)
 * Extracts buffered environmental footprints at labeled points for camp-likeness modeling.
 * Predictors and radii follow Docs/survey_footprints.md exactly.
 *
 * INPUT: FeatureCollection of points with property "label" (1 = camp, 0 = non-camp).
 * OUTPUT: CSV table exported to Drive (or Task list for batch export).
 */

// ============== CONFIGURATION ==============
var TRAIN_START = '2024-04-25';
var TRAIN_END   = '2024-12-30';
var S2_CLOUD_THRESH = 30;
var LOW_NDVI_THRESH = 0.2;
var WETNESS_THRESH  = 0;      // NDWI or MNDWI > this for wetness_freq
var SCALE_S2 = 10;
var SCALE_S1 = 10;
/** GSW distance(): metric CRS + coarse scale — see gee_raster_export.py */
var DIST_WATER_COMPUTE_SCALE_M = 50;
var PROJ_DIST_METRIC = ee.Projection('EPSG:3857');
var RADIUS_40  = 40;   // tight core (NBR2/BSI/SAR fine-scale)
var RADIUS_75  = 75;   // core (NDVI/BSI/NBR2)
var RADIUS_150 = 150;  // primary optical + SAR
var RADIUS_300 = 300;  // single NDVI for 300−150 contrast
var RADIUS_100 = 100;
var TILE_SCALE = 4;  // 2–16: more = faster (uses more parallel workers), higher quota use

// ---------- PASTE YOUR COORDINATES AND LABELS HERE ----------
// One row per point: [ longitude, latitude, label ]
// label: 1 = camp,  0 = non-camp
var PASTE_ROWS = [
  [ 33.011759549027026, 6.8724036355998885, 1 ],
  [ 33.017851095491714, 6.858713275798281, 1 ],
  [ 33.01104468982887, 6.856154811257367, 1 ],
  [ 33.00702548330767, 6.856917319109291, 1 ],
  [ 33.01597572583451, 6.852576495348187, 1 ],
  [ 33.031981125293576, 6.856686448508341, 1 ],
  [ 33.04936852258993, 6.865918135622805, 1 ],
  [ 33.04988250428905, 6.87687214167421, 1 ],
  [ 33.04776678211024, 6.87843888965782, 1 ],
  [ 33.082752481543615, 6.872780126969339, 1 ],
  [ 33.06879354024536, 6.8253642075512655, 1 ],
  [ 33.068380879826606, 6.825996554521403, 1 ],
  [ 33.069191356564886, 6.791107258138472, 1 ],
  [ 33.047919222236835, 6.766824612260794, 1 ],
  [ 33.0503454809427, 6.766693413129806, 1 ],
  [ 33.039778584385424, 6.767949494521935, 1 ],
  [ 33.06491977709783, 6.823359255347291, 1 ],
  [ 32.89955595155126, 6.641001126929114, 1 ],
  [ 32.75182538360795, 6.612094053673037, 1 ],
  [ 32.752442291681376, 6.61158382688896, 1 ],
  [ 32.75432589342751, 6.612872889018419, 1 ],
  [ 32.74330962624444, 6.603465205090495, 1 ],
  [ 32.73487833175407, 6.604628264428353, 1 ],
  [ 33.02778806341714, 7.715916689166367, 1 ],
  [ 33.02569003482073, 7.720079698608667, 1 ],
  [ 32.09881196179301, 8.167124896789748, 1 ],
  [ 32.10516893734421, 8.171205657374593, 1 ],
  [ 32.103910294994186, 8.173799690363218, 1 ],
  [ 32.097979658356515, 8.17224759825621, 1 ],
  [ 32.09840344738087, 8.171913071679368, 1 ],
  [ 32.09839271854481, 8.171549340083105, 1 ],
  [ 32.0989318425568, 8.17230866260108, 1 ],
  [ 32.09923469291835, 8.172791914680397, 1 ],
  [ 32.099917583523414, 8.174219341202798, 1 ],
  [ 32.08241207528532, 8.136438343600807, 1 ],
  [ 32.0810635680743, 8.138296215309133, 1 ],
  [ 32.08054321117449, 8.13953061402364, 1 ],
  [ 32.08075458672947, 8.141565031672252, 1 ],
  [ 32.0814374844096, 8.14214836794347, 1 ],
  [ 32.08464125810469, 8.143030264123386, 1 ],
  [ 32.08333824014129, 8.143109629509217, 1 ],
  [ 32.08221975898208, 8.142918457563846, 1 ],
  [ 32.085500164771844, 8.143860068873765, 1 ],
  [ 32.0880068589137, 8.143265476249807, 1 ],
  [ 32.09119866037, 8.139533401202751, 1 ],
  [ 32.28668357433294, 8.120365028172078, 1 ],
  [ 31.887342791209083, 8.33066379318355, 1 ],
  [ 31.887804530376105, 8.331501396997494, 1 ],
  [ 31.888314160989093, 8.320616500639913, 1 ],
  [ 31.890828500817474, 8.30897267034444, 1 ],
  [ 31.392954671885963, 7.1534718002142235, 1 ],
  [ 31.70537812491477, 7.777402528087295, 1 ],
  [ 31.698011631378524, 7.769619350148175, 1 ],
  [ 31.69830705449921, 7.768127907274836, 1 ],
  [ 31.698554306162876, 7.767414354949436, 1 ],
  [ 31.697837347574897, 7.766148035415169, 1 ],
  [ 31.700272026996405, 7.765305195427985, 1 ],
  [ 31.702027342548515, 7.765344591741295, 1 ],
  [ 31.700259417008272, 7.761479320049431, 1 ],
  [ 31.69602955843499, 7.757536691886927, 1 ],
  [ 31.696993725280436, 7.756516282720081, 1 ],
  [ 31.697843985538157, 7.756075109552733, 1 ],
  [ 31.879317683853674, 7.7941930623042435, 1 ],
  [ 31.881955208286215, 7.793345727629852, 1 ],
  [ 31.88192570398705, 7.792980330151309, 1 ],
  [ 31.881175988107472, 7.797202222489867, 1 ],
  [ 31.87940266945595, 7.783629047752858, 1 ],
  [ 31.840678556417732, 7.985296700147981, 1 ],
  [ 31.836989531066415, 7.9833872467688645, 1 ],
  [ 31.850765238002428, 7.988865617319865, 1 ],
  [ 31.853116903084775, 7.990184932999446, 1 ],
  [ 31.84227711375599, 7.998371738050724, 1 ],
  [ 31.84478138254397, 7.998673885402462, 1 ],
  [ 31.845987325105582, 7.998513218556023, 1 ]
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

// Add epsilon to avoid log(0)=-Inf which masks VV/VH in low-backscatter areas
function toDb(img) {
  return ee.Image(10).multiply(img.max(1e-10).log10());
}

var s1Bounds = LABELED_POINTS.geometry().bounds();

// ============== JRC GSW WATER (0 m distance, 300 m water_persist) ==============
var gsw = ee.Image('JRC/GSW1_4/GlobalSurfaceWater');
var occurrence = gsw.select('occurrence');
var seasonality = gsw.select('seasonality');
var recurrence = gsw.select('recurrence');

// Permanent water: high occurrence (e.g. >99%). Distance on 30 m grid avoids 512-px kernel error at 10 m export.
var DIST_KERNEL = ee.Kernel.euclidean(7500, 'meters');
var projS2 = s2Img.select(0).projection();
var permWater1 = occurrence.gte(99).unmask(0);  // 1 at water, 0 elsewhere
var seasonalWater1 = recurrence.gt(0).or(seasonality.gt(0)).unmask(0);
var permCoarse = permWater1.reproject({ crs: PROJ_DIST_METRIC, scale: DIST_WATER_COMPUTE_SCALE_M });
var seasonalCoarse = seasonalWater1.reproject({ crs: PROJ_DIST_METRIC, scale: DIST_WATER_COMPUTE_SCALE_M });
var distPermWaterRaw = permCoarse.distance(DIST_KERNEL).rename('dist_perm_water_m');
var distSeasonalWaterRaw = seasonalCoarse.distance(DIST_KERNEL).rename('dist_seasonal_water_m');
var distPermWater = distPermWaterRaw.unmask(99999).reproject({ crs: projS2, scale: SCALE_S2 });  // beyond 7.5 km -> 99999
var distPermMasked = distPermWaterRaw.mask().not().unmask(0).reproject({ crs: projS2, scale: SCALE_S2 }).rename('dist_perm_masked');  // 1 = beyond range
var distSeasonalWater = distSeasonalWaterRaw.unmask(99999).reproject({ crs: projS2, scale: SCALE_S2 });
var distSeasonalMasked = distSeasonalWaterRaw.mask().not().unmask(0).reproject({ crs: projS2, scale: SCALE_S2 }).rename('dist_seasonal_masked');

// Water persistence in buffer: mean occurrence in 300m (0-100 scale). Unmask so no nulls.
var waterPersistImg = occurrence.rename('water_persist').unmask(0);

// ============== DEM (100 m) ==============
// GLO30 is an ImageCollection; mosaic to get one global DEM. ~30 m pixels.
// TPI and roughness use ~90 m kernel so they operate across multiple pixels (not collapse to ~0)
var dem = ee.ImageCollection('COPERNICUS/DEM/GLO30').mosaic().select('DEM');
var slope = ee.Terrain.slope(dem);
var DEM_KERNEL_M = 90;  // ~3 pixels at 30 m
var tpi = dem.subtract(dem.focal_mean(DEM_KERNEL_M, 'circle', 'meters'));
var roughness = dem.reduceNeighborhood({
  reducer: ee.Reducer.stdDev(),
  kernel: ee.Kernel.circle(DEM_KERNEL_M, 'meters')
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

// ============== REDUCE AT POINTS (batch) ==============
// 75 m core (NDVI/BSI only), 150 m primary (most optical), 300 m single NDVI for contrast. SAR 150 m only.
var pts40  = LABELED_POINTS.map(function(f) { return ee.Feature(f.geometry().buffer(RADIUS_40),  f.toDictionary()); });
var pts75  = LABELED_POINTS.map(function(f) { return ee.Feature(f.geometry().buffer(RADIUS_75),  f.toDictionary()); });
var pts150 = LABELED_POINTS.map(function(f) { return ee.Feature(f.geometry().buffer(RADIUS_150), f.toDictionary()); });
var pts300 = LABELED_POINTS.map(function(f) { return ee.Feature(f.geometry().buffer(RADIUS_300), f.toDictionary()); });
var pts100 = LABELED_POINTS.map(function(f) { return ee.Feature(f.geometry().buffer(RADIUS_100), f.toDictionary()); });
var n = LABELED_POINTS.size();

// Reliable low_ndvi_frac = mean(NDVI < threshold): Reducer.mean() outputs key 'mean'. No multi-key guessing.
function lowNdviFracAt(fcIn, pts, scale, propName) {
  var binary = s2Img.select('ndvi_med').lt(LOW_NDVI_THRESH).multiply(1).toFloat();
  var reduced = binary.reduceRegions({
    collection: pts,
    reducer: ee.Reducer.mean(),
    scale: scale,
    maxPixelsPerRegion: 1e9,
    tileScale: TILE_SCALE
  });
  return mergeProp(fcIn, reduced, propName, 'mean');
}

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

// ----- 150 m: primary optical (all S2 indices + low_ndvi_frac + wetness + water_persist) -----
var fc = s2Img.select(s2Bands).reduceRegions({ collection: pts150, reducer: ee.Reducer.median(), scale: SCALE_S2, maxPixelsPerRegion: 1e9, tileScale: TILE_SCALE });
var fcP10 = s2Img.select('ndvi_med').reduceRegions({ collection: pts150, reducer: ee.Reducer.percentile([10]), scale: SCALE_S2, maxPixelsPerRegion: 1e9, tileScale: TILE_SCALE });
fc = mergePropMultiKey(fc, fcP10, 'ndvi_p10', ['p10', 'ndvi_med_p10', 'ndvi_med'], 'debug_ndvi_p10_why');
fc = lowNdviFracAt(fc, pts150, SCALE_S2, 'low_ndvi_frac');
fc = fc.map(function(f) { return f.set('debug_low_ndvi_frac_why', 'ok'); });
var fcWet = wetnessFreqImg.reduceRegions({ collection: pts150, reducer: ee.Reducer.mean(), scale: SCALE_S2, maxPixelsPerRegion: 1e9, tileScale: TILE_SCALE });
fc = mergePropMultiKey(fc, fcWet, 'wetness_freq', ['wetness_freq', 'mean'], 'debug_wetness_freq_why');
var fcWp = waterPersistImg.reduceRegions({ collection: pts150, reducer: ee.Reducer.mean(), scale: 30, maxPixelsPerRegion: 1e9, tileScale: TILE_SCALE });
fc = mergePropMultiKey(fc, fcWp, 'water_persist', ['mean', 'water_persist', 'occurrence'], 'debug_water_persist_why');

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

// ----- 300 m: single NDVI layer only (for 300−150 contrast) -----
var r300ndvi = ee.Reducer.median().setOutputs(['ndvi_med_300']);
var fc300ndvi = s2Img.select('ndvi_med').reduceRegions({ collection: pts300, reducer: r300ndvi, scale: SCALE_S2, maxPixelsPerRegion: 1e9, tileScale: TILE_SCALE });
fc = mergeProp(fc, fc300ndvi, 'ndvi_med_300', 'ndvi_med_300');

// Contrasts across radii (use -9999 when any input is null)
var NO_DATA = -9999;
function diff(a, b) {
  return ee.Algorithms.If(ee.Algorithms.IsEqual(a, null), NO_DATA,
    ee.Algorithms.If(ee.Algorithms.IsEqual(b, null), NO_DATA,
      ee.Number(a).subtract(ee.Number(b))));
}
fc = fc.map(function(f) {
  var n300 = f.get('ndvi_med_300');
  var n150 = f.get('ndvi_med');
  var n75  = f.get('ndvi_med_75');
  var b150 = f.get('bsi_med');
  var b75  = f.get('bsi_med_75');
  var b40  = f.get('bsi_med_40');
  var nb150 = f.get('nbr2_med');
  var nb75  = f.get('nbr2_med_75');
  var nb40  = f.get('nbr2_med_40');
  return f
    // NDVI contrasts
    .set('ndvi_300_minus_150', diff(n300, n150))
    .set('ndvi_150_minus_75',  diff(n150, n75))
    // BSI contrasts
    .set('bsi_75_minus_150',   diff(b75,  b150))
    .set('bsi_75_minus_40',    diff(b75,  b40))
    .set('bsi_150_minus_40',   diff(b150, b40))
    // NBR2 contrasts
    .set('nbr2_75_minus_40',   diff(nb75,  nb40))
    .set('nbr2_150_minus_75',  diff(nb150, nb75))
    .set('nbr2_150_minus_40',  diff(nb150, nb40));
});

// ----- SAR 150 m only: median VV, VH, ratio (no anomalies, no 500 m) -----
// Reduce RAW LINEAR composite first, then convert to dB in feature properties.
// This avoids projection/masking issues from toDb on the image composite.
var s1Col = ee.ImageCollection('COPERNICUS/S1_GRD')
  .filterDate(TRAIN_START, TRAIN_END)
  .filterBounds(LABELED_POINTS)
  .filter(ee.Filter.eq('instrumentMode', 'IW'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
  .select(['VV','VH']);
print('S1 count', s1Col.size());
// S1 GRD values are ALREADY in dB — no toDb conversion needed
var s1Med = s1Col.mean();  // mean composite (already dB)
var fcS1vv = s1Med.select('VV').reduceRegions(
  { collection: pts150, reducer: ee.Reducer.mean().setOutputs(['s1_vv_med_150m']), scale: SCALE_S1, maxPixelsPerRegion: 1e9, tileScale: TILE_SCALE });
var fcS1vh = s1Med.select('VH').reduceRegions(
  { collection: pts150, reducer: ee.Reducer.mean().setOutputs(['s1_vh_med_150m']), scale: SCALE_S1, maxPixelsPerRegion: 1e9, tileScale: TILE_SCALE });
fc = mergeProp(fc, fcS1vv, 's1_vv_med_150m', 's1_vv_med_150m');
fc = mergeProp(fc, fcS1vh, 's1_vh_med_150m', 's1_vh_med_150m');
// VV/VH ratio 150m: dB difference
fc = fc.map(function(f) {
  var vv = f.get('s1_vv_med_150m');
  var vh = f.get('s1_vh_med_150m');
  var ratio = ee.Algorithms.If(
    ee.Algorithms.IsEqual(vv, null), -9999,
    ee.Algorithms.If(ee.Algorithms.IsEqual(vh, null), -9999,
      ee.Number(vv).subtract(ee.Number(vh))));
  return f.set('s1_vv_vh_ratio_150m', ratio);
});

// ----- SAR 40 m: VV, VH, ratio -----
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
    ee.Algorithms.IsEqual(vv, null), -9999,
    ee.Algorithms.If(ee.Algorithms.IsEqual(vh, null), -9999,
      ee.Number(vv).subtract(ee.Number(vh))));
  return f.set('s1_vv_vh_ratio_40m', ratio);
});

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

// 150 m: land cover (mode + fraction means)
var fcLcMode = lcImg.select('lc_mode').reduceRegions({
  collection: pts150,
  reducer: ee.Reducer.mode(),
  scale: 10,
  maxPixelsPerRegion: 1e9,
  tileScale: TILE_SCALE
});
var lcFrac = lcImg.select(['lc_grass_frac','lc_wetland_frac','lc_cropland_frac','lc_tree_frac']);
var fcLcFrac = lcFrac.reduceRegions({
  collection: pts150,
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

// ----- Add lon/lat in WGS84 degrees -----
fc = fc.map(function(f) {
  var pt = f.geometry().centroid(1).transform('EPSG:4326', 1);
  var coords = pt.coordinates();
  return f.set('lon', coords.get(0))
          .set('lat', coords.get(1));
});

var trainingTable = fc;

// ============== EXPORT (choose one) ==============
var exportColumns = [
  'label', 'lon', 'lat',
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
  'lc_mode','lc_grass_frac','lc_wetland_frac','lc_cropland_frac','lc_tree_frac',
  // Debug columns
  'debug_ndvi_p10_why','debug_low_ndvi_frac_why','debug_wetness_freq_why',
  'debug_dist_perm_water_m_why','debug_dist_seasonal_water_m_why','debug_water_persist_why','debug_lc_mode_why'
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
