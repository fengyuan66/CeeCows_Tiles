/**
 * STEP 3b – Focal feature raster (full parity with 03_scan_aoi.js)
 * =================================================================
 * Multi-band GeoTIFF: same columns as camp_scan_aoi CSV (minus grid_id, lon, lat).
 * Dates match 03_scan_aoi.js.
 */

var SCAN_START = '2024-04-25';
var SCAN_END = '2024-12-30';
var S2_CLOUD_THRESH = 30;
var LOW_NDVI_THRESH = 0.2;
var WETNESS_THRESH = 0;
var SCALE_S1 = 10;
/** GSW distance(): metric CRS + coarse scale — see gee_raster_export.py */
var DIST_WATER_COMPUTE_SCALE_M = 50;
var PROJ_DIST_METRIC = ee.Projection('EPSG:3857');
var RADIUS_40 = 40;
var RADIUS_75 = 75;
var RADIUS_150 = 150;
var RADIUS_300 = 300;
var RADIUS_100 = 100;
var NO_DATA = -9999;

var AOI = ee.Geometry.Rectangle([33.0, 6.75, 33.1, 6.90]);
var EXPORT_SCALE_M = 30;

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
  return col.sum().divide(col.count().max(1)).rename('wetness_freq').unmask(0);
}

var k150 = ee.Kernel.circle(RADIUS_150, 'meters');

var s2Raw = getS2Composite(SCAN_START, SCAN_END)
  .select(['ndvi','ndre','savi','ndmi','ndwi','mndwi','bsi','nbr2'],
          ['ndvi_med','ndre_med','savi_med','ndmi_med','ndwi_med','mndwi_med','bsi_med','nbr2_med']);
var s2_150 = s2Raw.focal_median(RADIUS_150, 'circle', 'meters');

var ndvi_p10 = s2Raw.select('ndvi_med')
  .reduceNeighborhood(ee.Reducer.percentile([10]), k150)
  .rename('ndvi_p10');
var lowNdviFrac = s2Raw.select('ndvi_med').lt(LOW_NDVI_THRESH).float()
  .focal_mean(RADIUS_150, 'circle', 'meters').rename('low_ndvi_frac');
var wetnessFreqImg = getWetnessFreq(SCAN_START, SCAN_END);
var wetness_freq = wetnessFreqImg.focal_mean(RADIUS_150, 'circle', 'meters').rename('wetness_freq');

var gsw = ee.Image('JRC/GSW1_4/GlobalSurfaceWater');
var occurrence = gsw.select('occurrence');
var seasonality = gsw.select('seasonality');
var recurrence = gsw.select('recurrence');
var distKernel = ee.Kernel.euclidean(7500, 'meters');
var projS2 = s2Raw.select(0).projection();
var permWater1 = occurrence.gte(99).unmask(0);
var seasonalWater1 = recurrence.gt(0).or(seasonality.gt(0)).unmask(0);
var permCoarse = permWater1.reproject({ crs: PROJ_DIST_METRIC, scale: DIST_WATER_COMPUTE_SCALE_M });
var seasonalCoarse = seasonalWater1.reproject({ crs: PROJ_DIST_METRIC, scale: DIST_WATER_COMPUTE_SCALE_M });
var distPermRaw = permCoarse.distance(distKernel).rename('dist_perm_water_m');
var distSeasonalRaw = seasonalCoarse.distance(distKernel).rename('dist_seasonal_water_m');
var dist_perm_water_m = distPermRaw.unmask(99999).reproject({ crs: projS2, scale: SCALE_S1 }).rename('dist_perm_water_m');
var dist_seasonal_water_m = distSeasonalRaw.unmask(99999).reproject({ crs: projS2, scale: SCALE_S1 }).rename('dist_seasonal_water_m');

var waterPersistImg = occurrence.rename('water_persist').unmask(0);
var water_persist = waterPersistImg.focal_mean(RADIUS_150, 'circle', 'meters').rename('water_persist');

var ndvi_med_75 = s2Raw.select('ndvi_med').focal_median(RADIUS_75, 'circle', 'meters').rename('ndvi_med_75');
var bsi_med_75 = s2Raw.select('bsi_med').focal_median(RADIUS_75, 'circle', 'meters').rename('bsi_med_75');
var nbr2_med_75 = s2Raw.select('nbr2_med').focal_median(RADIUS_75, 'circle', 'meters').rename('nbr2_med_75');
var nbr2_med_40 = s2Raw.select('nbr2_med').focal_median(RADIUS_40, 'circle', 'meters').rename('nbr2_med_40');
var bsi_med_40 = s2Raw.select('bsi_med').focal_median(RADIUS_40, 'circle', 'meters').rename('bsi_med_40');
var ndvi_med_300 = s2Raw.select('ndvi_med').focal_median(RADIUS_300, 'circle', 'meters').rename('ndvi_med_300');

var ndvi_med = s2_150.select('ndvi_med');
var bsi_med = s2_150.select('bsi_med');
var nbr2_med = s2_150.select('nbr2_med');

var ndvi_300_minus_150 = ndvi_med_300.subtract(ndvi_med).rename('ndvi_300_minus_150');
var ndvi_150_minus_75 = ndvi_med.subtract(ndvi_med_75).rename('ndvi_150_minus_75');
var bsi_75_minus_150 = bsi_med_75.subtract(bsi_med).rename('bsi_75_minus_150');
var bsi_75_minus_40 = bsi_med_75.subtract(bsi_med_40).rename('bsi_75_minus_40');
var bsi_150_minus_40 = bsi_med.subtract(bsi_med_40).rename('bsi_150_minus_40');
var nbr2_75_minus_40 = nbr2_med_75.subtract(nbr2_med_40).rename('nbr2_75_minus_40');
var nbr2_150_minus_75 = nbr2_med.subtract(nbr2_med_75).rename('nbr2_150_minus_75');
var nbr2_150_minus_40 = nbr2_med.subtract(nbr2_med_40).rename('nbr2_150_minus_40');

var s1Col = ee.ImageCollection('COPERNICUS/S1_GRD')
  .filterDate(SCAN_START, SCAN_END)
  .filterBounds(AOI)
  .filter(ee.Filter.eq('instrumentMode', 'IW'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
  .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
  .select(['VV','VH']);
var s1Med = s1Col.mean();
var vvU = s1Med.select('VV').unmask(NO_DATA);
var vhU = s1Med.select('VH').unmask(NO_DATA);
var s1_vv_150 = vvU.focal_mean(RADIUS_150, 'circle', 'meters').rename('s1_vv_med_150m');
var s1_vh_150 = vhU.focal_mean(RADIUS_150, 'circle', 'meters').rename('s1_vh_med_150m');
var s1_ratio_150 = s1_vv_150.subtract(s1_vh_150).rename('s1_vv_vh_ratio_150m');
var s1_vv_40 = vvU.focal_mean(RADIUS_40, 'circle', 'meters').rename('s1_vv_med_40m');
var s1_vh_40 = vhU.focal_mean(RADIUS_40, 'circle', 'meters').rename('s1_vh_med_40m');
var s1_ratio_40 = s1_vv_40.subtract(s1_vh_40).rename('s1_vv_vh_ratio_40m');

var dem = ee.ImageCollection('COPERNICUS/DEM/GLO30').mosaic().select('DEM');
var slope = ee.Terrain.slope(dem);
var demKernelM = 90;
var tpi = dem.subtract(dem.focal_mean(demKernelM, 'circle', 'meters'));
var roughness = dem.reduceNeighborhood({
  reducer: ee.Reducer.stdDev(),
  kernel: ee.Kernel.circle(demKernelM, 'meters')
}).multiply(2);
var demStack = ee.Image.cat([
  dem.rename('elev_mean'), slope.rename('slope_mean'),
  tpi.rename('tpi_mean'), roughness.rename('roughness_mean')
]);
var elev_mean = demStack.select('elev_mean').focal_mean(RADIUS_100, 'circle', 'meters').rename('elev_mean');
var slope_mean = demStack.select('slope_mean').focal_mean(RADIUS_100, 'circle', 'meters').rename('slope_mean');
var tpi_mean = demStack.select('tpi_mean').focal_mean(RADIUS_100, 'circle', 'meters').rename('tpi_mean');
var roughness_mean = demStack.select('roughness_mean').focal_mean(RADIUS_100, 'circle', 'meters').rename('roughness_mean');

var lc = ee.ImageCollection('ESA/WorldCover/v100').first().select('Map');
var lc_mode = lc.float().reduceNeighborhood(ee.Reducer.mode(), k150).rename('lc_mode');
var lc_grass_frac = lc.eq(30).float().focal_mean(RADIUS_150, 'circle', 'meters').rename('lc_grass_frac');
var lc_wetland_frac = lc.eq(90).add(lc.eq(95)).float().focal_mean(RADIUS_150, 'circle', 'meters').rename('lc_wetland_frac');
var lc_cropland_frac = lc.eq(40).float().focal_mean(RADIUS_150, 'circle', 'meters').rename('lc_cropland_frac');
var lc_tree_frac = lc.eq(10).float().focal_mean(RADIUS_150, 'circle', 'meters').rename('lc_tree_frac');

var featureImage = ee.Image.cat([
  s2_150.select('ndvi_med'), s2_150.select('ndre_med'), s2_150.select('savi_med'),
  ndvi_p10, lowNdviFrac,
  s2_150.select('ndmi_med'), s2_150.select('ndwi_med'), s2_150.select('mndwi_med'),
  wetness_freq, s2_150.select('bsi_med'), s2_150.select('nbr2_med'),
  ndvi_med_75, bsi_med_75, nbr2_med_75,
  nbr2_med_40, bsi_med_40, ndvi_med_300,
  ndvi_300_minus_150, ndvi_150_minus_75,
  bsi_75_minus_150, bsi_75_minus_40, bsi_150_minus_40,
  nbr2_75_minus_40, nbr2_150_minus_75, nbr2_150_minus_40,
  s1_vv_150, s1_vh_150, s1_ratio_150,
  s1_vv_40, s1_vh_40, s1_ratio_40,
  dist_perm_water_m, dist_seasonal_water_m, water_persist,
  elev_mean, slope_mean, tpi_mean, roughness_mean,
  lc_mode, lc_grass_frac, lc_wetland_frac, lc_cropland_frac, lc_tree_frac
]).clip(AOI).float();

Map.centerObject(AOI, 11);
Map.addLayer(featureImage.select('ndvi_med'), { min: -0.2, max: 0.8 }, 'ndvi_med', false);

Export.image.toDrive({
  image: featureImage,
  description: 'camp_feature_raster_full',
  folder: 'GEEFinal',
  fileNamePrefix: 'camp_feature_raster_full',
  region: AOI,
  scale: EXPORT_SCALE_M,
  maxPixels: 1e13,
  fileFormat: 'GeoTIFF'
});

print('Band count', featureImage.bandNames().size());
