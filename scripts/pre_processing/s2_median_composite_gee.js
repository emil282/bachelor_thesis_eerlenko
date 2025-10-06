/*
This script defines a region of interest (ROI) and loads harmonized Sentinel-2 SR data
from Google Earth Engine. Images with more than 10% cloud coverage are filtered out,
and a median composite is generated from the remaining scenes. The composite is then
visualized as an RGB image and exported as a GeoTIFF. The exported GeoTIFF serves as
input for further processing in Python, where it is split into individual .npz tiles.

(This script was developed first  in the Google Earth Engine Code Editor.)
*/


// Area of Interest
var roi = ee.Geometry.Rectangle([-63, -8, -62.25, -9]);

// Load Sentinel 2 Median Composite 
function loadS2Median(startDate, endDate) {
  return ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterDate(startDate, endDate)
    .filterBounds(roi)
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 10))
    .median()
    .clip(roi);
}

// Load image for June 2022 or June 2024
var img = loadS2Median('2022-06-01', '2022-07-01');

//List of the 10 required Sentinel-2 bands
var selectedBands = [
  'B2',   // Blue
  'B3',   // Green
  'B4',   // Red
  'B5',   // Red Edge
  'B6',   // Red Edge
  'B7',   // Red Edge
  'B8',   // NIR
  'B8A',  // Vegetation Red Edge
  'B11',  // SWIR
  'B12'   // SWIR
];

// Select the image with the 10 bands and cast it to float32.
var exportImage = img.select(selectedBands).toFloat();

// Plotting RGB true color composite
Map.centerObject(roi, 11);
Map.addLayer(exportImage, {bands: ['B4', 'B3', 'B2'], min: 0, max: 3000}, 'RGB');

//Export the S2 satellite image as a geoTIFF for further processing.
Export.image.toDrive({
  image: exportImage,
  region: roi,
  scale: 10,
  crs: 'EPSG:4326', // WGS 84
  maxPixels: 1e13,
  fileFormat: 'GeoTIFF'
});
