# Pre-processing

This folder contains the scripts used to prepare Sentinel-2 data for the Clay Foundation Model workflow.

## s2_median_composite_gee.js
Google Earth Engine script that generates cloud-free Sentinel-2 L2A median composites for June 2022 and June 2024 over the defined study area in Rondônia, Brazil.  
Key points:
- Input: Sentinel-2 SR harmonized collection (`COPERNICUS/S2_SR_HARMONIZED`)  
- Filter: < 10% cloud cover  
- Output: Median composite clipped to the ROI  
- Bands: B2, B3, B4 (visible), B5–B7 (Red Edge), B8 (NIR), B8A (Vegetation Red Edge), B11, B12 (SWIR)  
- Scale: 10 m per pixel, EPSG:4326  
- Export: GeoTIFF for further processing in Python  

These composites (10 bands each) serve as the base dataset for subsequent tiling and embedding generation.

## geotiff_to_npz.py
Python script that splits the exported Sentinel-2 GeoTIFF composites into 256×256 pixel tiles (~2.56 km × 2.56 km at 10 m GSD).  
Key points:
- Input: GeoTIFF composites (2022 and 2024)  
- Output: `.npz` tiles containing pixel arrays and normalized metadata  
  - `pixels`: 10 Sentinel-2 bands  
  - `week_norm`, `hour_norm`: normalized temporal info  
  - `lat_norm`, `lon_norm`: normalized spatial info  
- Numbering: tiles are saved with IDs (`tile_00000`, …) in row-major order  
- Total tiles for the ROI: ~1312 per year  

The `.npz` format was chosen for compact storage and efficient loading in machine learning workflows. These tiles form the direct input to the embedding generation with Clay.
