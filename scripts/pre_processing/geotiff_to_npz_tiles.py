"""
This script prepares Sentinel-2 composites for later use with the Clay Foundation Model.
The input is a single GeoTIFF composite which is split into 256x256 pixel tiles.
Each tile is stored as a .npz file with spectral data and simple temporal/spatial metadata.
These .npz tiles form the input for the Clay Foundation Model in the subsequent workflow
of the bachelor thesis.
"""

import os
import numpy as np
import rasterio
from rasterio.transform import xy
from pathlib import Path
from datetime import datetime

# Defining the folder for the input GeoTIFF and defining the output folder for the .npz files
ROOT_DIR = Path(__file__).resolve().parents[2]
INPUT_TIF = ROOT_DIR / "data" / "s2_geotiffs" / "2022-06-s2-composite.tif"
OUTPUT_DIR = ROOT_DIR / "data" / "s2_embeddings" / INPUT_TIF.stem

TILE_SIZE = 256 # best input size for MAE
GSD = 10  # 10m per pixel

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# In this case, the time specifications were not included and were replaced by an average value of 0.5. 
def parse_time_from_filename(path):
    try:
        match = datetime.strptime(path.name.split("_")[-1].split(".")[0], "%Y")
        week = match.isocalendar().week
        hour = 12
        return (week - 1) / 51.0, hour / 23.0
    except:
        return 0.5, 0.5

def main():
    week_norm, hour_norm = parse_time_from_filename(INPUT_TIF)

    with rasterio.open(INPUT_TIF) as src:
        data = src.read().astype(np.float32)  # shape: (bands, H, W)
        transform = src.transform
        height, width = src.height, src.width

    num_tiles_x = width // TILE_SIZE
    num_tiles_y = height // TILE_SIZE
    tile_id = 0

    for tile_y in range(num_tiles_y):
        for tile_x in range(num_tiles_x):
            top = tile_y * TILE_SIZE
            left = tile_x * TILE_SIZE
            tile = data[:, top:top+TILE_SIZE, left:left+TILE_SIZE]

            if tile.shape[1:] != (TILE_SIZE, TILE_SIZE):
                continue

            # Tile center as int pixel coordinate
            row = top + TILE_SIZE // 2
            col = left + TILE_SIZE // 2

            # Coordinate of the tile center
            lon, lat = xy(transform, row, col, offset='center')

            lat_norm = (lat + 90) / 180
            lon_norm = (lon + 180) / 360

            out_file = OUTPUT_DIR / f"tile_{tile_id:05d}.npz"
            np.savez(out_file,
                     pixels=tile,
                     week_norm=np.array([[week_norm, week_norm]], dtype=np.float32),
                     hour_norm=np.array([[hour_norm, hour_norm]], dtype=np.float32),
                     lat_norm=np.array([[lat_norm, lat_norm]], dtype=np.float32),
                     lon_norm=np.array([[lon_norm, lon_norm]], dtype=np.float32))
            tile_id += 1

    print(f"Done: {tile_id} tiles saved in {OUTPUT_DIR}")

if __name__ == "__main__":
    main()