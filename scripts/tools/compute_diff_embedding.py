"""
Script to compute difference embeddings.
It loads Sentinel-2 tile embeddings for 2022 and 2024,
calculates the difference (2024 - 2022) for each common tile,
and saves the result as compressed .npz files.
"""

from pathlib import Path
import numpy as np

# Define paths
BASE_DIR = Path.cwd() / "data" / "s2_embeddings"
print(BASE_DIR)
EMB_2022_DIR =  BASE_DIR / "s2_2022_emb_1310"
EMB_2024_DIR = BASE_DIR / "s2_2024_emb_1310"
OUTPUT_DIR = BASE_DIR / "s2_diff_emb_1310"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load all tile embeddings
tiles_2022 = {f.stem.replace("_embedding", ""): f for f in EMB_2022_DIR.glob("tile_*_embedding.npz")}
tiles_2024 = {f.stem.replace("_embedding", ""): f for f in EMB_2024_DIR.glob("tile_*_embedding.npz")}

# Identify common tile_ids
common_ids = sorted(set(tiles_2022.keys()) & set(tiles_2024.keys()))
print(f"Number of common tiles: {len(common_ids)}")

# Compute and save differences
for tile_id in common_ids:
    emb_2022 = np.load(tiles_2022[tile_id])["embedding"]
    emb_2024 = np.load(tiles_2024[tile_id])["embedding"]

    diff = emb_2024 - emb_2022

    save_path = OUTPUT_DIR / f"{tile_id}_diff_embedding.npz"
    np.savez_compressed(save_path, diff_embedding=diff, tile_id=tile_id)

    print(f"Saved: {save_path.name}")