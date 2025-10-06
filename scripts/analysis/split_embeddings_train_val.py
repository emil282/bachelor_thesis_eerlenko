"""
Script to split Sentinel-2 difference embeddings into training and validation sets.
NaN-corrupted embeddings are excluded. The split ratio is 70% training and 30% validation.
"""

from pathlib import Path
import shutil

BASE_DIR = Path(__file__).resolve().parents[2]

# Input and output directories
src       = BASE_DIR / "data" / "s2_embeddings" / "s2_diff_emb_1310"
out_train = BASE_DIR / "data" / "s2_embeddings" / "s2_emb_train"
out_val   = BASE_DIR / "data" / "s2_embeddings" / "s2_emb_valid"

# List of corrupted embeddings (containing NaNs)
bad_ids = {
    "00002","00003","00004","00005","00006","00007","00008","00009","00010","00011",
    "00012","00013","00014","00015","00016","00017","00018","00019","00020","00021",
    "00022","00023","00024","00025","00026","00027","00028","00029","00037","00298"
}

# Create output directories
out_train.mkdir(parents=True, exist_ok=True)
out_val.mkdir(parents=True, exist_ok=True)

# Collect all valid embeddings, exclude bad ids
files = sorted(f for f in src.glob("tile_*_diff_embedding.npz")
               if f.stem.split("_")[1] not in bad_ids)

# Defiene training set size (70%)
n_train = int(len(files) * 0.7)

# Copy files into training and validation folders
for f in files[:n_train]:
    shutil.copy2(f, out_train / f.name)
for f in files[n_train:]:
    shutil.copy2(f, out_val / f.name)
