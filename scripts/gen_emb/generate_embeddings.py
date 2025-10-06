"""
Script to generate embeddings from Sentinel-2 .npz tiles
using the Clay Foundation Model. The output is one embedding
per tile, saved as compressed .npz files.
"""

from pathlib import Path
import numpy as np
import torch

from model.src.datamodule import ClayDataModule
from model.src.module import ClayMAEModule

# Configuration
BASE_DIR = Path.cwd()
DATA_DIR = BASE_DIR / "data" / "input"
OUT_DIR  = BASE_DIR / "data" / "s2_embeddings" / "s2_2024_emb"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = BASE_DIR / "scripts" / "gen_emb" / "checkpoints" / "clay-v1.5.ckpt"
METADATA_PATH   = BASE_DIR / "scripts" / "gen_emb" / "model" / "configs" / "metadata.yaml"
CHIP_SIZE = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
module = ClayMAEModule.load_from_checkpoint(
    checkpoint_path=CHECKPOINT_PATH,
    model_size="large",
    metadata_path=METADATA_PATH,
    mask_ratio=0.0,
    shuffle=False,
).to(DEVICE).eval()

# Prepare data module
dm = ClayDataModule(
    data_dir=DATA_DIR,
    metadata_path=METADATA_PATH,
    size=CHIP_SIZE,
    batch_size=16,
    num_workers=0,
    platforms=["sentinel-2-l2a"],
)
dm.setup(stage="predict")

# Prepare sensor metadata
meta = dm.metadata["sentinel-2-l2a"]
waves = torch.tensor(list(meta.bands.wavelength.values()), dtype=torch.float32, device=DEVICE)
gsd   = torch.tensor([meta.gsd], dtype=torch.float32, device=DEVICE)

tile_paths = sorted((DATA_DIR / "sentinel-2-l2a").glob("*.npz"))

# Iterates over batches of chips, encode them and save one embedding per tile
with torch.no_grad():
    for i, batch in enumerate(dm.predict_dataloader()):
        batch_on_dev = {
            "pixels": batch["pixels"].to(DEVICE),
            "time":   batch["time"].squeeze(1).to(DEVICE),
            "latlon": batch["latlon"].squeeze(1).to(DEVICE),
            "waves":  waves,
            "gsd":    gsd,
        }
        enc_out, *_ = module.model.encoder(batch_on_dev)
        embs = enc_out[:, 0, :].cpu().numpy()

        s, e = i * dm.batch_size, i * dm.batch_size + len(embs)
        for emb, p in zip(embs, tile_paths[s:e]):
            np.savez_compressed(OUT_DIR / f"{p.stem}_embedding.npz",
                                embedding=emb, tile_id=p.stem)
