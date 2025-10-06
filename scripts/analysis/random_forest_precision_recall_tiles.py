"""
Script that loads difference embeddings separately for training (s2_emb_train) and validation (s2_emb_valid).
A Random Forest is trained stepwise by adding 5 new tiles per class to the training set.
After each step, overall accuracy is computed on the fixed validation set.
Labels come from a CSV (deforestation_tiles.csv) and are matched via tile IDs (tile_XXXXX).
The program stops when not enough tiles remain for one class in the training set.
"""

# Used packages
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import random

# Settings for directories and files
BASE_DIR = Path(__file__).resolve().parents[2]
TRAIN_DIR = BASE_DIR / "data" / "s2_embeddings" / "s2_emb_train"
VALID_DIR = BASE_DIR / "data" / "s2_embeddings" / "s2_emb_valid"
CSV_PATH  = BASE_DIR / "data" / "csv" / "deforestation_tiles.csv"

# Random seed and increment per class
RANDOM_SEED = 33
STEP_PER_CLASS = 5
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# Normalize tile IDs to 5-digit numeric strings
def norm_id(s: str) -> str:
    s = str(s).strip().strip("'").strip('"')
    if s.startswith("tile_"):
        s = s.split("tile_")[1]
    s = "".join(ch for ch in s if ch.isdigit()).zfill(5)
    return s

# Scan directory for *_diff_embedding.npz and return stacked array and ids
def scan_embeddings(root: Path):
    X, ids = [], []
    for npz_path in sorted(root.rglob("*_diff_embedding.npz")):
        # .npz can contain multiple arrays, take the first
        with np.load(npz_path, allow_pickle=False) as z:
            key = z.files[0]
            arr = z[key]
        X.append(arr.astype(np.float32))
        # ID from filename, e.g., tile_00927_diff_embedding
        name = npz_path.stem
        tid = name.replace("_diff_embedding", "")
        ids.append(norm_id(tid))
    if not X:
        raise RuntimeError(f"No embeddings found in {root}")
    X = np.vstack(X)
    return X, ids

# Load labels CSV and build mapping tile_id -> int
def load_labels(csv_path: Path):
    df = pd.read_csv(csv_path, sep=";")
    df["tile_id"] = df["tile_id"].astype(str).apply(norm_id)
    return dict(zip(df["tile_id"], df["deforest"].astype(int)))

# Align X and ids to labels and return filtered X, y, ids_keep
def align_Xy(X, ids, label_map):
    idx_keep, y = [], []
    for i, tid in enumerate(ids):
        if tid in label_map:
            idx_keep.append(i)
            y.append(label_map[tid])
    if not idx_keep:
        raise RuntimeError("No match between embeddings and CSV labels")
    return X[np.array(idx_keep)], np.array(y, dtype=int), [ids[i] for i in idx_keep]

# Build shuffled index lists per class
def stratified_indices(y):
    idx0 = [i for i, v in enumerate(y) if v == 0]
    idx1 = [i for i, v in enumerate(y) if v == 1]
    random.shuffle(idx0)
    random.shuffle(idx1)
    return idx0, idx1

# Stepwise training and accuracy reporting
def main():
    labels = load_labels(CSV_PATH)

    X_tr_all, ids_tr = scan_embeddings(TRAIN_DIR)
    X_tr_all, y_tr_all, ids_tr = align_Xy(X_tr_all, ids_tr, labels)

    X_va_all, ids_va = scan_embeddings(VALID_DIR)
    X_va_all, y_va_all, ids_va = align_Xy(X_va_all, ids_va, labels)

    pool0, pool1 = stratified_indices(y_tr_all)
    used0, used1 = [], []
    acc_hist = []
    step = 0

    while True:
        if len(pool0) < STEP_PER_CLASS or len(pool1) < STEP_PER_CLASS:
            print("Stop: not enough new training tiles in one class.")
            break

        used0.extend([pool0.pop() for _ in range(STEP_PER_CLASS)])
        used1.extend([pool1.pop() for _ in range(STEP_PER_CLASS)])

        used_idx = used0 + used1
        X_tr = X_tr_all[used_idx]
        y_tr = y_tr_all[used_idx]

        rf = RandomForestClassifier(random_state=RANDOM_SEED)
        rf.fit(X_tr, y_tr)

        y_pred = rf.predict(X_va_all)
        acc = accuracy_score(y_va_all, y_pred)

        step += 1
        n_train = len(used_idx)
        print(f"Step {step}  Training examples: {n_train}  Accuracy: {acc:.4f}")
        acc_hist.append((n_train, acc))

    if acc_hist:
        n_best, acc_best = max(acc_hist, key=lambda t: t[1])
        print(f"Best accuracy: {acc_best:.4f} at {n_best} training examples")

if __name__ == "__main__":
    main()
