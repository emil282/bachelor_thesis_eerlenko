"""
Script that loads the difference embeddings separately once for training (s2_emb_train) and once for validation (s2_emb_valid).
The Random Forest (RandomForestClassifier from sklearn) is then trained step by step by adding 5 new tiles for each class.
After each step, the overall accuracy is calculated using the validation dataset. The labels come from a manually
created CSV file (deforestation_tiles.csv) and are assigned to the appropriate tiles via the IDs (tile_XXXXX). The program stops
when there are no longer enough tiles for a class in the training dataset.
"""

# Used packages
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import random

# Setting for directories and files
BASE_DIR = Path(__file__).resolve().parents[2]
TRAIN_DIR = BASE_DIR / "data" / "s2_embeddings" / "s2_emb_train"
VALID_DIR = BASE_DIR / "data" / "s2_embeddings" / "s2_emb_valid"
CSV_PATH  = BASE_DIR / "data" / "csv" / "deforestation_tiles.csv"

# Setting Random Seed (could be a any integer) and amount of new tiles added per class in each step
RANDOM_SEED = 33
STEP_PER_CLASS = 5
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# Function to extract IDs out of filenames
def norm_id(s: str) -> str:
    s = str(s).strip().strip("'").strip('"')
    if s.startswith("tile_"):
        s = s.split("tile_")[1]
    s = "".join(ch for ch in s if ch.isdigit()).zfill(5)
    return s

# Search the directory recursively for embeddings and extract them along with their IDs, all Embeddings being stored in a single array
def scan_embeddings(root: Path):
    X, ids = [], []
    for npz_path in root.rglob("*_diff_embedding.npz"):
        emb = np.load(npz_path)
        # .npz can contain multiple arrays, take the first
        key = list(emb.keys())[0]
        arr = emb[key]
        X.append(arr.astype(np.float32))
        # ID from filename
        name = npz_path.stem
        tid = name.replace("_diff_embedding", "")
        ids.append(norm_id(tid))
    if not X:
        raise RuntimeError(f"No embeddings found in {root}")
    X = np.vstack(X)
    return X, ids

# Reads the CSV file, converts the "tile_id" column to the correct format, and returns a dictionary
def load_labels(csv_path: Path):
    df = pd.read_csv(csv_path, sep=";")
    df["tile_id"] = df["tile_id"].astype(str).apply(norm_id)
    return dict(zip(df["tile_id"], df["deforest"].astype(int)))

# Iterates over all IDs, checks if the ID is present and returns the corresponding embeddings and labels if so
def align_Xy(X, ids, label_map):
    idx_keep, y = [], []
    for i, tid in enumerate(ids):
        if tid in label_map:
            idx_keep.append(i)
            y.append(label_map[tid])
    if not idx_keep:
        raise RuntimeError("No match between embeddings and CSV labels")
    return X[np.array(idx_keep)], np.array(y, dtype=int), [ids[i] for i in idx_keep]

# Splits the indices into two classes with random order
def stratified_indices(y):
    idx0 = [i for i, v in enumerate(y) if v == 0]
    idx1 = [i for i, v in enumerate(y) if v == 1]
    random.shuffle(idx0)
    random.shuffle(idx1)
    return idx0, idx1

# Stepwise execution of class-based training and outputs the calculated accuracy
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

        # Extra reporting at exactly 170 training embeddings
        if n_train == 170:
            fp_idx = np.where((y_pred == 1) & (y_va_all == 0))[0]
            fn_idx = np.where((y_pred == 0) & (y_va_all == 1))[0]

            fp_ids = [ids_va[i] for i in fp_idx]
            fn_ids = [ids_va[i] for i in fn_idx]
            train_ids_step = [ids_tr[i] for i in used_idx]

            prec = precision_score(y_va_all, y_pred, pos_label=1, zero_division=0)
            rec  = recall_score(y_va_all, y_pred, pos_label=1, zero_division=0)
            f1   = f1_score(y_va_all, y_pred, pos_label=1, zero_division=0)

            print("FP_IDS_STEP_170 =", fp_ids)
            print("FN_IDS_STEP_170 =", fn_ids)
            print("TRAIN_IDS_STEP_170 =", train_ids_step)
            print(f"METRICS_STEP_170 acc={acc:.4f} prec={prec:.4f} rec={rec:.4f} f1={f1:.4f}")

    if acc_hist:
        n_best, acc_best = max(acc_hist, key=lambda t: t[1])
        print(f"Best accuracy: {acc_best:.4f} at {n_best} training examples")

if __name__ == "__main__":
    main()
