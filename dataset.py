"""Export the WDBC dataset and a fixed stratified split. See data/README.md."""
import csv
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "wisconsin.csv"
RESULTS = ROOT / "results"
SEED = 42


def export():
    raw = load_breast_cancer()
    y = (raw.target_names[raw.target] == "malignant").astype(int)
    pool, test = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=SEED)
    train, val = train_test_split(pool, test_size=.2, stratify=y[pool], random_state=SEED)
    split = np.empty(len(y), dtype="U10")
    split[train], split[val], split[test] = "train", "validation", "test"
    DATA.parent.mkdir(exist_ok=True)
    with DATA.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["row", "split", *raw.feature_names, "malignant"])
        for i, row in enumerate(raw.data):
            writer.writerow([i, split[i], *row, y[i]])


def load():
    with DATA.open(newline="") as f:
        header, *rows = csv.reader(f)
    x = np.array([r[2:-1] for r in rows], dtype=np.float32)
    y = np.array([int(r[-1]) for r in rows])
    split = np.array([r[1] for r in rows])
    return header[2:-1], x, y, split


if __name__ == "__main__":
    export()
