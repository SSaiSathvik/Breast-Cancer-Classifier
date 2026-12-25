"""Five-fold validation on development rows only, with fold-local early stopping."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES="-1", TF_ENABLE_ONEDNN_OPTS="0", KERAS_BACKEND="tensorflow")
import csv
import numpy as np
import keras
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score
from dataset import load, SEED, RESULTS
from metrics import summarize


def validate():
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.experimental.enable_op_determinism()
    names, x, y, split = load()
    dev = np.flatnonzero(split != "test")
    rows, folds, drops = [], [], []
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for fold, (pool, outer) in enumerate(cv.split(x[dev], y[dev]), 1):
        keras.backend.clear_session()
        keras.utils.set_random_seed(SEED + fold)
        rng = np.random.default_rng(SEED + fold)
        tr, val = train_test_split(dev[pool], test_size=.2, stratify=y[dev[pool]], random_state=SEED)
        ids = dev[outer]
        norm = keras.layers.Normalization(axis=-1)
        norm.adapt(x[tr])
        model = keras.Sequential([keras.Input((30,)), norm, keras.layers.Dense(32, activation="relu"),
                                  keras.layers.Dropout(.2), keras.layers.Dense(16, activation="relu"),
                                  keras.layers.Dense(1, activation="sigmoid")])
        model.compile(optimizer="adam", loss="binary_crossentropy")
        stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
        model.fit(x[tr], y[tr], validation_data=(x[val], y[val]), epochs=100, batch_size=32,
                  callbacks=[stop], verbose=0)
        pred = model(x[ids], training=False).numpy().ravel()
        rows.extend(zip(ids, [fold]*len(ids), y[ids], pred))
        m = summarize(y[ids], pred)
        folds.append([fold, len(ids), m["accuracy"], m["sensitivity"], m["roc_auc"]])
        # Score all 10 shuffles of each feature in a single batch.
        shuffled = np.tile(x[ids], (len(names), 10, 1, 1))
        for j in range(len(names)):
            for rep in shuffled[j]:
                rng.shuffle(rep[:, j])
        scores = model(shuffled.reshape(-1, 30), training=False).numpy().reshape(len(names), 10, -1)
        drops.append([m["roc_auc"] - np.mean([roc_auc_score(y[ids], s) for s in group]) for group in scores])
        print(folds[-1], flush=True)
    assert sorted(r[0] for r in rows) == list(dev)
    importance = sorted(zip(names, np.mean(drops, axis=0), np.std(drops, axis=0)), key=lambda r:-r[1])
    for file, header, values in [("folds", "fold,n,accuracy,sensitivity,roc_auc", folds),
                                ("out_of_fold", "row,fold,malignant,score", sorted(rows)),
                                ("importance", "feature,mean_auc_drop,fold_sd", importance)]:
        with (RESULTS / (file+".csv")).open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(header.split(","))
            writer.writerows(values)


if __name__ == "__main__":
    validate()
