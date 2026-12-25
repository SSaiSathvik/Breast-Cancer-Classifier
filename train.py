"""Train on CPU, restore the lowest validation-loss weights and score the test set."""
import csv
import json
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["KERAS_BACKEND"] = "tensorflow"
import keras
import numpy as np
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset import load, RESULTS, SEED
from metrics import summarize


def train():
    keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    _, x, y, split = load()
    tr, val, test = [np.flatnonzero(split == s) for s in ("train", "validation", "test")]
    norm = keras.layers.Normalization(axis=-1)
    norm.adapt(x[tr])
    model = keras.Sequential([
        keras.Input(shape=(x.shape[1],)), norm,
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dropout(.2),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid")
    ])
    model.compile(optimizer=keras.optimizers.Adam(.001), loss="binary_crossentropy")
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)
    history = model.fit(x[tr], y[tr], validation_data=(x[val], y[val]), epochs=100,
                        batch_size=32, callbacks=[stop], verbose=0).history
    baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    baseline.fit(x[tr], y[tr])
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / "classifier.keras"
    model.save(path)
    restored = keras.models.load_model(path, compile=False)
    scores = restored(x[test], training=False).numpy().ravel()
    np.testing.assert_allclose(scores, model(x[test], training=False).numpy().ravel(), atol=1e-6)
    linear = baseline.predict_proba(x[test])[:, 1]
    report = {"seed": SEED, "threshold": .5, "best_epoch": int(np.argmin(history["val_loss"]))+1,
              "epochs_run": len(history["loss"]), "keras": summarize(y[test], scores),
              "logistic": summarize(y[test], linear)}
    (RESULTS / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    with (RESULTS / "predictions.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["row", "malignant", "keras_score", "logistic_score"])
        writer.writerows(zip(test, y[test], scores.astype(float), linear))
    with (RESULTS / "history.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["epoch", "train_loss", "validation_loss"])
        writer.writerows(zip(range(1, report["epochs_run"]+1), history["loss"], history["val_loss"]))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    train()
