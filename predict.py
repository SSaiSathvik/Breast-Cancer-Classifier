"""Print a model score for one row of the public benchmark."""
import argparse
import os
os.environ["KERAS_BACKEND"] = "tensorflow"
import keras
from dataset import load, RESULTS

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("row", type=int)
    args = parser.parse_args()
    _, x, y, split = load()
    if not 0 <= args.row < len(y):
        parser.error(f"row must be between 0 and {len(y)-1}")
    model = keras.models.load_model(RESULTS / "classifier.keras", compile=False)
    score = float(model(x[args.row:args.row+1], training=False).numpy()[0, 0])
    print(f"Row {args.row} ({split[args.row]}) | malignant score {score:.6f} | "
          f"predicted {int(score >= .5)} | actual {y[args.row]}")
