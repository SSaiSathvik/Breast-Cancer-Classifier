import json
import unittest
import numpy as np
from sklearn.datasets import load_breast_cancer
from dataset import load, RESULTS
from metrics import summarize


class Audit(unittest.TestCase):
    def test_dataset(self):
        names, x, y, split = load()
        raw = load_breast_cancer()
        self.assertEqual(names, list(raw.feature_names))
        np.testing.assert_array_equal(x, raw.data.astype(np.float32))
        np.testing.assert_array_equal(y, 1 - raw.target)
        self.assertEqual([int((split == s).sum()) for s in ("train", "validation", "test")],
                         [364, 91, 114])

    def test_holdout(self):
        _, _, y, split = load()
        p = np.loadtxt(RESULTS / "predictions.csv", delimiter=",", skiprows=1)
        ids = np.flatnonzero(split == "test")
        np.testing.assert_array_equal(p[:, 0], ids)
        np.testing.assert_array_equal(p[:, 1], y[ids])
        self.assertTrue(np.all((0 <= p[:, 2:]) & (p[:, 2:] <= 1)))

    def test_report(self):
        report = json.loads((RESULTS / "metrics.json").read_text())
        p = np.loadtxt(RESULTS / "predictions.csv", delimiter=",", skiprows=1)
        self.assertEqual(report["threshold"], .5)
        for name, col in [("keras", 2), ("logistic", 3)]:
            for key, value in summarize(p[:, 1], p[:, col]).items():
                self.assertAlmostEqual(report[name][key], value)

    def test_checkpoint_selection(self):
        report = json.loads((RESULTS / "metrics.json").read_text())
        log = np.loadtxt(RESULTS / "history.csv", delimiter=",", skiprows=1)
        self.assertEqual(report["epochs_run"], len(log))
        self.assertEqual(report["best_epoch"], int(log[np.argmin(log[:, 2]), 0]))

    def test_positive_label_and_threshold(self):
        m = summarize([0, 0, 1, 1], np.array([.2, .4, .5, .3]))
        self.assertEqual((m["tp"], m["tn"], m["fp"], m["fn"]), (1, 2, 0, 1))
