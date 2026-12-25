import unittest
import numpy as np
from dataset import load, RESULTS
from metrics import summarize


class ValidationTests(unittest.TestCase):
    def test_development_only(self):
        _, _, y, split = load()
        ids, _, labels, _ = np.loadtxt(RESULTS / "out_of_fold.csv", delimiter=",", skiprows=1).T
        np.testing.assert_array_equal(ids, np.flatnonzero(split != "test"))
        np.testing.assert_array_equal(y[ids.astype(int)], labels)

    def test_folds(self):
        _, folds, labels, scores = np.loadtxt(RESULTS / "out_of_fold.csv", delimiter=",", skiprows=1).T
        summary = np.loadtxt(RESULTS / "folds.csv", delimiter=",", skiprows=1)
        self.assertEqual(len(summary), 5)
        for fold, size, acc, sens, auc in summary:
            subset = folds == fold
            self.assertEqual(subset.sum(), size)
            m = summarize(labels[subset], scores[subset])
            np.testing.assert_allclose([acc, sens, auc], [m["accuracy"], m["sensitivity"], m["roc_auc"]])
