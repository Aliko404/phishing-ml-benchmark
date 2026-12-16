"""Fast integrity checks for the archived Linux experiment."""
import unittest
import hashlib
import json
from pathlib import Path

from src.study import partition, select_grid, scores
import numpy as np
import pandas as pd


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path("reports/reference")
        cls.path = Path("data/external/uci327_phishing_websites.csv")
        cls.data = pd.read_csv(cls.path)

    def read(self, name):
        return pd.read_csv(self.root / (name + ".csv"))

    def test_partition(self):
        digest = hashlib.sha256(self.path.read_bytes()).hexdigest()
        host = json.loads((self.root / "host.json").read_text())
        self.assertEqual(host["sha256"], digest)
        train, test, audit = partition(self.data)
        self.assertEqual(audit, json.loads((self.root / "audit.json").read_text()))
        self.assertEqual((len(train), len(test)), (4004, 1717))
        ids = np.r_[train, test]
        self.assertFalse(self.data.drop(columns="label").iloc[ids].duplicated().any())
        np.testing.assert_array_equal(ids, self.read("split").row)
        np.testing.assert_array_equal(self.data.label[test], self.read("predictions").label)

    def test_selection(self):
        folds = self.read("folds")
        self.assertEqual(len(folds), 252)
        chosen = select_grid(folds)
        grid = self.read("grid")
        self.assertEqual(len(grid), 28)
        self.assertEqual(set(zip(chosen.model, chosen.rep, chosen.h)),
                         set(zip(grid.model, grid.rep, grid.h)))
        self.assertEqual(chosen.iloc[0].model, "RF")
        self.assertEqual(chosen.iloc[0].rep, "All")
        np.testing.assert_array_equal(grid.recall_pass, grid.recall >= 0.90)
        np.testing.assert_array_equal(grid.time_pass, grid.ms_sample <= 5)

    def test_predictions(self):
        p = self.read("predictions")
        for row in self.read("holdout").itertuples():
            for name, value in scores(p.label, p[row.model + "_" + row.rep]).items():
                self.assertAlmostEqual(value, getattr(row, name))

    def test_timing(self):
        calls = self.read("calls")
        self.assertEqual(len(calls), 10500)
        keys = ["model", "rep", "batch"]
        self.assertFalse(calls.duplicated(keys + ["round"]).any())
        grouped = calls[calls["round"] >= 0].groupby(keys).ms
        timing = self.read("timing").set_index(keys).sort_index()
        self.assertEqual(len(timing), 84)
        self.assertTrue((grouped.size() == 100).all())
        for name, q in [("median", .5), ("p95", .95)]:
            np.testing.assert_allclose(grouped.quantile(q), timing[name])
