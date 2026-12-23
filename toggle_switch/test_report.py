"""Run with python -m unittest toggle_switch.test_report from the repository root."""
import unittest
from pathlib import Path

import numpy as np

from .report import ARCHIVE, load_results, pvalues, summarize, table


class TableTests(unittest.TestCase):
    def test_upper_tail_at_five_percent(self):
        draws = np.arange(199)
        self.assertEqual(pvalues(190, draws), 0.05)  # nine ties or exceedances
        self.assertEqual(pvalues(189, draws), 0.055)
        self.assertEqual(pvalues(200, draws), 0.005)
        self.assertEqual(pvalues(1, np.ones(199)), 1)
        with self.assertRaises(ValueError):
            pvalues(1, np.full(199, np.nan))

    def test_saved_results(self):
        results = summarize(load_results(ARCHIVE))
        self.assertEqual({m: r[:2] for m, r in results.items()},
                         {"pgd20": (9, 140), "gd20": (18, 114), "gd200": (12, 140)})
        self.assertIn(table(results), Path(__file__).with_name("README.md").read_text())

    def test_unpaired_and_duplicate_rows(self):
        for field, replacement in [("data_hash", "bad"), ("seed", 1)]:
            with self.subTest(field=field):
                data = load_results(ARCHIVE)
                data[field][0] = replacement
                with self.assertRaises(ValueError):
                    summarize(data)


if __name__ == "__main__":
    unittest.main()
