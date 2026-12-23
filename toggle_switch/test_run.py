"""Checks requiring the JAX dependencies."""
import unittest

import jax
import numpy as np

from . import run


class RunnerTests(unittest.TestCase):
    def test_candidate_selection(self):
        theta = np.ones((4, 7))
        theta[0, 0] = np.nan
        loss = np.array([0.0, 0.01, 0.9, 0.8])
        scores = np.array([[0.0, 0.0], [0.1, 0.9], [0.2, 0.2], [0.2, 0.2]])
        self.assertEqual(run.select(theta, loss, scores), 2)
        with self.assertRaises(ValueError):
            run.select(theta, loss, scores * np.nan)

    def test_matched_trial_keys(self):
        from .report import ARCHIVE, load_results
        data = load_results(ARCHIVE)
        root = jax.random.PRNGKey(run.MASTER_SEED)
        keys = []
        for _ in range(run.N_SEEDS):
            root, key = jax.random.split(root)
            keys.append(key)
        np.testing.assert_array_equal(np.stack(keys)[data["seed"]], data["key"])


if __name__ == "__main__":
    unittest.main()
