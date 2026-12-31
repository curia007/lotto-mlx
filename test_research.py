import tempfile
import unittest
from pathlib import Path
import numpy as np
from research import data, simulation, stats, backtest


class ResearchTests(unittest.TestCase):
    def setUp(self):
        self.y = simulation.simulate(np.random.default_rng(1), 40, 10, 3)

    def test_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"history.csv"
            data.sample(path, self.y)
            np.testing.assert_array_equal(data.load(path, 10, 3)[1], self.y)
            for row in ("2,2,3", "0,2,3", "2,3,11", "2,3"):
                path.write_text("Date,N1,N2,N3\n2024-01-01,"+row)
                with self.assertRaises(ValueError):
                    data.load(path, 10, 3)

    def test_null(self):
        self.assertTrue((self.y.sum(1)==3).all())
        result = stats.analyze(np.tile(self.y[:1], (40, 1)), 3, 99, 7)
        self.assertEqual(result["consecutive_overlap_p"], .01)
        self.assertEqual(result["frequency_dispersion_p"], .01)

    def test_future(self):
        scores, before = backtest.evaluate(self.y, 3, 4, 8, 2, 1, 42)
        self.assertAlmostEqual(scores["uniform"]["brier"], .21)
        self.y[-1] = np.roll(self.y[-1], 1)
        _, after = backtest.evaluate(self.y, 3, 4, 8, 2, 1, 42)
        for name, p in before.items():
            np.testing.assert_allclose(p, after[name], atol=1e-6)
            np.testing.assert_allclose(p.sum(1), 3, atol=1e-6)
