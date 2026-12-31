import unittest
import numpy as np
from research.ensemble import weight, walk_forward


class DynamicTests(unittest.TestCase):
    def test_only_past_results(self):
        a = np.tile([.9,.1], (24,1))
        b = 1-a
        y = np.tile([1,0], (24,1))
        first = walk_forward(a,b,y)
        y[2:] = [0,1]
        second = walk_forward(a,b,y)
        np.testing.assert_allclose(first[0], [.5,.5])
        np.testing.assert_allclose(first[:3],second[:3])
        self.assertGreater(first[-1,0],second[-1,0])
        self.assertAlmostEqual(second[-1,0],.26)

    def test_limits(self):
        self.assertEqual(weight([]), .5)
        self.assertEqual(weight([([1],[1],[1])]), .5)
        self.assertEqual(weight([([1],[0],[0])]*20), .2)
        self.assertEqual(weight([([1],[0],[0])]+[([1],[0],[1])]*20), .8)
