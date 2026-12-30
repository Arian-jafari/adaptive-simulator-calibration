import unittest
import pilot
import lotka_volterra as lv
import numpy as np


class ProjectTests(unittest.TestCase):
    def test_prior(self):
        for case in ("curved", "split", "wave"):
            _, _, p, _ = pilot.setup(case, 0)
            self.assertAlmostEqual(p.sum(), 1.0)
            self.assertTrue(np.all(p >= 0))

    def test_equal_area(self):
        obs, xx, _, _ = pilot.setup("wave", 1)
        for method in ("KAN", "KAN equal"):
            idx = pilot.focus(xx, obs, method)
            self.assertEqual(len(np.unique(idx)), 132)

    def test_fixed_window(self):
        r = pilot.run("split", "half", "Fixed", 0)
        self.assertEqual(r["reached"], 0)

    def test_kan_seed(self):
        r = pilot.run("split", "half", "KAN", 0)
        self.assertTrue(0 <= r["reached"] <= 1)
        self.assertEqual(r, pilot.run("split", "half", "KAN", 0))

    def test_lv_grid(self):
        path = lv.simulate(np.random.default_rng(42), np.log(lv.RATES))
        self.assertEqual(path.shape, (151, 2))
        self.assertTrue(np.all(path >= 0))
        np.testing.assert_equal(path[0], [50, 100])
        s = lv.summaries(path)
        self.assertEqual(s.shape, (9,))
        self.assertTrue(np.isfinite(s).all())
        self.assertAlmostEqual(s[-1], np.corrcoef(path.T)[0, 1])

    def test_extinction(self):
        path = lv.simulate(np.random.default_rng(9), initial=(0, 0))
        self.assertTrue(np.all(path == 0))
        with self.assertRaises(ValueError):
            lv.summaries(path)

    def test_event_limit(self):
        with self.assertRaises(RuntimeError):
            lv.simulate(np.random.default_rng(1), max_events=0)


if __name__ == "__main__":
    unittest.main()
