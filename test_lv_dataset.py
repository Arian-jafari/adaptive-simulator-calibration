import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import lotka_volterra as lv
import lv_dataset as ds


class DatasetTests(unittest.TestCase):
    def test_boxes_and_truth(self):
        expected = {"OK": [[-5, 2]]*4, "Misspecified": [[-3, 2], [-5, -1.5], [-5, 2], [-5, 2]],
                    "Broad": [[-6, 4]]*4, "Broader": [[-6, 5]]*4, "Broadest": [[-7, 7]]*4}
        self.assertEqual(set(expected), set(ds.BOXES))
        for name, box in expected.items():
            lo, hi = ds.Uniform(name).bounds
            np.testing.assert_equal(np.column_stack((lo, hi)), box)
            z = np.log(lv.RATES)
            np.testing.assert_equal((lo <= z) & (z <= hi),
                                    [False, False, True, True] if name == "Misspecified" else [True]*4)

    def test_uniform_and_density(self):
        for name in ds.BOXES:
            q = ds.Uniform(name)
            lo, hi = q.bounds
            rng = ds.stream(4, 2, "proposal")
            z = np.array([q.sample(rng) for _ in range(4096)])
            self.assertTrue(((lo <= z) & (z < hi)).all())
            np.testing.assert_allclose(((z-lo)/(hi-lo)).mean(0), .5, atol=.025)
            self.assertAlmostEqual(q.log_prob(z[0]), -np.log(np.prod(hi-lo)))
            self.assertEqual(q.log_prob(hi+1), -np.inf)

    def test_separate_streams(self):
        keys = [(4, 0, role) for role in ("proposal", "simulation", "reference")]
        keys += [(4, 1, "simulation"), (5, 0, "simulation")]
        self.assertEqual(len({ds.stream(*k).random() for k in keys}), len(keys))
        for name in ds.BOXES:
            q = ds.Uniform(name)
            lo, hi = q.bounds
            u = (q.sample(ds.stream(*keys[0]))-lo)/(hi-lo)
            np.testing.assert_allclose(u, ds.stream(*keys[0]).random(4))

    def test_replay_and_no_truth_leakage(self):
        def run():
            return ds.generate(ds.Uniform("OK"), "OK", 17, 2, 4, 4, 1000)
        a = run()
        with patch.object(lv, "RATES", np.full(4, np.nan)):
            b = run()
        for key in a:
            if key != "seconds":
                np.testing.assert_equal(a[key], b[key])
        np.testing.assert_allclose(np.log(a["rates"]), a["z"])

    def test_diagnostics_preserve_simulator(self):
        info = {}
        p = lv.simulate(ds.stream(2, 3, "simulation"), diagnostics=info)
        np.testing.assert_equal(p, lv.simulate(ds.stream(2, 3, "simulation")))
        self.assertGreater(info["events"], 0)
        self.assertEqual(lv.summaries(p).shape, (9,))

    def test_cap_and_missing_path(self):
        data = ds.generate(ds.Uniform("OK"), "OK", 9, 2, 3, 5, 0)
        np.testing.assert_equal(data["A"], [True]*3+[False]*2)
        self.assertTrue(data["B"].all())
        self.assertTrue((data["failure"] == "event_limit").all())
        self.assertTrue((data["events"] == 0).all())
        self.assertTrue((data["paths"][:, -1] == -1).all())
        self.assertTrue((data["predator_extinct"] == -1).all())
        self.assertTrue(np.isnan(data["summaries"]).all())
        self.assertEqual(ds.metrics(data, "A", 2)["shortfall"], 2)

    def test_mixed_budgets(self):
        path = np.arange(302).reshape(151, 2)
        with patch.object(lv, "simulate", side_effect=[lv.EventLimit(), path, path]):
            d = ds.generate(ds.Uniform("OK"), "OK", 1, 2, 6, 2)
        np.testing.assert_equal(d["A"], [True]*3)
        np.testing.assert_equal(d["B"], [True, True, False])
        self.assertEqual(ds.metrics(d, "A", 2)["successes"], 2)
        self.assertEqual(ds.metrics(d, "B", 2)["failures"], 1)

    def test_categories(self):
        for outcome, expected in [(OverflowError(), "overflow"), (RuntimeError(), "other"),
                                  (np.full((151, 2), np.inf), "nonfinite"),
                                  (np.zeros((151, 2)), "undefined_summary")]:
            with patch.object(lv, "simulate", side_effect=[outcome]):
                r = ds.execute(np.zeros(4), ds.stream(1, 0, "simulation"), 20)
            self.assertFalse(r["success"])
            self.assertEqual(r["failure"], expected)

    def test_valid_extinction(self):
        path = np.zeros((151, 2))
        path[0] = [50, 100]
        with patch.object(lv, "simulate", return_value=path):
            r = ds.execute(np.zeros(4), ds.stream(1, 0, "simulation"), 20)
        self.assertTrue(r["success"])
        self.assertEqual((r["predator_extinct"], r["prey_extinct"]), (1, 1))

    def test_round_trip(self):
        d = ds.generate(ds.Uniform("Broad"), "Broad", 1, 2, 4, 4, 100)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "data.npz"
            ds.save(path, d)
            saved = ds.load(path)
            for key in d:
                np.testing.assert_equal(saved[key], d[key])
            np.testing.assert_equal(saved["times"], lv.TIMES)
        self.assertEqual(len(set(d["attempt_id"])), 4)

    def test_invalid_budget(self):
        with self.assertRaises(ValueError):
            ds.generate(ds.Uniform("OK"), "OK", 0, fixed=0)
