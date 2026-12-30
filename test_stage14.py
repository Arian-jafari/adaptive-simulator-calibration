"""Synthetic fixtures only. No calibration, model fitting or LV simulations."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run_stage14 as run
import analyze_stage14 as a
import numpy as np


class Stage14(unittest.TestCase):
    def test_budget(self):
        for good, expected in [(True, 101), (False, 125)]:
            with patch.object(run.st.ds, "execute", side_effect=[
                    dict(success=i>0 and good) for i in range(125)]) as sim:
                rows = run.simulate_batch(np.zeros((125,4)), (1,), 10, 100)
                self.assertEqual(sim.call_count, expected)
                self.assertEqual(len(rows["z"]), expected)

    def test_draw(self):
        def sample():
            return run.draw(np.zeros((1,4)), [1], np.random.default_rng(42), 100, 25)
        points = sample()
        np.testing.assert_array_equal(points, sample())
        broad = points.any(1)
        self.assertEqual(broad.sum(), 25)
        self.assertTrue(broad[:100].any())
        self.assertTrue(((points >= -6) & (points <= 4)).all())

    def test_distances(self):
        ref = np.array([[50,100],[50,100]])
        paths = np.array([ref+[[0,0],[3,4]], -ref])
        z = np.array([run.st.GT, run.st.GT+2])
        values = a.losses(z, paths, np.array([True,False]), ref)
        for k in a.PARAMS:
            np.testing.assert_allclose(values[k], [0,2])
        self.assertEqual(values["flat_L2"][0], 5)
        self.assertEqual(values["mean_step_L2"][0], 2.5)
        self.assertAlmostEqual(values["relative_L2"][0], 5/np.linalg.norm(ref))
        self.assertAlmostEqual(values[a.TRAJ[-1]][0], np.hypot(.06,.04)/2)
        self.assertEqual(a.losses(z, paths, np.zeros(2,bool), ref)["flat_L2"].size, 0)

    def test_pairing(self):
        rows = [dict(arm="mixed", round=1, metric="x", method=m, reference=r,
                     seed=s, mean=10*s+i*(r+1), sd=0, exp_of_mean_loss=0)
                for r in range(3) for s in range(2) for i,m in enumerate(run.METHODS)]
        _, _, paired = a.aggregate(rows[::-1])
        self.assertEqual(paired[0]["n"], 3)
        self.assertEqual(paired[0]["mean"], 2)
        self.assertEqual(paired[0]["sd"], 1)
        self.assertAlmostEqual(paired[0]["high"], 4.4841377, places=5)

    def test_atomic(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run.validate(root, {"a":1}, True)
            with self.assertRaises(ValueError):
                run.validate(root, {"a":2}, True)
            with self.assertRaises(RuntimeError):
                with run.atomic(root/"config.json") as f:
                    f.write(b"bad")
                    raise RuntimeError
            run.validate(root, {"a":1})

    def test_synthetic_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = np.tile([[50,100],[53,104]], (20,1,1))
            run.save(root/"ref0.npz", paths=paths[:1], success=[True])
            data = dict(train_success=[True,False], training_seconds=1,
                        runtime_seconds=2, ess=200)
            for arm in run.ARMS:
                data[arm+"_success"] = np.arange(20)>0
                data[arm+"_paths"] = paths
                data[arm+"_z"] = run.st.GT + (np.arange(20)%2)[:,None]
            for m in run.METHODS:
                for j in range(1,11):
                    run.save(run.checkpoint(root,0,0,m,j), **data)
            a.analyze(root, dict(references=1,seeds=1,rounds=10))
            with (root/"summary.csv").open() as f:
                row = next(x for x in csv.DictReader(f) if x["metric"]=="exp_theta1")
            self.assertAlmostEqual(float(row["mean"]), (1+np.exp(-1))/2)
            self.assertAlmostEqual(float(row["exp_of_mean_loss"]), np.exp(-.5))
            self.assertEqual(len(list(root.glob("*.png"))), 4)
            self.assertTrue((root/"published_comparison.csv").is_file())
