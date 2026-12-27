"""Numerical and experimental invariants for the optional study modules."""

import os
import sys
import unittest
from pathlib import Path
from random import Random

import esflow

try:
    import numpy as np
except ModuleNotFoundError as e:
    raise unittest.SkipTest("install esflow[calibration]") from e

from esflow.calibration import Geology, adapt, diagnostics, gaspari_cohn, localized, rank_histogram
from esflow.evaluation import error_model, forecast_scores

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
try:
    import egg_split as split
    import score_split as scoring
    from egg_driver import TEST, TRAIN

    import joint
finally:
    sys.path.pop(0)


class CalibrationTests(unittest.TestCase):
    def test_core_agreement_and_locality(self):
        rng = np.random.default_rng(48)
        y = rng.normal(size=(32, 3))
        x = rng.normal(size=(32, 6))
        d = rng.normal(size=3)
        noise = rng.normal(size=y.shape)
        cov = np.array([[2, 0.7, 0], [0.7, 1, 0], [0, 0, 4]])
        axes = np.stack([x] * 3)
        weights = np.array([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.4, 0.4, 0.0]])
        a = localized(axes, y, d, cov, noise, 4.0, weights)
        ref = esflow.update(
            x.tolist(), y.tolist(), d.tolist(), 4.0, noise.tolist(), covariance=cov.tolist()
        )
        np.testing.assert_allclose(a[0], ref, atol=1e-12, rtol=1e-12)
        np.testing.assert_array_equal(a[1], x)
        partial = esflow.update(
            x.tolist(),
            y[:, :2].tolist(),
            d[:2].tolist(),
            4.0,
            noise[:, :2].tolist(),
            covariance=(cov[:2, :2] / 0.4).tolist(),
        )
        np.testing.assert_allclose(a[2], partial, atol=1e-12, rtol=1e-12)
        weights[0, 0] = 0.3
        with self.assertRaises(ValueError):
            localized(axes, y, d, cov, noise, 4.0, weights)

    def test_adaptive_bounds_and_collapse(self):
        report = diagnostics(np.zeros((5, 2)), np.ones(2) * 12, np.eye(2))
        self.assertEqual(report["effective_rank"], 0)
        self.assertEqual(adapt(report, 4.0), (12.0, 1.08))
        self.assertEqual(adapt(dict(effective_rank=32.0, innovation=0.0), 4.0), (18.0, 1.0))
        self.assertEqual(adapt(dict(effective_rank=4.0, innovation=0.1), 4.0), (16.0, 1.0))
        r = np.linspace(0, 2.1, 501)
        self.assertTrue((np.diff(gaspari_cohn(r)) <= 1e-13).all())
        np.testing.assert_allclose(gaspari_cohn([0.0, 1.0, 2.0, 3.0]), [1, 5 / 24, 0, 0])
        with self.assertRaises(ValueError):
            gaspari_cohn([-0.1])

    def test_error_model(self):
        r = np.eye(3)
        bias, c = error_model(r, [[1.0, 2.0, 4.0], [3.0, 4.0, 6.0]], [0, 0, 1], 0.2)
        np.testing.assert_allclose(bias, [2.0, 3.0, 5.0])
        np.testing.assert_allclose(c, [[3.0, 1.6, 0.0], [1.6, 3.0, 0.0], [0.0, 0.0, 3.0]])
        with self.assertRaises(ValueError):
            error_model(c, np.ones((3, 3)), [0, 1, 2])
        with self.assertRaises(ValueError):
            error_model(r, np.ones((1, 3)), [0, 0, 1])

    def test_scores_and_tied_ranks(self):
        x = np.array([[1.0, 3.0], [1.0, -2.0], [1.0, -5.0]])
        t = np.array([1.0, 2.0])
        s = forecast_scores(x, t)
        self.assertAlmostEqual(s["crps"], esflow.score(x[:, 1], 2.0)["crps"] / 2)
        counts = rank_histogram(np.ones((10, 5000)), np.ones(5000))
        self.assertEqual(counts.sum(), 5000)
        self.assertGreater(counts.min(), 390)
        self.assertEqual(
            rank_histogram(np.ones((80, 2)), np.array([0, 2])).tolist(), [1] + [0] * 8 + [1]
        )
        with self.assertRaises(ValueError):
            forecast_scores(x, np.zeros(3))

    def test_parameterizations(self):
        rng = np.random.default_rng(43)
        x = rng.normal(size=(14, 21))
        mask = np.arange(21) % 4 != 0
        x[:, ~mask] = 1e6
        for method in split.METHODS:
            geo = Geology(x, mask, method, 6)
            np.testing.assert_allclose(geo.decode(geo.initial), x, atol=1e-11)
            shift = geo.project(geo.initial + 0.2)
            np.testing.assert_array_equal(geo.decode(shift)[:, ~mask], x[:, ~mask])
            self.assertLess(geo.hi, 10)
            if method == "logk":
                continue
            change = shift - geo.initial
            np.testing.assert_allclose(change @ geo.basis.T @ geo.basis, change, atol=1e-12)
            draws = geo.generate(rng.normal(size=(2, 6)), [1, 8])
            self.assertEqual(draws.shape, (2, mask.sum()))
            self.assertGreaterEqual(draws.min(), geo.lo)
            self.assertLessEqual(draws.max(), geo.hi)
            with self.assertRaises(ValueError):
                geo.generate(np.zeros((2, 6)), [0, -1])
        with self.assertRaises(ValueError):
            Geology(np.ones_like(x), mask, "pca", 6)


class EggSplitTests(unittest.TestCase):
    def test_fixed_split(self):
        self.assertEqual(tuple(sorted(Random(7607).sample(range(1, 101), 20))), TEST)
        self.assertEqual(len(TRAIN), 80)
        self.assertFalse(set(TRAIN) & set(TEST))
        self.assertEqual(set(TRAIN) | set(TEST), set(range(1, 101)))

    def test_prefix_and_meter_errors(self):
        y = np.arange(12 * 20, dtype=float).reshape(1, 12, 20)
        a = split.history(y)
        self.assertEqual(a.shape, (1, 40))
        np.testing.assert_array_equal(a[0, :8], y[0, 2, 12:])
        np.testing.assert_array_equal(a[0, -8:], y[0, -1, 4:12])
        with self.assertRaises(ValueError):
            split.history(np.zeros((1, 120, 20)))
        self.assertAlmostEqual(split.R[0, 16], 0.35**2 * 60**2)
        self.assertEqual(split.R[0, 1], 0.0)
        np.linalg.cholesky(split.R)
        i, j = np.nonzero(split.R)
        np.testing.assert_array_equal(split.DIST[:, i], split.DIST[:, j])

    def test_forecast_increment_and_censoring(self):
        x = np.zeros((80, 120, 20))
        x[:, :, 0] = 4.0
        x[:, :, 12::2] = 1.0
        x[:, :, 2] = 1000 + np.arange(120)
        t = x[0].copy()
        t[:, 2] -= 550
        t[12:, 13] = t[12:, 1] = 1.0
        s = scoring.evaluate(x, t, 3)
        self.assertEqual(s["future_oil"]["crps"], 0.0)
        self.assertEqual(s["breakthrough"], dict(wells=4, squared_error=1.0))
        t[0, 13] = t[0, 1] = 1.0
        self.assertEqual(
            scoring.evaluate(x, t, 3)["breakthrough"], dict(wells=3, squared_error=0.0)
        )
        t[0, 1] = 50
        with self.assertRaises(ValueError):
            scoring.evaluate(x, t, 3)

    def test_partial_pairs_cannot_enter_full_scores(self):
        pairs = [(TEST[0], k) for k in split.METHODS] + [(TEST[1], "logk")]
        self.assertEqual(scoring.represented(pairs), TEST[:1])
        with self.assertRaises(ValueError):
            scoring.aggregate({TEST[0]: {}})
        with self.assertRaises(ValueError):
            scoring.represented([(TRAIN[0], "pca")])

    def test_no_wrap_in_channel_connectivity(self):
        from importlib import import_module

        sys.path.insert(0, str(ROOT / "bench"))
        try:
            check = import_module("geology_check")
        finally:
            sys.path.pop(0)
        self.assertEqual(check.component_fraction(np.array([[[1, 0, 1], [1, 0, 0]]], bool)), 2 / 3)
        self.assertEqual(check.component_fraction(np.zeros((1, 2, 2), bool)), 0.0)

    def test_paired_bootstrap(self):
        stats = scoring.paired(np.arange(20), np.arange(20) - 1)
        self.assertEqual(stats, dict(delta=-1.0, wins=20, ties=0, ci95=[-1.0, -1.0]))
        with self.assertRaises(ValueError):
            scoring.aggregate({})


class JointTests(unittest.TestCase):
    def test_observation_boundary(self):
        z = np.zeros(len(joint.NAMES))
        deck, case = joint.scenario(z, joint.HISTORY)
        self.assertEqual(len(case["intervals"]), 5)
        self.assertEqual(sum(x["days"] for x in case["intervals"]), 20)
        with self.assertRaises(ValueError):
            joint.observations([None] * len(joint.SCHEDULE), z)
        for i in range(len(z)):
            v = z.copy()
            v[i] = 1.0
            a, b = joint.scenario(v, joint.HISTORY)
            self.assertEqual(a != deck, i < 6)
            self.assertEqual(b != case, 6 <= i < 10)

    def test_controls_are_physical(self):
        for z in (-np.full(12, 50.0), np.full(12, 50.0)):
            p = dict(zip(joint.NAMES, joint.physical(z), strict=True))
            self.assertTrue(0 < p["choke"] <= 1.0)
            self.assertTrue(p["pi"] > 0 and p["kh"] > 0 and p["barrier"] > 0)
            self.assertTrue(0 < p["porosity"] < 1.0)
            self.assertTrue(0 < 0.45 * p["krw"] < 1.0)

    def test_bridge_if_built(self):
        binary = Path(os.environ.get("ESFLOW_JOINT", joint.BASE / "target/release/esflow-joint"))
        if not binary.is_file():
            self.skipTest("optional esflow-joint binary has not been built")
        z = np.zeros(12)
        (short,) = joint.batch(binary, [z], joint.HISTORY)
        (full,) = joint.batch(binary, [z], len(joint.SCHEDULE))
        self.assertEqual(short, full[: joint.HISTORY])
        for row in full:
            self.assertLessEqual(row["match_error_pa"], 1e-4)
            self.assertAlmostEqual(row["lift_m3_day"], row["separator_gas_m3_day"], places=9)
            self.assertAlmostEqual(row["exported_m3"]["gas"], 0.0, places=9)
            self.assertGreater(row["power_w"], 0.0)
            self.assertGreater(row["choke_drop_pa"], 0.0)
            self.assertAlmostEqual(
                row["p1"]["oil"] + row["p2"]["oil"], row["produced_m3_day"]["oil"], places=9
            )
        noisy = z.copy()
        noisy[-2:] = 2.0
        m = joint.measured(short[0], noisy)
        self.assertGreater(m[0], short[0]["produced_m3_day"]["oil"])
        self.assertTrue(0 < m[2] < 1)
