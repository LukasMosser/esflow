"""Cross-check the extension against a dense independent calculation."""

import importlib.util
import json
import math
import unittest
from pathlib import Path
from random import Random

import esflow
from esflow.geo import bounded, connectivity, spatial
from esflow.models import read
from esflow.optimize import economics, optimize
from esflow.runner import Runner

ROOT = Path(__file__).resolve().parents[1]


def reference_module():
    spec = importlib.util.spec_from_file_location("pilot", ROOT / "results/reference/pilot.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Smoother(unittest.TestCase):
    def test_observation_and_member_space(self):
        rng = Random(901)
        for n, m in [(4, 10), (12, 3), (8, 8)]:

            def matrix(k):
                return [[rng.gauss(0, 1) for j in range(k)] for i in range(n)]

            x, y, z = matrix(6), matrix(m), matrix(m)
            sigma = [0.2 + j * 0.03 for j in range(m)]
            d = [float(i) for i in range(m)]
            ref = reference_module().update(x, y, d, sigma, 2.0, z)
            for loc in (None, [[1.0] * m for _ in range(6)]):
                actual = esflow.update(x, y, d, 2.0, z, sigma=sigma, localization=loc)
                for a, b in zip(actual, ref, strict=True):
                    for i, j in zip(a, b, strict=True):
                        self.assertAlmostEqual(i, j, places=10)

    def test_permuted_correlated_problem(self):
        # Use prescribed innovations of zero noise to isolate the observation permutation.
        x = [[-1.0], [1.0], [2.0]]
        y = [[2.0, 3.0, 0.8, 1.0], [1.0, 1.0, 0.3, 0.2], [2.0, 1.0, 0.7, 2.0]]
        c = [[3.0, 0.4, 0.2, 0.3], [0.4, 2.0, 0.1, 0.1], [0.2, 0.1, 0.6, 0.1], [0.3, 0.1, 0.1, 1.0]]
        loc = [[0.1, 1.0, 0.0, 0.4]]
        z = [[0.0] * 4] * 3
        d = [0.0, 0.2, 1.0, 0.3]
        a = esflow.update(x, y, d, 1.0, z, covariance=c, localization=loc)
        b = esflow.update(
            x,
            [v[::-1] for v in y],
            d[::-1],
            1.0,
            z,
            covariance=[r[::-1] for r in c[::-1]],
            localization=[loc[0][::-1]],
        )
        for lhs, rhs in zip(a, b):
            self.assertAlmostEqual(lhs[0], rhs[0], places=12)

    def test_prior_is_immutable_and_chunked_update_uses_identical_noise(self):
        x = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]

        def f(a):
            return [[v[0]] for v in a]

        def run(chunk):
            return esflow.assimilate(
                x, f, [4.0], [0.5], steps=2, localization=[[1.0], [0.0]], chunk=chunk
            )

        a = run(1)
        self.assertEqual(a, run(None))
        self.assertEqual([v[1] for v in a["models"]], [2.0, 4.0, 6.0])
        self.assertEqual(x[0], [1.0, 2.0])
        self.assertEqual(a["predictions"], f(a["models"]))

    def test_tempering_and_callback_count(self):
        visited = []

        def f(x):
            visited.append(x)
            return x

        a = esflow.assimilate([[0.0], [3.0], [6.0]], f, [10.0], [1.0], adaptive=True, steps=6)
        self.assertAlmostEqual(sum(1 / v for v in a["alphas"]), 1.0)
        self.assertGreater(len(a["alphas"]), 1)
        self.assertEqual(len(visited), len(a["alphas"]) + 1)

    def test_validation(self):
        for kw in [
            dict(alphas=[2.0]),
            dict(steps=0),
            dict(chunk=-1),
            dict(localization=[[-1.0]]),
            dict(noise=[]),
        ]:
            with self.assertRaises(ValueError):
                esflow.assimilate(
                    [[0.0], [1.0]], lambda _: self.fail("should validate first"), [1.0], [1.0], **kw
                )
        with self.assertRaises(ValueError):
            esflow.assimilate(
                [[0.0], [1.0]], lambda _: self.fail("bad covariance"), [1.0], covariance=[[-1.0]]
            )
        with self.assertRaises(ValueError):
            esflow.assimilate([[0.0], [1.0]], lambda _: [[0.0], [math.nan]], [1.0], [1.0])
        with self.assertRaises(ValueError):
            esflow.score([], 0.0)

    def test_empirical_score(self):
        s = esflow.score([1.0, 2.0, 4.0], 2.0)
        self.assertAlmostEqual(s["crps"], 1 / 3)
        self.assertTrue(s["covered"])
        self.assertAlmostEqual(s["median"], 2.0)

    def test_network_and_grid(self):
        cells = ["p1", "p2", "isolated"]
        w = connectivity(
            cells, ["M"], [("p1", "well", 0.4), ("well", "M", 0.6), ("p2", "M", 2.0)], 1.0
        )
        self.assertAlmostEqual(w[0][0], 5 / 24)
        self.assertEqual(w[1:], [[0.0], [0.0]])
        self.assertEqual(spatial([(0, 0), (3, 0)], [(0, 0)], (1, 1)), [[1.0], [0.0]])
        self.assertEqual(bounded(0.0, 0.1, 0.3), 0.2)
        self.assertEqual(bounded(-1000.0, 0.1, 0.3), 0.1)
        self.assertEqual(read({"a/b": [{"x~y": 2}]}, "/a~1b/0/x~0y"), 2)

    def test_cpu_gpu_runner(self):
        runner = Runner(devices=[2, 3])
        rows = runner.map(lambda i, x, env: (i, x, env["CUDA_VISIBLE_DEVICES"]), range(25))
        self.assertEqual([r[0] for r in rows], list(range(25)))
        self.assertTrue(all(i == x and dev in {"2", "3"} for i, x, dev in rows))
        with self.assertRaisesRegex(RuntimeError, "member 0"):
            runner.map(lambda *a: 1 / 0, [0])
        with self.assertRaises(ValueError):
            Runner(devices=[1, 1])

    def test_archive_matches_pilot(self):
        expected = json.loads((ROOT / "results/reference/results.json").read_text())
        live = json.loads((ROOT / "results/coupled.json").read_text())
        self.assertEqual(live["comparison"]["checked"], 252)
        for a, b in zip(live["runs"], expected["runs"], strict=True):
            for key in ("prior", "field", "field_p1", "field_p1_pressure"):
                self.assertEqual(a[key].keys(), b[key].keys())
                for label in b[key]:
                    for v, w in zip(a[key][label], b[key][label], strict=True):
                        self.assertTrue(math.isclose(v, w, rel_tol=1e-9, abs_tol=1e-9))


class Decisions(unittest.TestCase):
    def test_common_policy(self):
        policies = {"risky": [(-4.0, True), (20.0, False)], "safe": [(5.0, False), (5.0, False)]}

        def choose(**kwargs):
            return optimize(list(policies), [0, 1], lambda name, x: policies[name], **kwargs)[
                "best_index"
            ]

        self.assertEqual(choose(aversion=0.0, max_violation=0.5), 0)
        self.assertEqual(choose(aversion=0.0, max_violation=0.49), 1)
        self.assertEqual(choose(aversion=1.0, max_violation=0.5), 1)
        with self.assertRaises(ValueError):
            optimize(["a"], [1, 2], lambda *args: [(0.0, False)])
        self.assertIsNone(optimize(["a"], [1], lambda *args: [(0.0, True)])["best_index"])

    def test_discount_and_incremental_limits(self):
        def state(day):
            return dict(
                time_s=day * 86400,
                exported_sm3=dict(oil=day * 2, water=day * 3, gas=day * 4),
                injected_sm3=dict(oil=0.0, water=day, gas=0.0),
            )

        rows = [state(1), state(3)]
        price = dict(oil=100.0, water=-10.0, gas=2.0)
        result = economics(
            rows, 86400, price, annual_discount=0.1, injection_cost=5.0, limits={"oil": 2.0}
        )
        self.assertAlmostEqual(result[0], 346.0 * math.exp(-0.1 * 2 / 365.25))
        self.assertFalse(result[1])
        self.assertTrue(economics(rows, 86400, price, limits={"gas": 3.99})[1])
        with self.assertRaises(ValueError):
            economics(rows, 2 * 86400, price)
