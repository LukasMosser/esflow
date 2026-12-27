"""Offline regressions for date isolation, per-well accounting and event scores."""

import gzip
import importlib
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
try:
    fit = importlib.import_module("egg_forecast")
    scoring = importlib.import_module("egg_score")
finally:
    sys.path.pop(0)


class EggProtocol(unittest.TestCase):
    def test_ignore_future(self):
        rows = {d: {} for d in range(30, fit.HISTORY + 1, 30)}
        for j, (day, key, *_) in enumerate(fit.OBS):
            rows[day][key] = j
        self.assertEqual(fit.history(rows), list(range(40)))
        rows[390] = object()
        self.assertEqual(fit.observations(rows), list(range(40)))
        with self.assertRaises(ValueError):
            fit.history(rows)
        del rows[30]
        with self.assertRaises(ValueError):
            fit.observations(rows)

    def test_local_likelihood(self):
        idx, sd = fit.local(15 + 42 * 60)
        self.assertEqual(sd[idx.index(0)], 60.0)
        self.assertEqual(sd[idx.index(1)], 35.0)
        self.assertNotIn(39, idx)
        for j, s in zip(idx, sd, strict=True):
            self.assertGreaterEqual(s, fit.OBS[j][2])
        # Two identical parameters with common noise must receive the same update.
        x = [[1.0, -5.0, 1.0], [3.0, -4.0, 3.0], [5.0, -3.0, 5.0]]
        y = [[a[0]] * 40 for a in x]
        z = [[0.5] * 40, [-0.25] * 40, [0.75] * 40]
        a, n = fit.analysis(x, y, [9.0] * 40, z, 4.0, {15 + 42 * 60: [0, 2]}, (-1.0, 8.0))
        self.assertEqual([r[0] for r in a], [r[2] for r in a])
        self.assertEqual([r[1] for r in a], [-5.0, -4.0, -3.0])
        # Repeated observations of a scalar with sample variance 4 and alpha 4.
        # A negative perturbation can legitimately move an individual member down.
        precision = math.fsum(1 / s**2 for s in sd)
        for src, dst, draw in zip(x, a, z, strict=True):
            innovation = math.fsum(
                (9.0 - src[0] + 2 * s * draw[j]) / s**2 for j, s in zip(idx, sd, strict=True)
            )
            self.assertAlmostEqual(dst[0], src[0] + innovation / (1 + precision), places=12)
        self.assertEqual(n, 0)

    def test_cumulative_crossing(self):
        rows = {60: dict(FOPR=100, FWPR=0), 30: dict(FOPR=99, FWPR=1), 90: dict(FOPR=0, FWPR=60)}
        self.assertEqual(scoring.first(rows, "field", 0.01), 30)
        self.assertEqual(scoring.first(rows, "field", 0.50), 90)
        self.assertIsNone(scoring.first({60: rows[60]}, "field", 0.01))
        with self.assertRaises(ValueError):
            scoring.water_cut(0, 0)
        # Half the members have already crossed, half never do. P(T<=t)=1/2.
        result = scoring.timing([60, None], 450)
        self.assertEqual(result["mean_brier"], 0.25)
        self.assertEqual(result["by_cutoff"], 0.5)
        self.assertEqual(result["median"], 60)
        self.assertIsNone(result["q90"])
        self.assertEqual(scoring.timing([None], None)["mean_brier"], 0)
        self.assertAlmostEqual(scoring.timing([420], 390)["mean_brier"], 1 / 108)

    def test_exclude_observed_breakthrough(self):
        def make(first, rest):
            return {
                d: {
                    f"W{p}PR_{w}": 100 - c if p == "O" else c
                    for w, c in zip(fit.WELLS, [value, 0, 0, 0])
                    for p in ("O", "W")
                }
                for d, value in [(360, first), (390, rest)]
            }

        result = scoring.events(make(10, 10), {"prior": [make(0, 0)]}, 0.01)
        self.assertEqual(result["eligible"], 3)
        self.assertEqual(result["mean_brier"]["prior"], 0.0)
        self.assertEqual(result["wells"]["PROD1"]["prior"]["mean_brier"], 1.0)

    def test_increment_from_own_history(self):
        def trajectory(start, stop):
            return {360: {"FOPT": start}, 3600: {"FOPT": stop}}

        t = trajectory(10, 15)
        result = scoring.total(t, {"prior": [trajectory(5, 10), trajectory(20, 25)]}, "FOPT", True)
        self.assertEqual(result["truth"], 5.0)
        self.assertEqual(result["prior"]["crps"], 0.0)

    def test_well_and_phase_accounting(self):
        record = dict(
            stats=dict(
                active_cells=18553,
                report_steps=1,
                accepted_steps=10,
                max_cnv=1e-5,
                max_balance=1e-8,
                inventory_error=[0.0, 0.0, 0.0],
            ),
            field="day,FOPR,FWPR,FGPR,FGIR,FGPT,FGIT\n30,4,8,0,0,0,0\n",
            wells=[f"PROD,30,{w},1,2,0" for w in fit.WELLS],
        )
        self.assertEqual(fit.parse(record, 30)[1], 0.0)
        for change in (
            "PROD,30,PROD1,1,2,1",
            "PROD,30,PROD1,2,2,0",
            "PROD,30,PROD1,1,nan,0",
            "PROD,30,PROD2,1,2,0",
        ):
            record["wells"][0] = change
            with self.assertRaises(ValueError):
                fit.parse(record, 30)

    def test_manifest_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "frozen.json").write_text("{}")
            (p / "truth.json").write_text('{"frozen_sha256":"other"}')
            with self.assertRaisesRegex(ValueError, "manifest changed"):
                scoring.load(p)


class ArchivedEgg(unittest.TestCase):
    def test_rescore_all_forecasts(self):
        folder = ROOT / "results/egg-life"
        result, curves = scoring.evaluate(folder)
        saved = json.loads((folder / "scores.json").read_bytes())
        stored_curves = json.loads(gzip.decompress((folder / "curves.json.gz").read_bytes()))
        self.assertEqual(len(result["forecast_dates"]), 108)
        self.assertEqual(result["work"]["simulations"], 502)
        self.assertEqual(result["work"]["report_steps"], 27732)
        self.assertEqual(result["breakthrough"]["eligible"], 3)
        self.assertEqual(result["work"]["max_abs_inventory_error"][2], 0.0)
        self.assertLessEqual(result["work"]["max_well_sum_error"], 1e-7)
        self.assertTrue(math.isfinite(result["incremental"]["FOPT"]["posterior"]["crps"]))
        self.assertEqual(result, saved)
        self.assertEqual(curves, stored_curves)


if __name__ == "__main__":
    unittest.main()
