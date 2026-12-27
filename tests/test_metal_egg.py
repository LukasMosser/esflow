"""Offline regression checks for the local Egg continuation. No device is needed."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
except ModuleNotFoundError as e:
    raise unittest.SkipTest("install esflow[calibration]") from e

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bench"))
try:
    import metal_device
    import metal_egg
    import score_split
    from egg_split import SD, history, reference
    from metal_build import SNAPSHOT
finally:
    sys.path.pop(0)


class MetalTests(unittest.TestCase):
    def test_archived_qualification(self):
        q = json.loads((ROOT / "results/egg-metal/qualification.json").read_bytes())
        self.assertEqual(q["build"]["overlay"], SNAPSHOT)
        self.assertEqual(q["reference"], score_split.check_reference())
        self.assertEqual([r["end"] for r in q["batches"]], [12, 120])
        for batch in q["batches"]:
            cpu = reference(batch["training_ids"])[:, : batch["end"]]
            a = np.asarray(batch["values"])
            self.assertEqual(a.shape, cpu.shape)
            self.assertAlmostEqual(
                np.max(abs(a[:, -1, 2] / cpu[:, -1, 2] - 1)), batch["peak_relative_fopt"]
            )
            self.assertAlmostEqual(
                np.max(abs(a[:, :, :2] - cpu[:, :, :2])), batch["peak_field_rate"]
            )
            self.assertAlmostEqual(
                np.max(abs(history(a[:, :12]) - history(cpu[:, :12])) / SD),
                batch["peak_measurement_sd"],
            )
            for stat in batch["stats"]:
                self.assertEqual(stat["device"], q["device"])
                self.assertGreater(stat["metal_products"], 0)
                self.assertEqual(stat["metal_retries"], 0)

    def test_member_resume_rejects_changed_inputs(self):
        x = np.arange(240, dtype=float).reshape(1, 12, 20)

        def compute():
            return x, [{"metal_products": 20}], 0.0

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "one.npz"
            metal_egg.member(path, "key", 12, compute)
            a, _, _ = metal_egg.member(path, "key", 12, self.fail)
            np.testing.assert_array_equal(a, x[0])
            for key, days in (("other", 12), ("key", 120)):
                with self.assertRaises(ValueError):
                    metal_egg.member(path, key, days, self.fail)
            with np.load(path) as z:
                metadata = z["metadata"]
            np.savez(path, prediction=x[0] + 1, metadata=metadata)
            with self.assertRaises(ValueError):
                metal_egg.member(path, "key", 12, self.fail)

    def test_missing_dispatch(self):
        with self.assertRaisesRegex(ValueError, "Metal device"):
            metal_device.parse("", "", 12, 1)

    def test_mixed_devices(self):
        ident = score_split.TEST[0]
        jobs = {
            (ident, m): dict(backend="metal" if m == "latent" else "cuda", elapsed=1.0, steps=[])
            for m in score_split.METHODS
        }
        summary = score_split.device_summary(jobs, {})
        self.assertEqual(summary["mixed_ids"], [ident])
        self.assertEqual(summary["metal"]["cases"], 1)
        self.assertEqual(summary["cuda"]["cases"], 2)
        self.assertEqual(summary["metal"]["paired_ids"], [])
        self.assertEqual(summary["cuda"]["paired_ids"], [])
