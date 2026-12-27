"""Executed on the single GPU worker by modal_gpu.py."""

import json
import math
from pathlib import Path

from coupled import CASES, NAMES, Coupled, replay
from esflow.runner import Runner
from norne import study


def check_native(root):
    runs = []
    for devices in [[], [0]]:
        model = Coupled(root, Runner(1, devices))
        report = replay(model, 4, 23)
        runs.append(
            dict(
                report=report,
                backend=model.runner.backend,
                sha256=model.hashes,
                simulations=model.runs,
                steps=model.steps,
                trials=model.trials,
                max_abs_balance_sm3=model.max_balance,
            )
        )
    worst = 0.0
    checked = 0
    for key in ["prior", *CASES]:
        for field in NAMES:
            for a, b in zip(*(r["report"][key][field] for r in runs), strict=True):
                if not math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-7):
                    raise ValueError((key, field, a, b))
                worst = max(worst, abs(a - b))
                checked += 1
    return dict(runs=runs, max_difference=worst, checked=checked)


if __name__ == "__main__":
    report = {"errors": {}}
    for label, action in [
        ("norne", lambda: study(Path("darcy").resolve(), Runner(devices=[0]), n=4, steps=2)),
        ("coupled", lambda: check_native(Path("rumbal").resolve())),
    ]:
        try:
            report[label] = action()
            print(label, "completed", flush=True)
        except Exception as exc:
            report["errors"][label] = str(exc)[:1200]
            print(label, "failed", str(exc)[:1200], flush=True)
        Path("report.json").write_text(json.dumps(report, allow_nan=False))
