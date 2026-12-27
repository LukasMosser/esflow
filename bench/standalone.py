"""Run a Rumbal gas fit and an independent surface equipment calibration."""

import argparse
import hashlib
import json
from pathlib import Path
from random import Random

from esflow import assimilate, score
from esflow.geo import bounded
from esflow.models import Rumbal
from esflow.runner import Runner


def study(root):
    exe = root / "target/release/rumbal"
    rng = Random(801)

    def prior(p):
        return [[rng.gauss(0, 1) for _ in range(p)] for i in range(128)]

    cases = root / "examples"
    job = json.loads((cases / "history_match.json").read_text())
    params = job["parameters"]
    gas = Rumbal(
        Runner(4),
        exe,
        job["model"],
        [p["path"] for p in params],
        lambda x: [bounded(v, p["lower"], p["upper"]) for v, p in zip(x, params, strict=True)],
    )
    fit = [o for o in job["observations"] if not o.get("holdout")]
    (hold,) = [o for o in job["observations"] if o.get("holdout")]
    gas_fit = assimilate(
        prior(len(params)),
        lambda x: gas.predict(x, [o["path"] for o in fit]),
        [o["measured"] for o in fit],
        [o["sigma"] for o in fit],
        seed=71,
    )
    hold_values, forecast = zip(*gas.predict(gas_fit["models"], [hold["path"], *job["forecasts"]]))
    # Synthetic ESP gain uncertainty, with an independent forecast at a reduced speed.
    model = json.loads((cases / "surface.json").read_text())
    pump = model["network"]["links"][0]
    if pump["id"] != "pump":
        raise ValueError("unexpected surface topology")
    path = "/network/links/0/machine/shutoff_head_m"

    def adapter():
        return Rumbal(Runner(4), exe, model, [path], lambda x: [scale * bounded(x[0], 0.8, 1.2)])

    scale = pump["machine"]["shutoff_head_m"]
    sim = adapter()

    def obs(x):
        return sim.predict(x, ["/pressures_pa/W1"])

    data = obs([[0.0]])[0]
    surf_fit = assimilate(prior(1), obs, data, [25000.0], seed=72)
    pump["machine"]["speed_ratio"] = 0.90
    sim2 = adapter()

    def pressure(x):
        return [v[0] for v in sim2.predict(x, ["/pressures_pa/W1"])]

    truth = pressure([[0.0]])[0]
    return dict(
        binary_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
        n=128,
        gas=dict(
            holdout_pa=hold["measured"],
            holdout=score(hold_values, hold["measured"]),
            forecast_true_pa=6e6,
            forecast=score(forecast, 6e6),
        ),
        surface=dict(
            history_w1_pa=data[0],
            speed_ratio=0.90,
            truth_pa=truth,
            forecast=score(pressure(surf_fit["models"]), truth),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rumbal", type=Path, default=Path(__file__).resolve().parents[2] / "rumbal")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(json.dumps(study(args.rumbal), indent=2, allow_nan=False) + "\n")
