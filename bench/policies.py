"""Stress-test posterior schedule choice under different oil handling limits."""

import argparse
import json
from pathlib import Path

from coupled import ECON, ROOT, Coupled
from esflow.optimize import optimize
from esflow.runner import Runner


def study(model, archive):
    if archive["sha256"] != model.hashes:
        raise ValueError("reproduce coupled history using these inputs first")
    (case,) = [r for r in archive["runs"] if r["seed"] == 23]
    members = case["posterior_log_multipliers"]
    policies = [r["policy"] for r in case["optimization"]["candidates"]]
    samples = [model.batch(members, policy=policy, peaks=True) for policy in policies]
    tests = []
    for limit in (73.0, 74.0, 75.0):

        def simulate(policy, models):
            return [(npv, peak > limit) for npv, peak in samples[policies.index(policy)]]

        result = optimize(
            policies,
            members,
            simulate,
            **{k: ECON[k] for k in ("tail", "aversion", "max_violation")},
        )
        tests.append(dict(cap_sm3_day=limit, **result))
    return dict(
        seed=23,
        members=len(members),
        assumptions=ECON,
        studies=tests,
        npv_peak_oil_sm3_day=samples,
        runs=model.runs,
        steps=model.steps,
        trials=model.trials,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rumbal", type=Path, default=ROOT.parent / "rumbal")
    p.add_argument("--archive", type=Path, default=ROOT / "results/coupled.json")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    data = study(Coupled(args.rumbal, Runner(4)), json.loads(args.archive.read_text()))
    args.output.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    for run in data["studies"]:
        print(
            run["cap_sm3_day"],
            run["best_index"],
            [r["violation_probability"] for r in run["candidates"]],
        )
