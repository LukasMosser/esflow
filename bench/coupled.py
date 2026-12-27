"""Replay the two-well pilot through the PyO3 kernel and evaluate common policies."""

import argparse
import copy
import hashlib
import json
from math import exp, fsum, isclose, log
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from esflow import score, update, validate_schedule
from esflow.optimize import economics, optimize
from esflow.runner import Runner, rumbal

ROOT = Path(__file__).resolve().parents[1]
DAY = 86400
SIGMA = [1.5, 1.5, 1.5, 1.25, 0.04]
MEDIANS = [0.9, 1.15, 1.03]
LOG_SD = [0.25, 0.25, 0.05]
NAMES = [
    "field_oil_d1",
    "field_oil_d2",
    "field_oil_d3",
    "p1_oil_d3",
    "manifold_mpa_d3",
    "field_oil_d4",
    "trunk_drop_mpa_d7",
]
CASES = {"field": 3, "field_p1": 4, "field_p1_pressure": 5}
ALPHAS = [4.0] * 4


class Coupled:
    def __init__(self, root, runner):
        self.runner = runner
        self.exe = root / "target/release/rumbal-darcy"
        base = root / "bench/native/cases/shared_manifold"
        self.case = json.loads(base.with_suffix(".json").read_text())
        self.deck = base.with_suffix(".DATA").read_text()
        self.hashes = {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [self.exe, base.with_suffix(".DATA"), base.with_suffix(".json")]
        }
        self.runs = 0
        self.steps = 0
        self.trials = 0
        self.max_balance = 0.0

    def batch(self, members, future=True, policy=None, *, peaks=False):
        def evaluate(i, x, env):
            a, b, diam = map(exp, x)
            deck = self.deck
            for base, mult in [(0.48, a), (0.36, b)]:
                key = f"OPEN * {base} 0.5 /"
                if deck.count(key) != 1:
                    raise ValueError("unexpected completion")
                deck = deck.replace(key, f"OPEN * {base * mult:.17g} 0.5 /")
            case = copy.deepcopy(self.case)
            (trunk,) = [
                link
                for link in case["network"]["links"]
                if (link["from"], link["to"]) == ("M", "S")
            ]
            trunk["pipe"]["diameter_m"] *= diam
            if not future:
                case["schedule"] = case["schedule"][:1]
            else:
                case["schedule"][1]["shut_wells"] = ["P1"]
                if policy is not None:
                    case["schedule"][1]["separator_pressure_pa"] = policy["mpa"] * 1e6
                    case["schedule"][1]["shut_wells"] = policy["shut"]
            path = Path(tmp) / f"{i}.DATA"
            path.write_text(deck)
            s = rumbal(self.exe, case, env, deck=path, backend=self.runner.backend)["states"]
            if [step["time_s"] for step in s] != [d * DAY for d in range(1, 9 if future else 4)]:
                raise ValueError("report clock changed")
            if policy is None:
                y = [v["production_sm3_s"]["oil"] * DAY for v in s[:3]]
                y.extend(
                    [
                        s[2]["wells"]["P1"]["rate_sm3_s"]["oil"] * DAY,
                        s[2]["gathering"]["pressures_pa"]["M"] / 1e6,
                    ]
                )
                if future:
                    if s[3]["modes"]["P1"] != "shut" or s[6]["modes"]["P1"] != "flowing":
                        raise ValueError("unexpected policy")
                    p = s[6]["gathering"]["pressures_pa"]
                    y.extend([s[3]["production_sm3_s"]["oil"] * DAY, (p["M"] - p["S"]) / 1e6])
            else:
                y = economics(
                    s,
                    3 * DAY,
                    ECON["netback"],
                    annual_discount=ECON["annual_discount"],
                    limits=ECON["limits"],
                )
                if peaks:
                    peak = max(
                        (b["exported_sm3"]["oil"] - a["exported_sm3"]["oil"])
                        * DAY
                        / (b["time_s"] - a["time_s"])
                        for a, b in zip(s[2:], s[3:])
                    )
                    y = (y[0], peak)
            return (
                y,
                len(s),
                sum(v["trials"] for v in s),
                max(abs(e) for v in s for e in v["balance_error_sm3"].values()),
            )

        with TemporaryDirectory() as tmp:
            batch = self.runner.map(evaluate, members)
        self.runs += len(batch)
        self.steps += sum(v[1] for v in batch)
        self.trials += sum(v[2] for v in batch)
        self.max_balance = max(self.max_balance, max(v[3] for v in batch))
        return [v[0] for v in batch]


ECON = dict(
    netback={"oil": 400.0, "gas": 0.05, "water": -12.0},
    limits={"oil": 75.0},
    annual_discount=0.1,
    tail=0.1,
    aversion=0.25,
    max_violation=0.1,
)


def replay(model, n, seed, do_policy=False):
    validate_schedule(ALPHAS)
    rng = Random(seed)
    prior = [[rng.gauss(log(m), s) for m, s in zip(MEDIANS, LOG_SD)] for _ in range(n)]
    errors = [[[rng.gauss(0, 1) for _ in SIGMA] for _ in prior] for _ in ALPHAS]
    truth = model.batch([[0.0, 0.0, 0.0]])[0]
    obs = Random(27)
    data = [v + obs.gauss(0, s) for v, s in zip(truth, SIGMA)]
    result = dict(seed=seed, truth=dict(zip(NAMES, truth)), data=dict(zip(NAMES, data)))

    def summarize(rows):
        return {
            k: [summary["q10"], summary["median"], summary["q90"]]
            for k, v, t in zip(NAMES, zip(*rows), truth)
            for summary in [score(v, t)]
        }

    y0 = model.batch(prior)
    result["prior"] = summarize(y0)
    for name, m in CASES.items():
        x, y = prior, y0
        for k, alpha in enumerate(ALPHAS):
            x = update(
                x, [v[:m] for v in y], data[:m], alpha, [v[:m] for v in errors[k]], sigma=SIGMA[:m]
            )
            y = model.batch(x, k + 1 == len(ALPHAS))
        result[name] = summarize(y)
    result["posterior_log_multipliers"] = x
    if do_policy:
        policies = [dict(mpa=p, shut=w) for p in (3.0, 5.0, 7.0) for w in ([], ["P1"])]
        result["optimization"] = optimize(
            policies,
            x,
            lambda policy, x: model.batch(x, policy=policy),
            **{k: ECON[k] for k in ("tail", "aversion", "max_violation")},
        )
    return result


def compare(runs, reference):
    worst = 0.0
    count = 0
    for entry in runs:
        (ref,) = [r for r in reference["runs"] if r["seed"] == entry["seed"]]
        for label in ["prior", *CASES]:
            for name in NAMES:
                for a, b in zip(entry[label][name], ref[label][name], strict=True):
                    if not isclose(a, b, rel_tol=1e-9, abs_tol=1e-9):
                        raise ValueError((entry["seed"], label, name, a, b))
                    worst = max(worst, abs(a - b))
                    count += 1

    def width(label, k):
        return fsum(r[label][k][2] - r[label][k][0] for r in runs) / len(runs)

    return dict(
        checked=count,
        max_abs_error=worst,
        oil_width_reduction=1 - width("field_p1", NAMES[5]) / width("field", NAMES[5]),
        pressure_width_reduction=1
        - width("field_p1_pressure", NAMES[6]) / width("field_p1", NAMES[6]),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rumbal", type=Path, default=ROOT.parent / "rumbal")
    p.add_argument("--devices", nargs="+", type=int, default=[])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    model = Coupled(args.rumbal, Runner(args.workers, args.devices))
    runs = [replay(model, 128, seed, seed == 23) for seed in [23, 24, 25]]
    comparison = compare(runs, json.loads((ROOT / "results/reference/results.json").read_text()))
    evidence = dict(
        backend=model.runner.backend,
        sha256=model.hashes,
        alphas=ALPHAS,
        sigma=SIGMA,
        n=128,
        comparison=comparison,
        runs=runs,
        economics=ECON,
        simulations=model.runs,
        steps=model.steps,
        trials=model.trials,
        max_abs_component_balance_sm3=model.max_balance,
    )
    args.output.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    print(comparison)
