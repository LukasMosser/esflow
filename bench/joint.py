"""Joint synthetic FIELD history match and blind intervention with Rumbal and Darcy."""

import copy
import json
import tempfile
from pathlib import Path

import numpy as np
from esflow.runner import Runner, run

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "joint"
DECK = (BASE / "reservoir.DATA.in").read_text()
SURFACE = json.loads((BASE / "surface.json").read_text())
NAMES = (
    "kh",
    "porosity",
    "krw",
    "barrier",
    "skin",
    "pi",
    "esp_head",
    "lift",
    "roughness",
    "choke",
    "meter",
    "allocation",
)
CENTRE = np.array([1.0, 0.2, 1.0, 1.0, 1.5, 1.0, 140.0, 1.0, 0.00008, 0.75, 1.0, 0.0])
RANGE = np.array([0.42, 0.045, 0.45, 0.88, 3.0, 0.48, 65.0, 0.4, 0.00007, 0.19, 0.08, 0.10])
# days, separator MPa, injection m³/day, speed, choke opening, lift Sm³/day
SCHEDULE = (
    (1, 3.8, 75, 0.90, 0.77, 1500),
    (3, 4.1, 90, 0.80, 0.61, 1750),
    (4, 3.5, 65, 1.0, 0.95, 1250),
    (5, 3.8, 95, 0.86, 0.70, 1950),
    (7, 4.2, 80, 0.94, 0.85, 1600),
    (6, 3.2, 105, 1.03, 0.90, 2100),
    (8, 3.4, 110, 1.0, 0.85, 2000),
    (10, 3.6, 95, 0.93, 0.72, 1800),
)
HISTORY = 5


def physical(z):
    z = np.asarray(z)
    if z.shape[-1] != len(NAMES) or not np.isfinite(z).all():
        raise ValueError("invalid state")
    return CENTRE + RANGE * np.tanh(z * 0.65)


def scenario(z, stop):
    if stop not in (HISTORY, len(SCHEDULE)):
        raise ValueError("unknown horizon")
    p = dict(zip(NAMES, physical(z), strict=True))
    kh = [
        v * p["barrier" if i % 4 == 1 else "kh"]
        for i, v in enumerate((6, 0.1, 7, 6, 4, 0.08, 5, 9))
    ]
    text = DECK.format(
        porosity=p["porosity"],
        kh=" ".join(map(str, kh)),
        skin=p["skin"],
        pi=p["pi"],
        kw1=0.1 * p["krw"],
        kw2=0.45 * p["krw"],
    )
    intervals = []
    for days, pressure, injection, speed, opening, lift in SCHEDULE[:stop]:
        net = copy.deepcopy(SURFACE["network"])
        pump, branch, _, _, trunk = net["links"]
        pump["machine"].update(shutoff_head_m=p["esp_head"], speed_ratio=speed)
        branch["choke"].update(discharge_coefficient=p["choke"], opening_fraction=opening)
        net["gas_lift"][0]["gas_sm3_s"] = lift * p["lift"] / 86400.0
        trunk["pipe"]["roughness_m"] = p["roughness"]
        intervals.append(
            dict(days=days, network=net, injection_m3_day=injection, separator_pa=pressure * 1e6)
        )
    return text, dict(fluid=SURFACE["fluid"], intervals=intervals)


def batch(binary, models, stop, workers=5):
    def member(index, z, env):
        text, case = scenario(z, stop)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "joint.DATA"
            path.write_text(text)
            result = json.loads(run([binary, path], env, case, timeout=45).stdout)
        if len(result) != stop:
            raise ValueError("incomplete history")
        return result

    return Runner(workers).map(member, models)


# Field production is measured with a common calibration error. P2 is implicit in
# the allocation, so only the P1 oil fraction is an additional observation.
SENSORS = (
    "oil",
    "water",
    "p1_share",
    "injection",
    "p1_block",
    "p2_block",
    "p1_bhp",
    "p2_bhp",
    "wh1",
    "manifold",
    "shaft_w",
    "gas",
)
SIGMA = np.array([1.2, 0.85, 0.015, 1.0, 45e3, 45e3, 30e3, 30e3, 7e3, 5e3, 16.0, 50.0])
LIMITS = ("transfer_error_m3_day", "balance_m3", "match_error_pa", "pipe_error_pa", "cnv", "mb")
CAUSES = {
    "kh": -1.5,
    "skin": 1.5,
    "pi": -1.5,
    "esp_head": -1.5,
    "lift": -1.5,
    "roughness": 1.5,
    "choke": -1.5,
    "meter": -1.5,
}


def measured(row, z):
    meter, allocation = physical(z)[-2:]
    oil, water = row["produced_m3_day"]["oil"], row["produced_m3_day"]["water"]
    share = row["p1"]["oil"] / oil
    # Transfer a bounded portion of the smaller share, preserving the field total.
    share += allocation * min(share, 1 - share)
    return [
        oil * meter,
        water * meter,
        share,
        row["injection_m3_day"],
        row["blocks_pa"][0],
        row["blocks_pa"][2],
        *row["bhp_pa"],
        row["pressure_pa"]["WH1"],
        row["pressure_pa"]["M"],
        row["power_w"],
        row["separator_gas_m3_day"],
    ]


def observations(states, z):
    if len(states) != HISTORY:
        raise ValueError("only historical states are accepted")
    return np.array([measured(s, z) for s in states])


def forecasts(states):
    if len(states) != len(SCHEDULE):
        raise ValueError("incomplete forecast")
    return np.array(
        [
            [
                s["produced_m3_day"]["oil"],
                s["produced_m3_day"]["water"],
                s["power_w"],
                s["separator_gas_m3_day"],
            ]
            for s in states[HISTORY:]
        ]
    )


def truths():
    for name, value in CAUSES.items():
        z = np.zeros(len(NAMES))
        z[NAMES.index(name)] = value
        yield name, z
    yield "mixed", np.array([-0.75, 0.6, 0.5, -0.9, 0.8, -0.65, -0.7, -0.8, 0.8, -0.95, -0.5, 0.7])


def protocol(binary, workers, repeats):
    import esflow
    from egg_driver import sha
    from esflow.evaluation import forecast_scores

    maximum = dict.fromkeys(LIMITS, 0.0)
    counts = dict(simulations=0, intervals=0, pressure_trials=0)

    def simulate(x, stop):
        results = batch(binary, x, stop, workers)
        counts["simulations"] += len(x)
        for states in results:
            for row in states:
                counts["intervals"] += 1
                counts["pressure_trials"] += row["trials"]
                for key in LIMITS:
                    maximum[key] = max(maximum[key], row[key])
        return results

    if repeats < 1:
        raise ValueError("need positive repetitions")
    cases = dict(truths())
    true_states = simulate(list(cases.values()), len(SCHEDULE))
    rows = []
    for repeat in range(repeats):
        rng = np.random.default_rng(881 + repeat)
        prior = rng.normal(size=(80, len(NAMES)))
        prior -= prior.mean(axis=0)
        prior /= prior.std(axis=0, ddof=1)
        train = simulate(prior, len(SCHEDULE))
        samples = np.array([forecasts(s) for s in train])
        for (name, z), states in zip(cases.items(), true_states, strict=True):
            data = observations(states[:HISTORY], z) + SIGMA * rng.normal(
                size=(HISTORY, len(SIGMA))
            )
            truth = forecasts(states)
            noise = rng.normal(size=(4, 80, HISTORY, len(SIGMA)))

            def score(samples):
                return {
                    k: forecast_scores(samples[:, :, i], truth[:, i])
                    for i, k in enumerate(("oil", "water", "power", "gas"))
                }

            for design, m in (("field", 2), ("instrumented", len(SIGMA))):
                # Paired observation errors, perturbations and prior across sensor designs.
                def forward(x):
                    if np.array_equal(x, prior):
                        histories = [s[:HISTORY] for s in train]
                    else:
                        histories = simulate(x, HISTORY)
                    return [
                        observations(s, v)[:, :m].ravel().tolist()
                        for s, v in zip(histories, x, strict=True)
                    ]

                fit = esflow.assimilate(
                    prior.tolist(),
                    forward,
                    data[:, :m].ravel().tolist(),
                    sigma=np.tile(SIGMA[:m], HISTORY).tolist(),
                    steps=4,
                    noise=noise[:, :, :, :m].reshape(4, 80, -1).tolist(),
                )
                post = np.array(fit["models"])
                state = simulate(post, len(SCHEDULE))
                # Prefix of the blind intervention run must replay the fitted history.
                prefix = np.array(
                    [
                        observations(s[:HISTORY], x)[:, :m].ravel()
                        for s, x in zip(state, post, strict=True)
                    ]
                )
                np.testing.assert_array_equal(prefix, fit["predictions"])
                shift = post.mean(0)
                top = NAMES[int(np.argmax(abs(shift)))]
                correct = None
                if name in CAUSES:
                    correct = bool(top == name and shift[NAMES.index(name)] * CAUSES[name] > 0)
                rows.append(
                    dict(
                        repeat=repeat,
                        case=name,
                        design=design,
                        top=top,
                        correct=correct,
                        latent_mean=shift.tolist(),
                        latent_std=post.std(0, ddof=1).tolist(),
                        physical_quantiles=np.quantile(
                            physical(post), [0.1, 0.5, 0.9], axis=0
                        ).tolist(),
                        latent_rmse=float(np.mean((shift - z) ** 2) ** 0.5),
                        target=z.tolist(),
                        prior=score(samples),
                        posterior=score(np.array([forecasts(s) for s in state])),
                        pre_update_mse=fit["pre_update_mse"],
                    )
                )
            print(
                repeat,
                name,
                [(v["top"], round(v["posterior"]["oil"]["crps"], 2)) for v in rows[-2:]],
                flush=True,
            )
    summary = {}
    for design in ("field", "instrumented"):
        subset = [v for v in rows if v["design"] == design]
        single = [v for v in subset if v["correct"] is not None]
        summary[design] = dict(
            correct=sum(v["correct"] for v in single),
            total=len(single),
            by_cause={k: sum(v["correct"] for v in single if v["case"] == k) for k in CAUSES},
            latent_rmse=float(np.mean([v["latent_rmse"] for v in subset])),
            **{
                which: {
                    key: {
                        stat: float(np.mean([v[which][key][stat] for v in subset]))
                        for stat in ("crps", "coverage", "width")
                    }
                    for key in ("oil", "water", "power", "gas")
                }
                for which in ("prior", "posterior")
            },
        )
    return dict(
        summary=summary,
        checks=maximum,
        work=counts,
        parameters=NAMES,
        sensors=SENSORS,
        seed=881,
        repeats=repeats,
        rows=rows,
        rumbal="3974ca37817839b92d2c27512b8af8cef06332d1",
        darcy_vendor="90038fff4ef269a93cde05b50c878cf07d82b566",
        inputs={
            k: sha((BASE / k).read_bytes())
            for k in ("surface.json", "reservoir.DATA.in", "src/main.rs", "Cargo.lock")
        },
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=BASE / "target/release/esflow-joint")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, default=ROOT / "results/joint.json")
    args = parser.parse_args()
    study = protocol(args.binary, args.workers, args.repeats)
    args.out.write_text(json.dumps(study, allow_nan=False, indent=2) + "\n")
    print(json.dumps(study["summary"], indent=2))
