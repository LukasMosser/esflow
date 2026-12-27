"""Simulation-based calibration against scalar conjugate Gaussian posteriors."""

import argparse
import json
from math import fsum, sqrt
from pathlib import Path
from random import Random

from esflow import assimilate, score


def run(n=256, repetitions=200):
    rng = Random(805)
    trials = []
    for seed in range(repetitions):
        truth = rng.gauss(0, 1)
        measured = truth + rng.gauss(0, 1)
        prior = [[rng.gauss(0, 1)] for _ in range(n)]
        posterior = assimilate(prior, lambda x: x, [measured], [1.0], steps=4, seed=seed)
        samples = [x[0] for x in posterior["models"]]
        mean = fsum(samples) / n
        var = fsum((x - mean) ** 2 for x in samples) / (n - 1)
        trials.append(
            dict(
                seed=seed,
                measured=measured,
                truth=truth,
                mean_error=mean - measured / 2,
                variance_error=var - 0.5,
                **score(samples, truth),
            )
        )

    def rmse(k):
        return sqrt(fsum(row[k] ** 2 for row in trials) / repetitions)

    return dict(
        members=n,
        repetitions=repetitions,
        mean_rmse=rmse("mean_error"),
        variance_rmse=rmse("variance_error"),
        coverage=sum(row["covered"] for row in trials) / repetitions,
        crps=fsum(row["crps"] for row in trials) / repetitions,
        trials=trials,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = run()
    args.output.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    print({k: v for k, v in data.items() if k != "trials"})
