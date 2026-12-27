"""Localize synthetic pressure measurements in public SPE1 and Egg FIELD cases."""

import argparse
import csv
import hashlib
import io
import json
from math import exp, prod
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from esflow import assimilate, gaussian_grid, score
from esflow.geo import spatial
from esflow.runner import Runner, run

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    "spe1": (
        "spe1/SPE1CASE2.DATA",
        (10, 10, 3),
        [(1, 1, 1), (10, 10, 3)],
        (4, 4, 1.5),
        [31, 28, 31],
        12.0,
    ),
    "egg": (
        "egg/EGG_FIELD.DATA",
        (60, 60, 7),
        [(5, 57, 5), (57, 6, 5), (27, 29, 5)],
        (16, 16, 3),
        [30, 30],
        2.0,
    ),
}


def study(root, name, n, steps, workers, published=False):
    source, shape, probes, ranges, dt, error = CASES[name]
    nx, ny, nz = shape
    indices = [i + (j - 1) * nx + (k - 1) * nx * ny for i, j, k in probes]
    cols = [f"BPR_{i}" for i in indices]
    deck = (root / ".data" / source).read_text()
    exe = root / "target/release/darcy"
    prefix = deck.split("\nTSTEP\n", 1)[0]
    if prefix == deck or "\nINCLUDE" in prefix:
        raise ValueError("unexpected deck")
    # SPE1 has explicit equal Kx, Ky, Kz arrays. Egg derives Ky and Kz from Kx.
    if name == "egg":
        before, after = prefix.split("\nPERMX\n", 1)
        values, tail = after.split("/", 1)
        k0 = list(map(float, values.split()))

        def render(perm):
            return before + "\nPERMX\n" + perm + " /" + tail
    else:
        k0 = [500.0] * 100 + [50.0] * 100 + [200.0] * 100
        token = "100*500 100*50 100*200"
        if prefix.count(token) != 3:
            raise ValueError("unexpected SPE1 properties")

        def render(perm):
            return prefix.replace(token, perm)

    if len(k0) != prod(shape):
        raise ValueError("wrong grid size")
    ensemble = None
    if published:
        from egg import Published

        if name != "egg" or n != 100:
            raise ValueError("published study requires Egg with 100 members")
        ensemble = Published(root / ".data/egg", prefix)
    weights = spatial(
        ((i, j, k) for k in range(1, nz + 1) for j in range(1, ny + 1) for i in range(1, nx + 1)),
        probes,
        ranges,
    )
    work = []
    runner = Runner(workers)

    def batch(models, truth=False):
        def evaluate(i, x, env):
            text = (
                ensemble.render(i, x, truth)
                if ensemble
                else render(" ".join(f"{v * exp(a):.16g}" for v, a in zip(k0, x, strict=True)))
            )
            path = Path(tmp) / f"{i}.DATA"
            path.write_text(text + "\nTSTEP\n" + " ".join(map(str, dt)) + " /\nEND\n")
            proc = run([exe, path, "--blocks", ",".join(map(str, indices))], env)
            rows = list(csv.DictReader(io.StringIO(proc.stdout)))
            if [float(s["day"]) for s in rows] != [sum(dt[: j + 1]) for j in range(len(dt))]:
                raise ValueError("wrong dates")
            stats = json.loads(proc.stderr)
            inputs = [float(rows[0][k]) for k in cols]
            targets = [float(rows[-1][k]) for k in cols + ["FOPR", "FPR"]]
            return inputs, targets, {k: v for k, v in stats.items() if not k.endswith("_s")}

        with TemporaryDirectory() as tmp:
            results = runner.map(evaluate, models)
        print("Completed batch", len(work), len(results), "models", flush=True)
        work.append([r[2] for r in results])
        return [r[0] for r in results], [r[1] for r in results]

    def sample(seed):
        return [0.12 * v for v in gaussian_grid(shape, ranges, seed)]

    truth, out = batch([ensemble.truth if ensemble else sample(500)], truth=True)
    rng = Random(903)
    obs = [v + rng.gauss(0, error) for v in truth[0]]
    held = []

    def forward(x):
        y, z = batch(x)
        held.append(z)
        return y

    fit = assimilate(
        ensemble.prior if ensemble else [sample(i + 100) for i in range(n)],
        forward,
        obs,
        [error] * len(obs),
        steps=steps,
        localization=weights,
        seed=304,
        chunk=4096,
    )
    scores = {
        key: dict(
            truth=t,
            prior=score([r[j] for r in held[0]], t),
            posterior=score([r[j] for r in held[-1]], t),
        )
        for j, (key, t) in enumerate(zip(cols + ["FOPR", "FPR"], out[0]))
    }
    return dict(
        case=name,
        published_members=ensemble.ids if ensemble else None,
        deck_sha256=hashlib.sha256(deck.encode()).hexdigest(),
        executable_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
        grid=shape,
        ranges=ranges,
        parameters=prod(shape),
        members=n,
        observations=obs,
        sigma=error,
        fit_day=dt[0],
        forecast_day=sum(dt),
        alphas=fit["alphas"],
        pre_update_mse=fit["pre_update_mse"],
        posterior_mse=sum(
            ((a - b) / error) ** 2 for row in fit["predictions"] for a, b in zip(row, obs)
        )
        / (n * len(obs)),
        scores=scores,
        work=work,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--darcy", type=Path, default=ROOT.parent / "darcy")
    p.add_argument("--members", type=int, default=8)
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--published", action="store_true")
    p.add_argument("--case", choices=CASES, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    r = study(a.darcy, a.case, a.members, a.steps, a.workers, a.published)
    a.output.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
    print(a.case, r["pre_update_mse"], r["scores"]["FPR"])
