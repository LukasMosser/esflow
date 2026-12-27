"""Norne METRIC conditional forecast compared with reserved OPM Flow reports."""

import argparse
import hashlib
import json
from math import exp
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from esflow import assimilate, score
from esflow.runner import Runner, run

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "8c755885fe0b7eb50a370abed996f7c747843757ee179911defa6729782493d5"
KEYS = ("FPR", "WBHP_D-1H")
CHECKS = ("FPR", "WBHP_D-1H", "FWPR", "FOPT", "FWPT", "FGPT")


def verify(root):
    hashes = json.loads((root / "bench/norne/inputs.json").read_text())
    if hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest() != MANIFEST:
        raise ValueError("unexpected Norne manifest")
    for k, v in hashes.items():
        p = root / ".data/norne" / k
        if hashlib.sha256(p.read_bytes()).hexdigest() != v:
            raise ValueError(k)
    return hashes


def study(root, runner, n=4, steps=1, fit=1, end=2):
    verify(root)
    reference = (root / "results/norne/full/flow.json").read_bytes()
    flow = json.loads(reference)
    if not 1 <= fit < end <= len(flow["reports"]):
        raise ValueError("need a later holdout report")
    ref = [dict(zip(flow["columns"], r, strict=True)) for r in flow["reports"][:end]]
    executable = root / "target/release/darcy-history"
    folder = root / ".data/norne"
    base = (folder / "NORNE_ATW2013.DATA").read_text()
    marker = "COPY\n   PERMX PERMY /"
    if base.count(marker) != 1:
        raise ValueError("Norne property layout changed")
    flags = ["--reports-only", "--newton-only", "--max-dt", "3"]
    if runner.backend == "cuda":
        flags.append("--gpu")
    # For later shut-ins, skip D-1H pressure if Flow reports it as shut.
    obs = [
        (i, k, s)
        for i in range(fit)
        for k, s in zip(KEYS, [0.03, 1.0])
        if k == "FPR" or (ref[i][k] > 0 and not ref[i].get("STOP_D-1H", 0))
    ]
    records = []
    holdouts = []

    def forward(models):
        horizon = end if len(records) in (0, steps) else fit

        def evaluate(i, x, env):
            upper, lower = map(exp, x)
            edits = f"MULTIPLY\n  PERMX {upper:.17g} 1 46 1 112 1 11 /\n  PERMX {lower:.17g} 1 46 1 112 12 22 /\n/\n"
            path = Path(tmp) / f"{i}.DATA"
            path.write_text(base.replace(marker, edits + marker))
            out = json.loads(
                run(
                    [executable, path, "--intervals", str(horizon), *flags], env, timeout=3600
                ).stdout
            )
            if out["active"] != 44431 or (out["gpu_assemblies"] > 0) != (runner.backend == "cuda"):
                raise ValueError(f"wrong active count {out['active']} or backend {runner.backend}")
            if runner.backend == "cuda" and (
                out["gpu_updates"] <= 0 or out["gpu_well_solves"] <= 0
            ):
                raise ValueError("missing CUDA updates or well solves")
            rows = out["reports"]
            if [r["TIME"] for r in rows] != [r["TIME"] for r in ref[:horizon]]:
                raise ValueError("missing or misaligned dates")
            metrics = {
                k: out[k]
                for k in (
                    "accepted",
                    "rejected",
                    "newton",
                    "linear",
                    "max_cnv",
                    "max_balance",
                    "inventory_error",
                    "gpu_assemblies",
                    "gpu_updates",
                    "gpu_well_solves",
                    "gpu_tracer_steps",
                )
            }
            return (
                [rows[j][k] for j, k, _ in obs],
                metrics,
                [[r[k] for k in CHECKS] for r in rows[fit:]],
            )

        with TemporaryDirectory() as tmp:
            (Path(tmp) / "INCLUDE").symlink_to(
                (folder / "INCLUDE").resolve(), target_is_directory=True
            )
            batch = runner.map(evaluate, models)
        records.append([r[1] for r in batch])
        if horizon == end:
            holdouts.append([r[2] for r in batch])
        return [r[0] for r in batch]

    rng = Random(18)
    prior = [[rng.gauss(-0.04, 0.08), rng.gauss(0.01, 0.035)] for _ in range(n)]
    data = [ref[i][k] for i, k, s in obs]
    sigma = [s for i, k, s in obs]
    result = assimilate(prior, forward, data, sigma, steps=steps, seed=88)
    blind = []
    for j in range(fit, end):
        scores = {}
        for c, k in enumerate(CHECKS):
            scores[k] = dict(
                reference=ref[j][k],
                **{
                    label: score([member[j - fit][c] for member in batch], ref[j][k])
                    for label, batch in zip(("prior", "posterior"), holdouts)
                },
            )
        blind.append(dict(day=ref[j]["TIME"], scores=scores))
    return dict(
        active=44431,
        backend=runner.backend,
        manifest=MANIFEST,
        reference_sha256=hashlib.sha256(reference).hexdigest(),
        executable_sha256=hashlib.sha256(executable.read_bytes()).hexdigest(),
        flags=flags,
        fit_days=[r["TIME"] for r in ref[:fit]],
        observations=obs,
        data=data,
        prior=prior,
        posterior=result,
        work=records,
        held_out=blind,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--darcy", type=Path, default=ROOT.parent / "darcy")
    p.add_argument("--devices", type=int, nargs="+", default=[])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--members", type=int, default=4)
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--fit", type=int, default=1)
    p.add_argument("--end", type=int, default=2)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    report = study(
        args.darcy.resolve(),
        Runner(args.workers, args.devices),
        args.members,
        args.steps,
        args.fit,
        args.end,
    )
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["held_out"][-1]["scores"]["WBHP_D-1H"])
