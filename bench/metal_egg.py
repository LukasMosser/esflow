"""Local Egg replay. No cloud SDK or platform fallback."""

import argparse
import io
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from egg_driver import ROOT, TEST, TRAIN, inputs_bytes, sha
from egg_split import METHODS, SD, experiment, history, measurements, reference
from metal_build import BUILD, EXE, OVERLAY, SNAPSHOT
from metal_device import simulate
from score_split import check_reference, read_baseline, verify_runs, work_report

LOCAL = ROOT / ".data/egg-metal"
PRIOR = ROOT / ".data/egg-split"


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def save(path, value):
    write(path, json.dumps(value, allow_nan=False, sort_keys=True).encode())


def bundle(data):
    stream = io.BytesIO()
    np.savez_compressed(stream, predictions=data)
    return stream.getvalue()


def manifest():
    build = json.loads((BUILD / "build.json").read_bytes())
    if build["binary"] != sha(EXE.read_bytes()) or build["overlay"] not in (OVERLAY, SNAPSHOT):
        raise ValueError("Metal executable or overlay mismatch")
    return build


def qualification(darcy, cache, workers):
    build = manifest()
    check_reference()
    fields = inputs_bytes(darcy, TRAIN[:4])
    deck = cache / "egg.DATA"
    write(deck, fields["egg.DATA"])
    with np.load(io.BytesIO(fields["input.npz"])) as z:
        x, r = z["logk"], z["ratio"]
    cpu = reference(TRAIN[:4])
    warmup = simulate(EXE, deck, x[:1], r[:1], 12)
    reports = []
    for count, end in [(4, 12), (2, 120)]:

        def run(i):
            return simulate(EXE, deck, x[i : i + 1], r[i : i + 1], end)

        start = time.monotonic()
        with ThreadPoolExecutor(min(count, workers)) as pool:
            results = list(pool.map(run, range(count)))
        a = np.concatenate([row[0] for row in results])
        b = cpu[:count, :end]
        comparison = dict(
            workers=min(count, workers),
            training_ids=TRAIN[:count],
            end=end,
            elapsed=time.monotonic() - start,
            stats=[row[1][0] for row in results],
            closure=max(row[2] for row in results),
            peak_field_rate=float(np.abs(a[:, :, :2] - b[:, :, :2]).max()),
            peak_measurement_sd=float(np.max(np.abs(history(a[:, :12]) - history(b[:, :12])) / SD)),
            peak_relative_fopt=float(np.max(np.abs(a[:, -1, 2] / b[:, -1, 2] - 1))),
            measurements=history(a[:, :12]).tolist(),
            values=a.tolist(),
        )
        print(
            end,
            "reports",
            comparison["peak_field_rate"],
            "STB/day",
            comparison["peak_relative_fopt"],
            "FOPT relative",
            flush=True,
        )
        if (
            comparison["peak_relative_fopt"] > 1e-5
            or comparison["peak_field_rate"] > 1.0
            or comparison["peak_measurement_sd"] > 0.01
        ):
            raise ValueError("Metal to CPU discrepancy exceeds qualification limits")
        reports.append(comparison)
    report = dict(
        build=build,
        device=warmup[1][0]["device"],
        warmup=warmup[1][0],
        reference=check_reference(),
        deck=sha(fields["egg.DATA"]),
        batches=reports,
    )
    save(cache / "qualification.json", report)
    return report


def member(path, signature, days, compute):
    # Save a verified slice immediately. A kill after the replace loses no work.
    if path.exists():
        with np.load(path) as z:
            values = z["prediction"]
            meta = json.loads(z["metadata"].item())
        if (
            meta["key"] != signature
            or values.shape != (days, 20)
            or not np.isfinite(values).all()
            or sha(values.astype("<f8").tobytes()) != meta["digest"]
            or not meta["stats"].get("metal_products", 0) > 0
        ):
            raise ValueError(f"invalid checkpoint {path}")
        return values, meta["stats"], meta["closure"]
    a, stats, closure = compute()
    record = dict(
        key=signature, stats=stats[0], closure=closure, digest=sha(a[0].astype("<f8").tobytes())
    )
    stream = io.BytesIO()
    np.savez_compressed(stream, prediction=a[0], metadata=json.dumps(record, allow_nan=False))
    write(path, stream.getvalue())
    return a[0], stats[0], closure


def plan(prior, cache, darcy):
    check_reference()
    build = manifest()
    pilot, _, baseline, x, mask, inputs = read_baseline(prior, darcy)
    q = json.loads((cache / "qualification.json").read_bytes())
    deck = cache / "egg.DATA"
    if (
        q["build"] != build
        or q["reference"] != check_reference()
        or q["deck"] != inputs["egg.DATA"]
        or sha(deck.read_bytes()) != q["deck"]
    ):
        raise ValueError("rerun local hardware qualification")
    obs = measurements()
    done = verify_runs(prior / "runs", obs, pilot["binary"], inputs, interim=True)
    local = verify_runs(cache / "runs", obs, build["binary"], inputs, interim=True)
    if set(done) & set(local):
        raise ValueError("duplicate case on two devices")
    for report in local.values():
        validated(report, q)
    jobs = [(i, k) for i in TEST for k in METHODS if (i, k) not in done and (i, k) not in local]
    with np.load(io.BytesIO(inputs_bytes(darcy, TRAIN)["input.npz"])) as z:
        ratio = z["ratio"]
    return jobs, q, inputs, obs, x, ratio, mask, history(baseline[:, :12])


def validated(report, q):
    if (
        report.get("backend") != "metal"
        or report["device"] != q["device"]
        or report["binary"] != q["build"]["binary"]
    ):
        raise ValueError("Metal device or binary changed")
    work_report([(120 if j == 3 else 12, s) for j, s in enumerate(report["steps"])])
    for step in report["steps"]:
        for stat in step["stats"]:
            if (
                stat.get("device") != q["device"]
                or stat.get("metal_products", 0) < 1
                or not 0 <= stat["metal_retries"] <= stat["newton_iterations"]
            ):
                raise ValueError("missing Metal diagnostics")


def run(cache, prior, darcy, workers, limit):
    jobs, q, inputs, obs, x, r, mask, y = plan(prior, cache, darcy)
    deck = cache / "egg.DATA"
    print(
        f"{q['device']}, {len(jobs)} missing cases, scheduling {min(len(jobs), limit)}", flush=True
    )
    for seq, (i, k) in enumerate(jobs[:limit]):
        stem = f"{i}-{k}"
        t0 = time.monotonic()
        step = 0

        def forward(maps, ratio, end):
            nonlocal step
            step += 1
            if len(maps) != 80 or (step, end) not in [(1, 12), (2, 12), (3, 12), (4, 120)]:
                raise ValueError("unexpected pass layout")
            if shutil.disk_usage(cache).free < 300_000_000:
                raise RuntimeError("low disk space, retaining progress")

            def worker(j):
                row = slice(j, j + 1)
                directory = cache / "members" / stem / str(step)
                identity = sha(
                    (q["build"]["binary"] + q["deck"] + str(end)).encode()
                    + maps[row].astype("<f8").tobytes()
                    + ratio[row].astype("<f8").tobytes()
                )
                return member(
                    directory / f"{j}.npz",
                    identity,
                    end,
                    lambda: simulate(EXE, deck, maps[row], ratio[row], end),
                )

            start = time.monotonic()
            rows = [None] * 80
            with ThreadPoolExecutor(workers) as pool:
                pending = {pool.submit(worker, j): j for j in range(80)}
                for n, result in enumerate(as_completed(pending), start=1):
                    rows[pending[result]] = result.result()
                    progress = dict(
                        case=stem,
                        pass_number=step,
                        members=n,
                        case_seconds=time.monotonic() - t0,
                        pass_seconds=time.monotonic() - start,
                        remaining_cases=len(jobs) - seq,
                        device=q["device"],
                        timestamp=time.time(),
                    )
                    save(cache / "progress.json", progress)
                    if n % 10 == 0:
                        print(stem, step, n, round(progress["pass_seconds"], 2), flush=True)
            curves, stats, closure = zip(*rows, strict=True)
            return np.stack(curves), list(stats), max(closure)

        report, curves = experiment(x, r, mask, y, obs[i], i, k, np, forward)
        blob = bundle(curves)
        report.update(
            backend="metal",
            analysis="numpy",
            version=np.__version__,
            device=q["device"],
            binary=q["build"]["binary"],
            workers=workers,
            elapsed=time.monotonic() - t0,
            inputs=inputs,
            predictions_sha256=sha(blob),
        )
        validated(report, q)
        write(cache / f"runs/{stem}.npz", blob)
        save(cache / f"runs/{stem}.json", report)
        print("Completed", stem, round(report["elapsed"], 2), flush=True)
    save(
        cache / "progress.json",
        dict(state="stopped", remaining_cases=max(0, len(jobs) - limit), timestamp=time.time()),
    )


def main():
    import fcntl

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["qualify", "plan", "run"])
    p.add_argument("--darcy", type=Path, default=ROOT.parent / "darcy")
    p.add_argument("--prior", type=Path, default=PRIOR)
    p.add_argument("--cache", type=Path, default=LOCAL)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--limit", type=int, default=60, help="Maximum number of new cases")
    a = p.parse_args()
    if a.workers < 1 or a.limit < 1 or a.cache.resolve() == a.prior.resolve():
        p.error("need positive worker and case counts and a separate local cache")
    a.cache.mkdir(exist_ok=True, parents=True)
    with (a.cache / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if a.action == "qualify":
            qualification(a.darcy, a.cache, a.workers)
        elif a.action == "plan":
            print(plan(a.prior, a.cache, a.darcy)[0])
        else:
            run(a.cache, a.prior, a.darcy, a.workers, a.limit)


if __name__ == "__main__":
    main()
