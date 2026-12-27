"""Verify and score the full, fixed 80/20 experiment after all posterior runs."""

import argparse
import gzip
import io
import json
from pathlib import Path

import numpy as np
from egg_driver import REV, ROOT, TEST, TRAIN, inputs_bytes, sha
from egg_split import DIST, LOC, METHODS, SD, R, history, measurements, reference, structure
from esflow.calibration import diagnostics, gaspari_cohn, localized
from esflow.evaluation import error_model, forecast_scores

METHOD_NAMES = ("prior", *METHODS)
METRICS = (
    "field_oil",
    "field_water",
    "well_oil",
    "well_water",
    "cut_pp",
    "future_oil",
    "future_water",
)


def evaluate(a, t, seed):
    if (
        a.shape != (80, 120, 20)
        or t.shape != (120, 20)
        or not np.isfinite(a).all()
        or not np.isfinite(t).all()
    ):
        raise ValueError("invalid experiment shape or values")

    def targets(x):
        oil = x[..., 12::2]
        water = x[..., 13::2]
        if np.any(oil + water <= 0) or not np.allclose(
            np.stack((oil.sum(-1), water.sum(-1)), axis=-1), x[..., :2], atol=1e-7, rtol=0
        ):
            raise ValueError("invalid well to field accounting")
        cut = water / (oil + water)
        targets = (
            x[..., 12:, 0],
            x[..., 12:, 1],
            oil[..., 12:, :],
            water[..., 12:, :],
            100 * cut[..., 12:, :],
            x[..., 119:120, 2] - x[..., 11:12, 2],
            x[..., 119:120, 3] - x[..., 11:12, 3],
        )
        return targets, cut

    ens, c = targets(a)
    truth, tc = targets(t)
    scores = {
        key: forecast_scores(members, ref, seed=seed + k)
        for k, (key, members, ref) in enumerate(zip(METRICS, ens, truth, strict=True))
    }
    for key, limit in (("breakthrough", 0.01), ("half_water", 0.5)):
        # First passage by report date. Include right-censored members in the denominator.
        known = np.maximum.accumulate(tc >= limit, axis=0)
        chance = np.maximum.accumulate(c >= limit, axis=1).mean(axis=0)
        eligible = ~known[11]
        scores[key] = dict(
            wells=int(eligible.sum()),
            squared_error=float(((chance[12:, eligible] - known[12:, eligible]) ** 2).sum() / 108),
        )
    return scores


def paired(before, after):
    before, after = np.asarray(before), np.asarray(after)
    diff = after - before
    ids = np.random.default_rng(522).integers(len(diff), size=(10000, len(diff)))
    return dict(
        delta=float(diff.mean()),
        wins=int((diff < 0).sum()),
        ties=int((diff == 0).sum()),
        ci95=np.quantile(diff[ids].mean(1), [0.025, 0.975]).tolist(),
    )


def aggregate(rows, *, paired_ids=TEST):
    if (
        not paired_ids
        or len(set(paired_ids)) != len(paired_ids)
        or set(rows) != set(paired_ids)
        or not set(paired_ids).issubset(TEST)
    ):
        raise ValueError("missing held-out case")
    methods = {}
    for name in METHOD_NAMES:
        scores = [rows[i][name]["scores"] for i in paired_ids]
        agg = {}
        for key in METRICS:
            agg[key] = {
                metric: float(np.mean([s[key][metric] for s in scores]))
                for metric in ("crps", "coverage", "width")
            }
            agg[key]["rmse"] = float(np.mean([s[key]["rmse"] ** 2 for s in scores]) ** 0.5)
            agg[key]["ranks"] = np.sum([s[key]["ranks"] for s in scores], axis=0).tolist()
            if name != "prior":
                for ref in ("prior",) if name == "logk" else ("prior", "logk"):
                    agg[key]["vs_" + ref] = paired(
                        [rows[i][ref]["scores"][key]["crps"] for i in paired_ids],
                        [s[key]["crps"] for s in scores],
                    )
        for key in ("breakthrough", "half_water"):
            n = sum(s[key]["wells"] for s in scores)
            agg[key] = dict(
                eligible=n, brier=sum(s[key]["squared_error"] for s in scores) / n if n else None
            )
        for block in ("geology", "after"):
            agg[block] = {
                k: float(np.mean([rows[i][name][block][k] for i in paired_ids]))
                for k in rows[paired_ids[0]][name][block]
            }
        if name != "prior":
            steps = [s for i in paired_ids for s in rows[i][name]["steps"]]
            agg["radius_range"] = [min(s["radius"] for s in steps), max(s["radius"] for s in steps)]
            agg["inflated_passes"] = sum(s["inflation"] > 1 for s in steps)
            agg["max_inflation"] = max(s["inflation"] for s in steps)
            agg["retained"] = rows[paired_ids[0]][name]["retained"]
        methods[name] = agg
    return methods


def verify_runs(directory, obs, binary, inputs, *, interim=False):
    verified = {}
    for i in TEST:
        for name in METHODS:
            prefix = directory / f"{i}-{name}"
            if interim and not prefix.with_suffix(".json").exists():
                continue
            r = json.loads(prefix.with_suffix(".json").read_bytes())
            blob = prefix.with_suffix(".npz").read_bytes()
            if (
                r["identity"] != i
                or r["method"] != name
                or r["measurements"] != obs[i].tolist()
                or r["binary"] != binary
                or r["inputs"] != inputs
                or sha(blob) != r["predictions_sha256"]
                or len(r["steps"]) != 4
            ):
                raise ValueError(f"inconsistent archive {prefix}")
            with np.load(io.BytesIO(blob)) as z:
                a = z["predictions"]
            if (
                a.shape != (80, 120, 20)
                or not np.isfinite(a).all()
                or sha(history(a[:, :12]).astype("<f8").tobytes()) != r["history_sha256"]
            ):
                raise ValueError(f"invalid history {prefix}")
            verified[i, name] = r
    return verified


def paired_model_error(prior, x, mask):
    cpu = reference(TRAIN)
    y = history(prior[:, :12])
    delta = history(cpu[:, :12]) - y
    bias, total = error_model(R, delta, list(map(tuple, LOC)))
    # A single paired analysis on training data isolates sensitivity to the error model.
    # This is a replay on the CPU. It cannot change the completed H100 experiment.
    data = y.mean(0) + SD
    noise = np.random.default_rng(918).normal(size=y.shape)
    states = x.reshape(80, 7, 3600).transpose(2, 0, 1)
    weights = gaspari_cohn(DIST / 16)

    def replay(values, cov):
        return (
            localized(states, values, data, cov, noise, 4.0, weights)
            .transpose(1, 2, 0)
            .reshape(80, -1)[:, mask]
        )

    diff = replay(y + bias, total) - replay(y, R)
    return dict(
        max_field_rate_difference=float(np.abs(cpu[:, :, :2] - prior[:, :, :2]).max()),
        max_end_oil_relative_difference=float(np.abs(cpu[:, -1, 2] / prior[:, -1, 2] - 1).max()),
        historical_bias=bias.tolist(),
        max_standardized_bias=float(np.abs(bias / SD).max()),
        max_noise_sd_ratio=float(np.sqrt(np.diag(total) / np.diag(R)).max()),
        logk_shift_rms=float(np.mean(diff**2) ** 0.5),
        logk_shift_max=float(np.abs(diff).max()),
        historical_model_covariance=(total - R).tolist(),
    )


def read_baseline(cache, darcy):
    pilot = json.loads((cache / "pilot.json").read_bytes())
    baseline = [json.loads((cache / f"prior-{j}.json").read_bytes()) for j in range(0, 80, 20)]
    if any(
        r["offset"] != 20 * i or r["binary"] != pilot["binary"] or len(r["values"]) != 20
        for i, r in enumerate(baseline)
    ):
        raise ValueError("inconsistent prior")
    prior = np.concatenate([r["values"] for r in baseline])
    files = inputs_bytes(darcy, TRAIN)
    with np.load(io.BytesIO(files["input.npz"])) as z:
        x, mask = z["logk"], z["mask"]
    y = history(prior[:, :12])
    stream = io.BytesIO()
    np.save(stream, y)
    files["history.npy"] = stream.getvalue()
    for path in ("bench/egg_driver.py", "bench/egg_split.py", "python/esflow/calibration.py"):
        files[Path(path).name] = (ROOT / path).read_bytes()
    return pilot, baseline, prior, x, mask, {k: sha(v) for k, v in files.items()}


def work_report(steps):
    work = []
    for stop, s in steps:
        if s["closure"] > 1e-7 or len(s["stats"]) != (20 if "offset" in s else 80):
            raise ValueError("incomplete batch or failed well accounting")
        for row in s["stats"]:
            if not (
                row["report_steps"] == stop
                and row["active_cells"] == 18553
                and 0 <= row["max_cnv"] <= 1e-4
                and 0 <= row["max_balance"] <= 1e-7
                and row["accepted_steps"] >= stop
                and row["inventory_error"][2] == 0
            ):
                raise ValueError("invalid numerical diagnostics")
            work.append(row)
    return dict(
        simulations=len(work),
        inventory_over_1ppm=sum(max(map(abs, r["inventory_error"])) >= 1e-6 for r in work),
        max_closure=max(s["closure"] for _, s in steps),
        max_abs_inventory=np.max(np.abs([v["inventory_error"] for v in work]), axis=0).tolist(),
        **{
            k: sum(v[k] for v in work)
            for k in (
                "report_steps",
                "accepted_steps",
                "rejected_steps",
                "newton_iterations",
                "linear_iterations",
                "solver_s",
            )
        },
        **{k: max(v[k] for v in work) for k in ("max_cnv", "max_balance")},
    )


def check_reference():
    archive = ROOT / "results/egg-life"
    frozen = json.loads((archive / "frozen.json").read_bytes())
    fingerprint = sha((archive / "prior.json.gz").read_bytes())
    if frozen["darcy_revision"] != REV or fingerprint != frozen["forecasts"]["prior"]:
        raise ValueError("CPU reference has changed")
    return fingerprint


def represented(keys):
    keys = set(keys)
    if not keys.issubset({(i, k) for i in TEST for k in METHODS}):
        raise ValueError("case outside experiment")
    return tuple(i for i in TEST if all((i, k) in keys for k in METHODS))


def collect_runs(cache, metal, obs, binary, inputs, interim):
    runs = verify_runs(cache / "runs", obs, binary, inputs, interim=interim or metal is not None)
    if metal is None:
        return runs, None
    from metal_build import OVERLAY, SNAPSHOT
    from metal_egg import validated

    qualification = json.loads((metal / "qualification.json").read_bytes())
    if (
        qualification["deck"] != inputs["egg.DATA"]
        or qualification["reference"] != check_reference()
        or qualification["build"]["darcy"] != REV
        or qualification["build"]["overlay"] not in (OVERLAY, SNAPSHOT)
    ):
        raise ValueError("wrong local qualification")
    local = verify_runs(metal / "runs", obs, qualification["build"]["binary"], inputs, interim=True)
    if set(runs) & set(local):
        raise ValueError("duplicate case on two devices")
    for report in local.values():
        validated(report, qualification)
    runs.update(local)
    if not interim and represented(runs) != TEST:
        raise ValueError("incomplete combined experiment")
    return runs, qualification


def device_summary(runs, rows):
    # Compare on the same hardware separately. A partially resumed truth can mix devices.
    result = {}
    for hardware in ("cuda", "metal"):
        subset = {key: r for key, r in runs.items() if r.get("backend", "cuda") == hardware}
        ids = represented(subset)
        stats = [v for r in subset.values() for step in r["steps"] for v in step["stats"]]
        result[hardware] = dict(
            cases=len(subset),
            paired_ids=list(ids),
            simulations=len(stats),
            metal_products=sum(s.get("metal_products", 0) for s in stats),
            metal_retries=sum(s.get("metal_retries", 0) for s in stats),
            elapsed=sum(r["elapsed"] for r in subset.values()),
            methods=aggregate({i: rows[i] for i in ids}, paired_ids=ids) if ids else {},
        )
    result["mixed_ids"] = [
        i
        for i in represented(runs)
        if i not in result["cuda"]["paired_ids"] + result["metal"]["paired_ids"]
    ]
    return result


def score(cache, darcy, out, *, interim=False, metal=None):
    from geology_check import check

    fingerprint = check_reference()
    pilot, baseline, prior, x, mask, inputs = read_baseline(cache, darcy)
    obs = measurements()
    runs, qualification = collect_runs(cache, metal, obs, pilot["binary"], inputs, interim)
    ids = represented(runs)
    if not ids:
        raise ValueError("no complete triplets")
    steps = [(120, r) for r in baseline] + [
        (120 if j == 3 else 12, s) for r in runs.values() for j, s in enumerate(r["steps"])
    ]
    work = work_report(steps)
    truths = reference(ids)
    rows = {}
    geology = structure(x, mask)
    for i, t in zip(ids, truths, strict=True):
        rows[i] = {
            "prior": dict(
                scores=evaluate(prior, t, i),
                geology=geology,
                after=diagnostics(history(prior[:, :12]), obs[i], R),
            )
        }
        for name in METHODS:
            r = runs[i, name]
            folder = metal if r.get("backend") == "metal" else cache
            with np.load(folder / f"runs/{i}-{name}.npz") as z:
                pred = z["predictions"]
            rows[i][name] = dict(
                scores=evaluate(pred, t, i),
                **{
                    k: r[k]
                    for k in (
                        "after",
                        "elapsed",
                        "retained",
                        "geology",
                        "history_sha256",
                        "predictions_sha256",
                    )
                },
                steps=[{k: v for k, v in s.items() if k != "stats"} for s in r["steps"]],
            )
    report = dict(
        darcy=REV,
        training=TRAIN,
        test=TEST,
        complete=ids == TEST,
        paired_ids=ids,
        missing=[(i, k) for i in TEST for k in METHODS if (i, k) not in runs],
        source=pilot["source"],
        binary=pilot["binary"],
        inputs=inputs,
        cpu_reference_sha256=fingerprint,
        devices=sorted(set(r["device"] for r in [*baseline, *runs.values()])),
        cupy=pilot["cupy"],
        numpy=pilot["numpy"],
        analysis_max_error=json.loads((cache / "analysis.json").read_bytes()),
        case_seconds=sum(r["elapsed"] for r in runs.values()),
        work=work,
        methods=aggregate(rows, paired_ids=ids),
    )
    out.mkdir(exist_ok=True, parents=True)

    def save(path, value):
        (out / path).write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")

    if qualification is not None:
        report["metal_build"] = qualification["build"]
        report["by_backend"] = device_summary(runs, rows)
        save("metal-qualification.json", qualification)
    save("generator.json", check(darcy))
    save("scores.json", report)
    save("cases.json", rows)
    save("model-error.json", paired_model_error(prior, x, mask))
    for name, obj in (
        ("diagnostics", [*baseline, *runs.values()]),
        ("pilot", pilot),
    ):
        (out / f"{name}.json.gz").write_bytes(
            gzip.compress(json.dumps(obj, allow_nan=False, separators=(",", ":")).encode(), mtime=0)
        )
    print(work)
    for name, v in report["methods"].items():
        print(name, [(k, round(v[k]["crps"], 3), round(v[k]["coverage"], 3)) for k in METRICS])


def verify_archive(out):
    summary = json.loads((out / "scores.json").read_bytes())
    rows = {int(i): v for i, v in json.loads((out / "cases.json").read_bytes()).items()}
    records = json.loads(gzip.decompress((out / "diagnostics.json.gz").read_bytes()))
    baseline, runs = records[:4], records[4:]
    keys = [(r["identity"], r["method"]) for r in runs]
    ids = represented(keys)
    missing = [[i, k] for i in TEST for k in METHODS if (i, k) not in keys]
    if (
        summary["cpu_reference_sha256"] != check_reference()
        or tuple(summary["test"]) != TEST
        or tuple(summary["training"]) != TRAIN
        or [v["offset"] for v in baseline] != [0, 20, 40, 60]
        or summary["missing"] != missing
        or summary["complete"] != (ids == TEST)
        or tuple(summary["paired_ids"]) != ids
        or len(keys) != len(set(keys))
        or any(r["binary"] != summary["binary"] for r in baseline)
    ):
        raise ValueError("wrong reference or experiment design")
    obs = measurements()
    prior = np.concatenate([r["values"] for r in baseline])
    for i, t in zip(ids, reference(ids), strict=True):
        if evaluate(prior, t, i) != rows[i]["prior"]["scores"]:
            raise ValueError("baseline scores changed")
    if "metal_build" in summary:
        from metal_egg import validated

        qualification = json.loads((out / "metal-qualification.json").read_bytes())
        if (
            qualification["build"] != summary["metal_build"]
            or qualification["reference"] != check_reference()
        ):
            raise ValueError("changed local qualification")
        if summary["by_backend"] != device_summary(dict(zip(keys, runs, strict=True)), rows):
            raise ValueError("backend breakdown differs")
    for r in runs:
        if r.get("backend") == "metal":
            if "metal_build" not in summary:
                raise ValueError("unqualified Metal report")
            validated(r, qualification)
        elif r.get("backend", "cuda") != "cuda" or r["binary"] != summary["binary"]:
            raise ValueError("unqualified device")
        i = r["identity"]
        if (
            r["inputs"] != summary["inputs"]
            or r["measurements"] != obs[i].tolist()
            or len(r["steps"]) != 4
        ):
            raise ValueError("invalid case")
        if i not in ids:
            continue
        row = rows[i][r["method"]]
        if any(
            r[key] != row[key]
            for key in ("after", "geology", "retained", "history_sha256", "predictions_sha256")
        ) or any(len(row["scores"][k]["ranks"]) != 10 for k in METRICS):
            raise ValueError("case and simulation record differ")
    steps = [(120, r) for r in baseline] + [
        (120 if j == 3 else 12, s) for r in runs for j, s in enumerate(r["steps"])
    ]
    if (
        work_report(steps) != summary["work"]
        or aggregate(rows, paired_ids=ids) != summary["methods"]
    ):
        raise ValueError("archived diagnostics or paired statistics differ")
    print(
        f"Verified 80 baseline simulations, {len(runs)}/60 cases and {len(ids)}/20 paired summaries."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=ROOT / ".data/egg-split")
    p.add_argument("--darcy", type=Path, default=ROOT.parent / "darcy")
    p.add_argument("--out", type=Path, default=ROOT / "results/egg-split")
    p.add_argument(
        "--verify",
        action="store_true",
        help="Check archived diagnostics and recompute paired statistics without the device cache",
    )
    p.add_argument(
        "--interim",
        action="store_true",
        help="Score only complete triplets, retaining an explicit missing-case list",
    )
    p.add_argument(
        "--metal", type=Path, help="Merge verified local FIELD runs with the original CUDA cache"
    )
    args = p.parse_args()
    if args.metal is not None and args.out.resolve() == (ROOT / "results/egg-split").resolve():
        p.error("use --out with a separate directory to retain the historical CUDA evidence")
    if args.verify:
        verify_archive(args.out)
    else:
        score(args.cache, args.darcy, args.out, interim=args.interim, metal=args.metal)
