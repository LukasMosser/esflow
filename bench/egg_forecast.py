"""History-match Egg through day 360. Freeze both ensembles before simulating future truth."""

import csv
import gzip
import io
import json
import math
import platform
import sys
from array import array
from pathlib import Path
from random import Random
from statistics import fmean

from egg import SHA
from egg_observer import REV, ROOT
from egg_runs import DECK, END, HISTORY, MEMBERS, Cases, arguments, digest
from esflow import taper, update, validate_schedule

PRODUCERS = [(16, 43), (35, 40), (23, 16), (43, 18)]
INJECTORS = [(5, 57), (30, 53), (2, 35), (27, 29), (50, 35), (8, 9), (32, 2), (57, 6)]
WELLS = [f"PROD{i}" for i in range(1, 5)]
ALPHAS = [4.0] * 4
SCALE = 16.0
OBS_SEED = 903
DRAW_SEED = 304
OBS = [
    (day, f"{item}_PROD{i}", sigma, loc)
    for day in (90, 180, 270, 360)
    for i, loc in enumerate(PRODUCERS, 1)
    for item, sigma in (("WOPR", 60.0), ("WWPR", 35.0))
] + [(360, f"WBHP_INJECT{i}", 10.0, loc) for i, loc in enumerate(INJECTORS, 1)]


def dump(path, obj):
    payload = json.dumps(obj, allow_nan=False, separators=(",", ":")).encode()
    if path.suffix == ".gz":
        payload = gzip.compress(payload, compresslevel=6, mtime=0)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(payload)
    tmp.replace(path)
    return digest(payload)


def parse(record, stop):
    stats = record["stats"]
    if (
        stats["active_cells"] != 18553
        or stats["report_steps"] != stop // 30
        or stats["accepted_steps"] < stats["report_steps"]
        or not 0 <= stats["max_cnv"] <= 1e-4
        or not 0 <= stats["max_balance"] <= 1e-7
        or not all(math.isfinite(x) for x in stats["inventory_error"])
    ):
        raise ValueError("invalid grid, convergence or report count")
    rows = {}
    for j, item in enumerate(csv.DictReader(io.StringIO(record["field"])), 1):
        row = {k: float(v) for k, v in item.items()}
        if row.pop("day") != 30 * j or not all(map(math.isfinite, row.values())):
            raise ValueError("invalid report")
        if any(row[k] != 0 for k in ("FGPR", "FGIR", "FGPT", "FGIT")):
            raise ValueError("unexpected gas")
        rows[30 * j] = row
    if len(rows) != stop // 30 or len(record["wells"]) != 4 * len(rows):
        raise ValueError("missing reports")
    for line in record["wells"]:
        tag, t, w, o, a, g = line.split(",")
        row = rows[int(t)]
        if tag != "PROD" or w not in WELLS or "WOPR_" + w in row or float(g) != 0:
            raise ValueError("unexpected producer sample")
        row["WOPR_" + w], row["WWPR_" + w] = float(o), float(a)
    worst = 0.0
    for row in rows.values():
        for phase in ("OPR", "WPR"):
            parts = [row["W" + phase + "_" + w] for w in WELLS]
            if not all(map(math.isfinite, parts)) or min(parts) < -1e-7:
                raise ValueError("invalid well rate")
            worst = max(worst, abs(math.fsum(parts) - row["F" + phase]))
        for w in WELLS:
            if row["WOPR_" + w] + row["WWPR_" + w] <= 0:
                raise ValueError("water cut undefined for inactive producer")
    if worst > 1e-7:
        raise ValueError("producer totals disagree with FIELD output")
    return rows, worst


def history(rows):
    if set(rows) != set(range(30, HISTORY + 1, 30)):
        raise ValueError("only complete history is admissible")
    return [rows[day][key] for day, key, _, _ in OBS]


def observations(rows):
    return history({day: row for day, row in rows.items() if day <= HISTORY})


def predict(records, stop):
    return [observations(parse(r, stop)[0]) for r in records]


def columns(mask):
    if len(mask) != 25200 or any(x not in (0, 1) for x in mask) or sum(mask) != 18553:
        raise ValueError("invalid ACTNUM")
    groups = {}
    for j, v in enumerate(mask):
        if v:
            groups.setdefault(j % 3600, []).append(j)
    return groups


def local(column):
    """A single local likelihood for the seven completed layers of a grid column."""
    p = (1 + column % 60, 1 + column // 60)
    weights = [taper(math.dist(p, loc), SCALE) for _, _, _, loc in OBS]
    select = [j for j, w in enumerate(weights) if w > 0]
    return select, [OBS[j][2] / math.sqrt(weights[j]) for j in select]


def analysis(x, y, obs, z, alpha, groups, bounds):
    """Local observations use inflated errors. Reuse each standardized draw in space."""
    result = [r.copy() for r in x]
    lo, hi = bounds
    clipped = 0
    for column, cells in groups.items():
        which, sigma = local(column)
        if not which:
            continue
        part = update(
            [[r[k] for k in cells] for r in x],
            [[r[j] for j in which] for r in y],
            [obs[j] for j in which],
            alpha,
            [[r[j] for j in which] for r in z],
            sigma=sigma,
        )
        for dst, src in zip(result, part, strict=True):
            for k, v in zip(cells, src, strict=True):
                if v < lo or v > hi:
                    clipped += 1
                dst[k] = min(hi, max(lo, v))
    return result, clipped


def diagnostics(y, obs):
    def rms(xs):
        return math.sqrt(fmean(x * x for x in xs))

    groups = {}
    for name in ("all", "WOPR", "WWPR", "WBHP"):
        idx = [j for j, (_, key, _, _) in enumerate(OBS) if name == "all" or key.startswith(name)]
        groups[name] = dict(
            mean_rms=rms((fmean(r[j] for r in y) - obs[j]) / OBS[j][2] for j in idx),
            member_rms=rms((r[j] - obs[j]) / OBS[j][2] for j in idx for r in y),
        )
    return groups


def work(records):
    return [dict(deck=r["deck"], **r["stats"]) for r in records]


def doubles(row):
    cells = array("d", row)
    if sys.byteorder != "little":
        cells.byteswap()
    return cells.tobytes()


def field_hashes(x):
    return [digest(doubles(row)) for row in x]


def fit(cases, out):
    validate_schedule(ALPHAS)
    mask = list(map(int, cases.fields.head.split("ACTNUM")[1].split("/")[0].split()))
    groups = columns(mask)
    active = [i for i, v in enumerate(mask) if v]
    x = cases.fields.prior
    ids = field_hashes([[r[j] for j in active] for r in [*x, cases.fields.truth]])
    if len(set(ids)) != MEMBERS + 1:
        raise ValueError("duplicate active permeability field")
    bounds = min(map(min, x)), max(map(max, x))
    hist = cases.batch([cases.fields.truth], HISTORY, "truth history", truth=True)
    clean = history(parse(hist[0], HISTORY)[0])
    rng = Random(OBS_SEED)
    obs = [v + rng.gauss(0, k[2]) for v, k in zip(clean, OBS, strict=True)]
    rng = Random(DRAW_SEED)
    prior = cases.batch(x, END, "prior")
    y = predict(prior, END)
    log = []
    tasks = {"truth_history": work(hist), "prior": work(prior)}
    for step, alpha in enumerate(ALPHAS, 1):
        before = diagnostics(y, obs)
        print("History RMS in sigma units", step, before["all"], flush=True)
        draws = [[rng.gauss(0, 1) for _ in OBS] for _ in x]
        x, clipped = analysis(x, y, obs, draws, alpha, groups, bounds)
        final = step == len(ALPHAS)
        tag = "posterior" if final else f"update_{step}"
        stop = END if final else HISTORY
        log.append(dict(before=before, clipped=clipped, logk_hashes=field_hashes(x)))
        if final:
            # Store the frozen parameters separately from the withheld response.
            path = cases.cache / "posterior-logkx.f64le.gz"
            with gzip.GzipFile(str(path), "wb", mtime=0) as f:
                for row in x:
                    f.write(doubles(row))
        batch = cases.batch(x, stop, tag)
        tasks[tag] = work(batch)
        y = predict(batch, stop)
    config = dict(
        protocol_sha256=digest((ROOT / "docs/egg-plan.md").read_bytes()),
        source={
            file: digest((ROOT / "bench" / file).read_bytes())
            for file in ["egg.py", "egg_observer.py", "egg_runs.py", "egg_forecast.py"]
        },
        history=HISTORY,
        end=END,
        cadence=30,
        n=MEMBERS,
        alphas=ALPHAS,
        horizontal_scale=SCALE,
        logk_bounds=bounds,
        active=18553,
        observation_seed=OBS_SEED,
        noise_seed=DRAW_SEED,
        observations=[
            dict(day=d, key=k, sd=s, location=loc, observed=v, clean=c)
            for (d, k, s, loc), v, c in zip(OBS, obs, clean, strict=True)
        ],
        updates=log,
        posterior_fit=diagnostics(y, obs),
        posterior_sha256=digest(path.read_bytes()),
        prior_input_hashes=cases.fields.ids,
        mrst_sha256=SHA,
        template_sha256=DECK,
        darcy_revision=REV,
        binary_sha256=cases.binary,
        platform=platform.platform(),
        python=platform.python_version(),
        workers=cases.runner.workers,
        active_logk_hashes=ids,
        work=tasks,
    )
    prior_id = dump(out / "prior.json.gz", prior)
    post_id = dump(out / "posterior.json.gz", batch)
    config["forecasts"] = {"prior": prior_id, "posterior": post_id}
    frozen = dump(out / "frozen.json", config)
    print("Forecasts frozen", frozen, config["posterior_fit"], flush=True)
    truth = cases.batch([cases.fields.truth], END, "held-out truth", truth=True)[0]
    if list(parse(truth, END)[0].items())[: HISTORY // 30] != list(
        parse(hist[0], HISTORY)[0].items()
    ):
        raise ValueError("truth prefix changed")
    dump(out / "truth.json", dict(frozen_sha256=frozen, record=truth))


if __name__ == "__main__":
    p = arguments()
    p.add_argument("--out", type=Path, default=ROOT / "target/egg-life")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fit(Cases(args), args.out)
