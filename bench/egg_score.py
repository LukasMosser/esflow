"""Rescore a sealed Egg experiment offline without decks, simulators or a network."""

import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import fmean

from egg_forecast import (
    ALPHAS,
    END,
    HISTORY,
    MEMBERS,
    OBS,
    ROOT,
    WELLS,
    diagnostics,
    digest,
    dump,
    observations,
    parse,
)
from esflow import score

HORIZON = list(range(HISTORY + 30, END + 1, 30))
GROUPS = ("prior", "posterior")
STREAMS = ("field", *WELLS)


def load(folder):
    raw = (folder / "frozen.json").read_bytes()
    cfg = json.loads(raw)
    truth = json.loads((folder / "truth.json").read_bytes())
    if digest(raw) != truth["frozen_sha256"]:
        raise ValueError("forecast manifest changed")
    if (cfg["history"], cfg["end"], cfg["cadence"], cfg["n"], cfg["alphas"]) != (
        HISTORY,
        END,
        30,
        MEMBERS,
        ALPHAS,
    ):
        raise ValueError("forecast protocol mismatch")
    if len(set(cfg["active_logk_hashes"])) != MEMBERS + 1:
        raise ValueError("expected different active fields for the prior and truth")
    if [(a["day"], a["key"], a["sd"], tuple(a["location"])) for a in cfg["observations"]] != OBS:
        raise ValueError("unexpected observations")
    if any(day > HISTORY for day, *_ in OBS):
        raise ValueError("forecast data in analysis")
    actual = truth["record"]
    if actual["binary"] != cfg["binary_sha256"]:
        raise ValueError("simulator mismatch")
    ref, worst = parse(actual, END)
    if observations(ref) != [a["clean"] for a in cfg["observations"]]:
        raise ValueError("reference changed")
    data = [a["observed"] for a in cfg["observations"]]
    pools = {}
    for name in GROUPS:
        content = (folder / f"{name}.json.gz").read_bytes()
        if digest(content) != cfg["forecasts"][name]:
            raise ValueError(f"modified {name} forecasts")
        records = json.loads(gzip.decompress(content))
        if len(records) != MEMBERS or len({r["deck"] for r in records}) != MEMBERS:
            raise ValueError("incomplete or duplicated ensemble")
        if actual["deck"] in {r["deck"] for r in records}:
            raise ValueError("reference included in forecasts")
        pools[name] = []
        for r, s in zip(records, cfg["work"][name], strict=True):
            if r["binary"] != cfg["binary_sha256"] or dict(deck=r["deck"], **r["stats"]) != s:
                raise ValueError(f"mismatched {name} member")
            rows, err = parse(r, END)
            worst = max(worst, err)
            pools[name].append(rows)
        expected = cfg["posterior_fit"] if name == "posterior" else cfg["updates"][0]["before"]
        calculated = diagnostics([observations(r) for r in pools[name]], data)
        if any(
            not math.isclose(v, expected[k][m], rel_tol=1e-12)
            for k, res in calculated.items()
            for m, v in res.items()
        ):
            raise ValueError("history diagnostics changed")
    stats = {**cfg["work"], "truth_forecast": [actual["stats"]]}
    if {name: len(r) for name, r in stats.items()} != {
        "prior": 100,
        "posterior": 100,
        "truth_history": 1,
        "truth_forecast": 1,
        "update_1": 100,
        "update_2": 100,
        "update_3": 100,
    }:
        raise ValueError("unexpected work counts")
    flat = [r for phase in stats.values() for r in phase]
    accounting = dict(
        simulations=len(flat),
        max_well_sum_error=worst,
        max_cnv=max(r["max_cnv"] for r in flat),
        max_balance=max(r["max_balance"] for r in flat),
        max_abs_inventory_error=[max(abs(r["inventory_error"][j]) for r in flat) for j in range(3)],
        **{
            key: sum(r[key] for r in flat)
            for key in (
                "report_steps",
                "accepted_steps",
                "rejected_steps",
                "newton_iterations",
                "linear_iterations",
            )
        },
    )
    return ref, pools, accounting, cfg


def water_cut(oil, water):
    if oil + water <= 0:
        raise ValueError("undefined water cut")
    return water / (oil + water)


def values(row, name):
    if name == "field":
        o, w = row["FOPR"], row["FWPR"]
    else:
        o, w = row["WOPR_" + name], row["WWPR_" + name]
    return dict(oil=o, water=w, water_cut=water_cut(o, w))


def first(rows, name, level):
    """First crossing at a report date. A missing crossing is right-censored."""
    return next((d for d in sorted(rows) if values(rows[d], name)["water_cut"] >= level), None)


def timing(events, truth):
    def cdf(day):
        return sum(d is not None and d <= day for d in events) / len(events)

    def quantile(q):
        return next((d for d in range(30, END + 1, 30) if cdf(d) >= q), None)

    brier = fmean((cdf(d) - int(truth is not None and truth <= d)) ** 2 for d in HORIZON)
    return dict(
        q10=quantile(0.1),
        median=quantile(0.5),
        q90=quantile(0.9),
        by_cutoff=cdf(HISTORY),
        censored=sum(d is None for d in events),
        mean_brier=brier,
    )


def events(ref, pools, level):
    by_well = {}
    for w in WELLS:
        t = first(ref, w, level)
        future = t is None or t > HISTORY
        by_well[w] = dict(
            truth=t,
            future=future,
            **{key: timing([first(r, w, level) for r in pool], t) for key, pool in pools.items()},
        )
    eligible = [a for a in by_well.values() if a["future"]]
    return dict(
        threshold=level,
        wells=by_well,
        eligible=len(eligible),
        mean_brier={
            k: fmean(a[k]["mean_brier"] for a in eligible) if eligible else None for k in pools
        },
    )


def metrics(points):
    return {
        key: dict(
            crps=fmean(p[key]["crps"] for p in points),
            median_rmse=math.sqrt(fmean((p[key]["median"] - p["truth"]) ** 2 for p in points)),
            coverage=fmean(p[key]["covered"] for p in points),
            width=fmean(p[key]["q90"] - p[key]["q10"] for p in points),
        )
        for key in GROUPS
    }


def increment(rows, item):
    return rows[END][item] - rows[HISTORY][item]


def total(ref, pools, key, incremental):
    def volume(rows):
        return increment(rows, key) if incremental else rows[END][key]

    truth = volume(ref)
    return dict(
        truth=truth, **{k: score([volume(r) for r in pool], truth) for k, pool in pools.items()}
    )


def compute(ref, pools):
    curves = {}
    summary = {}
    for w in STREAMS:
        series = {k: [] for k in ("oil", "water", "water_cut")}
        for day in sorted(ref):
            point = values(ref[day], w)
            preds = {k: [values(r[day], w) for r in pool] for k, pool in pools.items()}
            for item, t in point.items():
                series[item].append(
                    dict(
                        day=day,
                        truth=t,
                        **{k: score([row[item] for row in v], t) for k, v in preds.items()},
                    )
                )
        curves[w] = series
        summary[w] = {k: metrics([p for p in v if p["day"] > HISTORY]) for k, v in series.items()}
    summary["pooled_wells"] = {
        k: metrics([p for w in WELLS for p in curves[w][k] if p["day"] > HISTORY])
        for k in curves["field"]
    }
    return dict(
        forecast_dates=HORIZON,
        rates=summary,
        incremental={k: total(ref, pools, k, True) for k in ("FOPT", "FWPT")},
        lifetime={k: total(ref, pools, k, False) for k in ("FOPT", "FWPT")},
        breakthrough=events(ref, pools, 0.01),
        half_water=events(ref, pools, 0.50),
    ), curves


def evaluate(folder):
    ref, pools, accounting, cfg = load(folder)
    result, curves = compute(ref, pools)
    result.update(
        work=accounting,
        history_rms=[step["before"] for step in cfg["updates"]] + [cfg["posterior_fit"]],
        clipped=[step["clipped"] for step in cfg["updates"]],
    )
    return result, curves


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=ROOT / "results/egg-life")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    report, series = evaluate(args.input)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "scores.json").write_text(
            json.dumps(report, allow_nan=False, indent=2) + "\n"
        )
        dump(args.output / "curves.json.gz", series)
    elif (
        json.loads((args.input / "scores.json").read_bytes()) != report
        or json.loads(gzip.decompress((args.input / "curves.json.gz").read_bytes())) != series
    ):
        raise ValueError("scores or quantiles changed")
    print(
        "Scored",
        len(HORIZON),
        "blind dates and",
        report["breakthrough"]["eligible"],
        "unseen breakthroughs.",
    )
    print("Field oil", report["rates"]["field"]["oil"])
    print("Incremental oil", report["incremental"]["FOPT"])
