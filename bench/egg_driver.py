"""Egg benchmark inputs, pinned CPU/CUDA observer builds and batch decoding."""

import hashlib
import io
import json
import os
import subprocess as sp
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REV = "8eca0c657d23b6710d3a7f57822a9e11553df1e1"
TEST = (13, 18, 37, 38, 42, 47, 54, 56, 58, 61, 62, 63, 67, 73, 74, 78, 79, 84, 96, 98)
TRAIN = tuple(i for i in range(1, 101) if i not in TEST)
METERS = ["FOPR", "FWPR", "FOPT", "FWPT"] + [f"WBHP_INJECT{i}" for i in range(1, 9)]
METERS += [f"W{phase}PR_PROD{i}" for i in range(1, 5) for phase in ("O", "W")]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def sources(darcy):
    raw = sp.check_output(
        ["git", "-C", darcy, "archive", REV, "src", "cuda", "build.rs", "Cargo.toml", "Cargo.lock"]
    )
    with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
        files = {
            m.name: archive.extractfile(m).read()
            for m in archive
            if m.isfile() and Path(m.name).suffix in (".rs", ".cu", ".cuh", ".lock", ".toml")
        }
    for name, anchor, loop, rates in (
        ("model", "        let blocks = opt\n            .blocks", "w in &self.wells", "w.q.0"),
        ("blackoil", "        emit(Report {", "(w,q) in controls.iter().zip(&wells)", "q.q"),
    ):
        key = f"src/{name}.rs"
        text = files[key].decode()
        if text.count(anchor) != 1:
            raise ValueError("unexpected report source")
        hook = (
            "        for " + loop + " {\n            if !w.injector {\n"
            "                let [o,a,g]=" + rates + ";\n"
            '                eprintln!("PROD,{day},{},{o},{a},{g}",w.name);\n'
            "            }\n        }\n"
        )
        files[key] = text.replace(anchor, hook + anchor).encode()
    files["src/bin/egg-batch.rs"] = (ROOT / "bench/egg_batch.rs").read_bytes()
    return files


def inputs(darcy):
    from egg import Published

    DECK = "4a9005a703207b6d3bf876f651ac22c6b192825e45ae88e46ca6d7e8677b4b84"
    folder = darcy / ".data/egg"
    raw = (folder / "EGG_FIELD.DATA").read_bytes()
    if sha(raw) != DECK:
        raise ValueError("wrong FIELD template")
    p = Published(folder, raw.decode().split("\nTSTEP\n", 1)[0])
    active = np.array(p.head.split("ACTNUM")[1].split("/")[0].split(), dtype=np.int32).astype(bool)
    if active.sum() != 18553:
        raise ValueError("wrong active mask")
    # Build the template from a training field. No truth permeability is needed.
    template = p.render(0, p.prior[0], False) + "\nTSTEP\n" + "30 " * 120 + "/\nEND\n"
    return template.encode(), np.array(p.prior), np.array(p.ratios), active


def decode(out, diag, end, n):
    data = out.split("day,FOPR,")[1:]
    lines = iter(diag.splitlines())
    if len(data) != n:
        raise ValueError("incomplete run")
    stats = []
    y = np.empty((n, end, len(METERS)))
    worst = 0.0
    for i, part in enumerate(data):
        header, *rows = ("day,FOPR," + part).splitlines()
        lookup = header.split(",")
        if len(rows) != end:
            raise ValueError("incomplete trajectory")
        for j, line in enumerate(rows):
            row = dict(zip(lookup, map(float, line.split(",")), strict=True))
            if row["day"] != 30 * (j + 1) or any(
                row[k] != 0 for k in ("FGPR", "FGPT", "FGIR", "FGIT")
            ):
                raise ValueError("unexpected day or gas")
            names = set()
            for _ in range(4):
                tag, t, w, o, a, g = next(lines).split(",")
                if tag != "PROD" or float(t) != row["day"] or float(g) != 0 or w in names:
                    raise ValueError("invalid well report")
                names.add(w)
                row["WOPR_" + w], row["WWPR_" + w] = float(o), float(a)
            y[i, j] = [row[k] for k in METERS]
        s = json.loads(next(lines))
        if (
            s["active_cells"] != 18553
            or s["report_steps"] != end
            or s["accepted_steps"] < end
            or not 0 <= s["max_cnv"] <= 1e-4
            or not 0 <= s["max_balance"] <= 1e-7
            or not np.isfinite(s["inventory_error"]).all()
            or s["inventory_error"][2] != 0
        ):
            raise ValueError(s)
        stats.append(s)
    if next(lines, None) is not None or not np.isfinite(y).all():
        raise ValueError("malformed output")
    rates = y[:, :, 12:].reshape(n, end, 4, 2)
    worst = float(np.max(np.abs(rates.sum(axis=2) - y[:, :, :2])))
    if worst > 1e-7 or rates.min() < -1e-7 or rates.sum(axis=-1).min() <= 0:
        raise ValueError("well totals")
    return y, stats, worst


def simulate(exe, deck, logk, ratio, end):
    k = np.exp(logk)
    raw = np.stack((k, k * ratio), axis=1).astype("<f8", copy=False).tobytes()
    proc = sp.run(
        [exe, deck, str(len(k)), str(end)],
        input=raw,
        capture_output=True,
        env=dict(os.environ, DARCY_AMG_THREADS="1", OMP_NUM_THREADS="1"),
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr[-600:].decode(errors="replace"))
    return decode(proc.stdout.decode(), proc.stderr.decode(), end, len(k))


def inputs_bytes(darcy, ids):
    deck, x, r, mask = inputs(darcy)
    buf = io.BytesIO()
    np.savez_compressed(buf, logk=x[np.array(ids) - 1], ratio=r[np.array(ids) - 1], mask=mask)
    return {"egg.DATA": deck, "input.npz": buf.getvalue()}


if __name__ == "__main__":
    import sys

    darcy = Path(sys.argv[1])
    dest = ROOT / "target/driver"
    for name, data in {**sources(darcy), **inputs_bytes(darcy, TRAIN[:2])}.items():
        f = dest / name
        f.parent.mkdir(exist_ok=True, parents=True)
        f.write_bytes(data)
