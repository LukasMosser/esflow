"""Validated Apple GPU dispatch for independent Darcy FIELD members."""

import os
import re
import subprocess

import numpy as np
from egg_driver import decode


def simulate(exe, deck, logk, ratio, end):
    k = np.exp(logk)
    raw = np.stack((k, k * ratio), axis=1).astype("<f8", copy=False).tobytes()
    result = subprocess.run(
        [exe, deck, str(len(k)), str(end)],
        input=raw,
        capture_output=True,
        env=dict(os.environ, DARCY_AMG_THREADS="1", OMP_NUM_THREADS="1"),
    )
    if result.returncode:
        raise RuntimeError(result.stderr[-700:].decode(errors="replace"))
    return parse(result.stdout.decode(), result.stderr.decode(), end, len(k))


def parse(stdout, stderr, end, n):
    devices = []
    records = []
    for line in stderr.splitlines():
        matched = re.fullmatch(r"Darcy Metal: (.+), 18553 cells, ([1-9][0-9]*) blocks", line)
        if matched:
            devices.append((matched[1], int(matched[2])))
        else:
            records.append(line)
    if len(devices) != n or len(set(devices)) != 1:
        raise ValueError("missing or inconsistent Metal device record")
    curves, stats, closure = decode(stdout, "\n".join(records), end, n)
    for record in stats:
        if (
            not record.get("metal_products", 0) > 0
            or not 0 <= record["metal_retries"] <= record["newton_iterations"]
        ):
            raise ValueError("missing Metal dispatch or invalid retry count")
        record.update(device=devices[0][0], blocks=devices[0][1])
    return curves, stats, closure
