"""Ordered CPU/GPU scheduling with one isolated process per simulator run."""

import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import SimpleQueue


class Runner:
    """Ordered map. Empty devices means CPU; CUDA has one slot per device."""

    def __init__(self, workers=1, devices=()):
        ids = tuple(map(str, devices))
        if len(set(ids)) != len(ids) or any(not i.isdecimal() for i in ids):
            raise ValueError("expected distinct GPU indices")
        if workers < 1:
            raise ValueError("need at least one worker")
        self.backend = "cuda" if ids else "cpu"
        self.devices = ids
        self.workers = len(ids) or workers
        self.slots = SimpleQueue()
        for dev in ids or [None] * workers:
            self.slots.put(dev)

    def map(self, fn, members):
        """fn(index, member, environment) must raise on failure. Preserve input order."""

        def task(pair):
            idx, x = pair
            dev = self.slots.get()
            try:
                env = dict(os.environ, DARCY_AMG_THREADS="1", OMP_NUM_THREADS="1")
                if dev is not None:
                    env["CUDA_VISIBLE_DEVICES"] = dev
                return fn(idx, x, env)
            except Exception as exc:
                raise RuntimeError(f"member {idx}, {self.backend} device {dev}: {exc}") from exc
            finally:
                self.slots.put(dev)

        with ThreadPoolExecutor(self.workers) as pool:
            return list(pool.map(task, enumerate(members)))


def run(cmd, env, case=None, timeout=900):
    proc = subprocess.run(
        cmd,
        input=None if case is None else json.dumps(case, allow_nan=False),
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
    )
    if proc.returncode:
        raise RuntimeError(f"{Path(cmd[0]).name} exited {proc.returncode}: {proc.stderr[-1500:]}")
    return proc


def rumbal(binary, case, env, *, deck=None, backend="cpu"):
    """Standalone Rumbal JSON case or native coupled FIELD forecast (SI report)."""
    cmd = [binary, "run", "-"]
    if backend not in ("cpu", "cuda"):
        raise ValueError("unsupported backend")
    if deck is not None:
        cmd.extend([deck, "--backend", backend])
    elif backend != "cpu":
        raise ValueError("standalone Rumbal requires CPU")
    report = json.loads(run(cmd, env, case).stdout)
    if report["schema_version"] != 1 or report["kind"] != case["kind"]:
        raise ValueError("unexpected simulation report")
    if deck is not None and report["backend"] != backend:
        raise ValueError("incorrect backend")
    return report
