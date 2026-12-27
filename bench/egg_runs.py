"""Content-addressed, resumable runs of the published 100-member Egg ensemble."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from egg import Published
from egg_observer import ROOT
from esflow.runner import Runner, run

DECK = "4a9005a703207b6d3bf876f651ac22c6b192825e45ae88e46ca6d7e8677b4b84"
HISTORY = 360
END = 3600
MEMBERS = 100


def digest(b):
    return hashlib.sha256(b).hexdigest()


def arguments():
    p = argparse.ArgumentParser()
    p.add_argument("--darcy", type=Path, default=ROOT.parent / "darcy")
    p.add_argument("--exe", type=Path, default=ROOT / "target/egg-observer/target/release/darcy")
    p.add_argument("--cache", type=Path, default=ROOT / "target/egg-cache")
    p.add_argument("--workers", type=int, default=6)
    return p


class Cases:
    def __init__(self, args):
        folder = args.darcy / ".data/egg"
        deck = (folder / "EGG_FIELD.DATA").read_bytes()
        if digest(deck) != DECK:
            raise ValueError("unexpected Darcy FIELD input")
        self.fields = Published(folder, deck.decode().split("\nTSTEP\n", 1)[0])
        self.exe = args.exe.resolve()
        self.binary = digest(self.exe.read_bytes())
        self.runner = Runner(args.workers)
        self.cache = args.cache
        self.cache.mkdir(parents=True, exist_ok=True)

    def batch(self, x, stop, tag, truth=False):
        if stop not in (HISTORY, END) or len(x) != (1 if truth else MEMBERS):
            raise ValueError("unexpected forecast horizon or ensemble size")
        start = time.monotonic()
        completed = []

        def evaluate(i, row, env):
            text = self.fields.render(i, row, truth)
            text += "\nTSTEP\n" + "30 " * (stop // 30) + "/\nEND\n"
            ident = digest(text.encode())
            key = digest((self.binary + ident).encode())
            file = self.cache / (key + ".json")
            if not file.exists():
                with TemporaryDirectory() as tmp:
                    case = Path(tmp) / "member.DATA"
                    case.write_text(text)
                    result = run([self.exe, case], env)
                lines = result.stderr.splitlines()
                record = dict(
                    deck=ident,
                    binary=self.binary,
                    field=result.stdout,
                    wells=lines[:-1],
                    stats=json.loads(lines[-1]),
                )
                pending = file.with_suffix(f".{os.getpid()}.{i}.tmp")
                pending.write_text(json.dumps(record, allow_nan=False))
                pending.replace(file)
            record = json.loads(file.read_text())
            if record["binary"] != self.binary or record["deck"] != ident:
                raise ValueError("mismatched cached result")
            completed.append(i)
            if len(completed) in (1, 5) or len(completed) % 10 == 0:
                print(
                    tag,
                    len(completed),
                    "of",
                    len(x),
                    round(time.monotonic() - start, 1),
                    "s",
                    flush=True,
                )
            return record

        return self.runner.map(evaluate, x)


if __name__ == "__main__":
    cases = Cases(arguments().parse_args())
    cases.batch([cases.fields.truth], HISTORY, "history", truth=True)
    cases.batch(cases.fields.prior, END, "prior")
