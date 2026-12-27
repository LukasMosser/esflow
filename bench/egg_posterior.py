"""Read the local Egg posterior and reconstruct the exact inputs for subsequent work."""

import argparse
import gzip
import json
import sys
from array import array
from pathlib import Path

from egg import Published
from egg_runs import DECK, END, MEMBERS, ROOT, digest

FILENAME = "posterior-logkx.f64le.gz"


def read_models(path, manifest):
    """Yield log Kx in I-fastest order. Member numbers are one-based."""
    if digest(path.read_bytes()) != manifest["posterior_sha256"]:
        raise ValueError("posterior checksum mismatch")
    ids = manifest["updates"][-1]["logk_hashes"]
    if len(ids) != MEMBERS:
        raise ValueError("wrong posterior size")
    with gzip.open(path, "rb") as handle:
        for i, expected in enumerate(ids, 1):
            raw = handle.read(25200 * 8)
            if len(raw) != 25200 * 8 or digest(raw) != expected:
                raise ValueError(f"invalid member {i}")
            row = array("d")
            row.frombytes(raw)
            if sys.byteorder != "little":
                row.byteswap()
            yield i, row
        if handle.read(1):
            raise ValueError("trailing model data")


def render(darcy, path, manifest):
    """Yield validated, self-contained Darcy FIELD decks in prior order."""
    folder = darcy / ".data/egg"
    template = (folder / "EGG_FIELD.DATA").read_bytes()
    if digest(template) != DECK:
        raise ValueError("unexpected Darcy template")
    fields = Published(folder, template.decode().split("\nTSTEP\n", 1)[0])
    for i, x in read_models(path, manifest):
        deck = fields.render(i - 1, x, False) + "\nTSTEP\n" + "30 " * (END // 30) + "/\nEND\n"
        if digest(deck.encode()) != manifest["work"]["posterior"][i - 1]["deck"]:
            raise ValueError(f"wrong deck {i}")
        yield i, deck


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--darcy", type=Path, default=ROOT.parent / "darcy")
    p.add_argument("--manifest", type=Path, default=ROOT / "results/egg-life/frozen.json")
    p.add_argument("--models", type=Path, default=ROOT / ".data/egg-life" / FILENAME)
    p.add_argument("--member", type=int)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if (args.member is None) != (args.output is None):
        p.error("provide --member with --output or neither to validate all")
    if args.member is not None and not 1 <= args.member <= MEMBERS:
        p.error("expected --member between 1 and 100")
    cfg = json.loads(args.manifest.read_bytes())
    for number, deck in render(args.darcy, args.models, cfg):
        if args.member == number:
            with args.output.open("x") as handle:
                handle.write(deck)
            print("Verified and exported", number)
            break
    else:
        print("Verified all", MEMBERS, "posterior decks")
