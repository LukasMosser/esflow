"""Compare one prior member against a stock CPU executable and verify the reporting hook."""

import argparse
import gzip
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from egg import Published
from egg_forecast import END, ROOT, parse
from egg_runs import digest
from esflow.runner import run


def compare(args):
    egg = args.darcy / ".data/egg"
    fields = Published(egg, (egg / "EGG_FIELD.DATA").read_text().split("\nTSTEP\n", 1)[0])
    text = fields.render(0, fields.prior[0], False) + "\nTSTEP\n" + "30 " * (END // 30) + "/\nEND\n"
    ident = digest(text.encode())
    if args.cache is not None:
        samples = [json.loads(path.read_bytes()) for path in args.cache.glob("*.json")]
        (reference,) = [sample for sample in samples if sample["deck"] == ident]
    else:
        reference = json.loads(gzip.decompress((args.input / "prior.json.gz").read_bytes()))[0]
    if reference["deck"] != ident:
        raise ValueError("wrong prior deck")
    _, error = parse(reference, END)
    result = dict(
        deck=ident,
        recorded_binary=reference["binary"],
        days=END,
        reports=END // 30,
        field_csv_sha256=digest(reference["field"].encode()),
        max_sum_error=error,
    )

    def counters(stats):
        return {k: v for k, v in stats.items() if not k.endswith("_s")}

    env = dict(os.environ, DARCY_AMG_THREADS="1", OMP_NUM_THREADS="1")
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "member.DATA"
        path.write_text(text)
        for tag, exe in (("stock", args.stock), ("observer", args.observer)):
            proc = run([exe, path], env)
            *wells, stats = proc.stderr.splitlines()
            if (
                proc.stdout != reference["field"]
                or counters(json.loads(stats)) != counters(reference["stats"])
                or wells != (reference["wells"] if tag == "observer" else [])
            ):
                raise ValueError(f"{tag} differs from measured result")
            result[tag] = dict(
                sha256=digest(exe.read_bytes()),
                identical_field_csv=True,
                identical_counters=True,
                producer_samples=len(wells),
            )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=ROOT / "results/egg-life")
    p.add_argument("--darcy", type=Path, default=ROOT.parent / "darcy")
    p.add_argument("--cache", type=Path)
    p.add_argument("--stock", type=Path, required=True)
    p.add_argument(
        "--observer", type=Path, default=ROOT / "target/egg-observer/target/release/darcy"
    )
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    evidence = compare(a)
    a.output.write_text(json.dumps(evidence, indent=2) + "\n")
    print(evidence)
