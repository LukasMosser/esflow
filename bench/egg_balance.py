"""Sensitivity check for intermediate histories above 1 ppm cumulative inventory error.

Run after the experiment with the same binary, inputs and populated case cache.
The tightened diagnostics are saved separately and never fed back into the fit.
"""

import json
import math
import tempfile
from pathlib import Path

from egg_forecast import ALPHAS, HISTORY, OBS, ROOT, fit, observations, parse
from egg_runs import Cases, arguments, digest
from esflow.runner import Runner, run

STRICT = ["--cnv", "1e-5", "--balance", "1e-8", "--linear-tol", "0.001"]


class HistoryReplay(Cases):
    def __init__(self, args):
        super().__init__(args)
        self.checks = []

    def batch(self, x, stop, tag, truth=False):
        # Only regenerate the three historical batches. End the replay before
        # the full posterior, and never request future truth for this check.
        if tag == "posterior":
            raise HistoryComplete
        if truth and stop > HISTORY:
            raise ValueError("unexpected request for withheld dates")
        records = super().batch(x, stop, tag, truth)
        if tag.startswith("update_"):
            for i, r in enumerate(records):
                if max(map(abs, r["stats"]["inventory_error"])) >= 1e-6:
                    self.checks.append(self.compare(tag, i, x[i], r))
        return records

    def compare(self, tag, i, row, record):
        text = (
            self.fields.render(i, row, False) + "\nTSTEP\n" + "30 " * (HISTORY // 30) + "/\nEND\n"
        )
        if digest(text.encode()) != record["deck"]:
            raise ValueError("reconstruction mismatch")
        with tempfile.TemporaryDirectory() as folder:
            case = Path(folder) / "tighter.DATA"
            case.write_text(text)
            result = Runner().map(lambda j, v, env: run([self.exe, case, *STRICT], env), [None])[0]
        *wells, stats = result.stderr.splitlines()
        strict = dict(field=result.stdout, wells=wells, stats=json.loads(stats))
        base = parse(record, HISTORY)[0]
        new = parse(strict, HISTORY)[0]
        difference = [
            (a - b) / o[2]
            for a, b, o in zip(observations(new), observations(base), OBS, strict=True)
        ]
        return dict(
            phase=tag,
            member=i + 1,
            deck=record["deck"],
            original=record["stats"],
            tighter=strict["stats"],
            max_change_sigma=max(map(abs, difference)),
            rms_change_sigma=math.sqrt(math.fsum(d * d for d in difference) / len(difference)),
            max_abs_change={
                k: max(abs(new[d][k] - base[d][k]) for d in new)
                for k in ("FOPR", "FWPR", "FOPT", "FWPT")
            },
        )


class HistoryComplete(Exception):
    pass


if __name__ == "__main__":
    p = arguments()
    p.add_argument("--output", type=Path, default=ROOT / "target/egg-balance.json")
    args = p.parse_args()
    cases = HistoryReplay(args)
    # fit writes the parameter archive just before requesting the posterior.
    # Keep that write separate from the original study by using an isolated
    # cache populated with only the measured per-deck input/response pairs.
    with tempfile.TemporaryDirectory() as scratch:
        cache = Path(scratch)
        for source in cases.cache.glob("*.json"):
            (cache / source.name).symlink_to(source.resolve())
        cases.cache = cache
        try:
            fit(cases, cache)
        except HistoryComplete:
            pass
    report = dict(
        binary=cases.binary,
        options=STRICT,
        history_checks=cases.checks,
        intermediate_runs=100 * (len(ALPHAS) - 1),
    )
    args.output.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print("Checked intermediate histories", len(cases.checks))
