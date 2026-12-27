"""Build a private copy of the pinned FIELD executable with well-rate telemetry."""

import argparse
import subprocess
import tarfile
from io import BytesIO
from pathlib import Path

REV = "8eca0c657d23b6710d3a7f57822a9e11553df1e1"
ROOT = Path(__file__).resolve().parents[1]


def build(darcy, dest):
    files = ["Cargo.toml", "Cargo.lock", "build.rs", "src", "cuda"]
    snapshot = subprocess.check_output(["git", "-C", darcy, "archive", REV, *files])
    dest.mkdir(parents=True, exist_ok=False)
    with tarfile.open(fileobj=BytesIO(snapshot)) as archive:
        archive.extractall(dest, filter="data")
    model = dest / "src/model.rs"
    text = model.read_text()
    anchor = "            bhp.push((w.name.clone(), w.bhp));"
    if text.count(anchor) != 1:
        raise ValueError("unexpected FIELD report source")
    observer = """
            if !w.injector {
                eprintln!(
                    "PROD,{day},{},{},{},{}",
                    w.name, w.q.0[0], w.q.0[1], w.q.0[2]
                );
            }"""
    model.write_text(text.replace(anchor, anchor + observer))
    subprocess.run(
        ["cargo", "+1.92.0", "build", "--offline", "--release", "--locked", "--bin", "darcy"],
        cwd=dest,
        check=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--darcy", type=Path, default=ROOT.parent / "darcy")
    p.add_argument("--dest", type=Path, default=ROOT / "target/egg-observer")
    a = p.parse_args()
    build(a.darcy, a.dest)
