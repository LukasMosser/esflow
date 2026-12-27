"""Opt-in bounded GPU verification. Only source, locked crates and pinned public inputs."""

import hashlib
import io
import json
import os
import subprocess as sp
import tarfile
import tempfile
import zlib
from pathlib import Path

import modal

DARCY = "8eca0c657d23b6710d3a7f57822a9e11553df1e1"
RUMBAL = "3974ca37817839b92d2c27512b8af8cef06332d1"
MANIFEST = "8c755885fe0b7eb50a370abed996f7c747843757ee179911defa6729782493d5"
app = modal.App("esflow-verify")
# Same CUDA base image as Darcy bench/blackoil/darcy.py, with the project's Rust version.
image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("ca-certificates", "curl", "build-essential")
    .run_commands(
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.92.0"
    )
    .env(
        {
            "PATH": "/root/.cargo/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
        }
    )
)
BASE = Path("/tmp/esflow-verify")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def payload(root, darcy, rumbal):
    files = {}

    def snapshot(repo, rev, paths):
        raw = sp.check_output(["git", "-C", repo, "archive", rev, *paths])
        with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
            for entry in archive:
                if entry.isfile() and Path(entry.name).suffix in (
                    ".toml",
                    ".lock",
                    ".rs",
                    ".cu",
                    ".cuh",
                    ".DATA",
                    ".json",
                ):
                    files[repo.name + "/" + entry.name] = archive.extractfile(entry).read()

    if darcy.name != "darcy" or rumbal.name != "rumbal":
        raise ValueError("expected sibling darcy and rumbal")
    src = ["Cargo.toml", "Cargo.lock", "src"]
    snapshot(
        darcy,
        DARCY,
        [
            *src,
            "cuda",
            "build.rs",
            "tests",
            "bench/norne/inputs.json",
            "results/norne/full/flow.json",
        ],
    )
    snapshot(
        rumbal,
        RUMBAL,
        [
            *src,
            *["native/" + s for s in src],
            *["native/vendor/darcy/" + s for s in [*src, "build.rs", "cuda"]],
            "bench/native/cases/shared_manifold.DATA",
            "bench/native/cases/shared_manifold.json",
        ],
    )
    manifest = json.loads(files["darcy/bench/norne/inputs.json"])
    if sha(json.dumps(manifest, sort_keys=True).encode()) != MANIFEST:
        raise ValueError("invalid manifest")
    for name, h in manifest.items():
        data = (darcy / ".data/norne" / name).read_bytes()
        if sha(data) != h:
            raise ValueError(name)
        files["darcy/.data/norne/" + name] = data
    for pattern in [
        "Cargo.toml",
        "Cargo.lock",
        "src/*.rs",
        "bindings/Cargo.toml",
        "bindings/Cargo.lock",
        "bindings/src/*.rs",
        "python/esflow/*.py",
        "bench/coupled.py",
        "bench/norne.py",
        "bench/hardware.py",
    ]:
        for p in root.glob(pattern):
            if p.resolve() != p or not p.is_file():
                raise ValueError(p)
            files["esflow/" + str(p.relative_to(root))] = p.read_bytes()
    with tempfile.TemporaryDirectory() as tmp:
        vend = Path(tmp) / "vendor"
        sp.run(
            [
                "cargo",
                "vendor",
                "--locked",
                "--offline",
                "--versioned-dirs",
                "--manifest-path",
                root / "bindings/Cargo.toml",
                "--sync",
                rumbal / "native/Cargo.toml",
                vend,
            ],
            check=True,
            stdout=sp.DEVNULL,
        )
        for p in vend.rglob("*"):
            if p.is_file() and not p.is_symlink():
                files[str(p.relative_to(tmp))] = p.read_bytes()
    files[".cargo/config.toml"] = (
        b'[source.crates-io]\nreplace-with = "local"\n[source.local]\ndirectory = "vendor"\n'
    )
    return files


def unpack(files):
    BASE.mkdir()
    os.chdir(BASE)
    for name, raw in files.items():
        path = Path(name)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(zlib.decompress(raw))
    os.environ.update(
        CUDA_ARCH="sm_90",
        OMP_NUM_THREADS="1",
        DARCY_AMG_THREADS="1",
        CARGO_NET_OFFLINE="true",
        PYTHONPATH=str(BASE / "esflow/python"),
        PYO3_PYTHON="python3",
    )


@app.function(
    image=image,
    cpu=6,
    memory=16384,
    timeout=480,
    max_containers=1,
    retries=0,
    single_use_containers=True,
)
def compile_cpu(files):
    unpack(files)
    flags = ["--release", "--locked", "--features", "cuda"]
    tests = []
    # Use the same absolute paths on both workers for embedded CARGO_BIN_EXE values.
    run = sp.check_output(
        ["cargo", "test", *flags, "--no-run", "--message-format=json-render-diagnostics"],
        cwd="darcy",
        text=True,
    )
    for entry in map(json.loads, run.splitlines()):
        if entry.get("executable") and entry["profile"]["test"]:
            tests.append(str(Path(entry["executable"]).relative_to(BASE)))
    if not tests:
        raise ValueError("no test executables")
    sp.run(["cargo", "build", *flags, "--bins"], cwd="darcy", check=True)
    sp.run(
        [
            "cargo",
            "build",
            *flags,
            "--manifest-path",
            "native/Cargo.toml",
            "--target-dir",
            "target",
        ],
        cwd="rumbal",
        check=True,
    )
    sp.run(
        ["cargo", "build", "--release", "--locked", "--manifest-path", "bindings/Cargo.toml"],
        cwd="esflow",
        check=True,
    )
    dest = "esflow/python/esflow/_native.so"
    Path(dest).write_bytes(Path("esflow/bindings/target/release/lib_native.so").read_bytes())
    paths = [
        *tests,
        dest,
        "rumbal/target/release/rumbal-darcy",
        *[
            "darcy/target/release/" + k
            for k in ["darcy", "darcy-init", "darcy-cuda", "darcy-history"]
        ],
    ]
    return tests, {p: zlib.compress(Path(p).read_bytes(), 1) for p in paths}


@app.function(
    image=image,
    gpu="H100!",
    cpu=4,
    memory=16384,
    timeout=240,
    max_containers=1,
    retries=0,
    single_use_containers=True,
)
def hardware(files, tests, programs):
    unpack({**files, **programs})
    for path in programs:
        Path(path).chmod(0o700)
    result = {
        "device": sp.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip(),
        "rustc": sp.check_output(["rustc", "-V"], text=True).strip(),
        "cuda": "12.8.1",
        "tests": [],
        "failures": [],
    }
    for path in tests:
        proc = sp.run([BASE / path], cwd="darcy", text=True, capture_output=True, timeout=45)
        if proc.returncode:
            result["failures"].append([path, proc.stdout[-1000:], proc.stderr[-500:]])
            continue
        result["tests"].append(
            [Path(path).name, next(s for s in proc.stdout.splitlines() if "test result:" in s)]
        )
    sp.run(["python3", "esflow/bench/hardware.py"], check=True)
    return dict(result, **json.loads(Path("report.json").read_text()))


@app.local_entrypoint()
def main(siblings: str = ""):
    root = Path(__file__).resolve().parents[1]
    base = Path(siblings).resolve() if siblings else root.parent
    files = payload(root, base / "darcy", base / "rumbal")
    digest = sha(b"".join(k.encode() + b"\0" + files[k] for k in sorted(files)))
    print("Input digest", digest, flush=True)
    packed = {k: zlib.compress(data, 1) for k, data in files.items()}
    tests, programs = compile_cpu.remote({k: b for k, b in packed.items() if "/.data/" not in k})
    inputs = {
        k: b
        for k, b in packed.items()
        if k.startswith(
            (
                "darcy/.data/",
                "darcy/tests/",
                "darcy/cuda/",
                "darcy/bench/",
                "darcy/results/",
                "esflow/python/",
                "esflow/bench/",
                "rumbal/bench/",
            )
        )
    }
    for header in ("darcy/cuda/fluid.cuh", "darcy/cuda/metric.cuh"):
        if header not in inputs:
            raise ValueError(f"missing test header {header}")
    report = hardware.remote(inputs, tests, programs)
    report.update(darcy=DARCY, rumbal=RUMBAL, input_sha256=digest)
    (root / "target").mkdir(exist_ok=True)
    (root / "target/gpu.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if report["errors"] or report["failures"]:
        raise RuntimeError(report["errors"], report["failures"])
    print(report["device"], report["coupled"]["max_difference"], "Norne", report["norne"]["active"])
