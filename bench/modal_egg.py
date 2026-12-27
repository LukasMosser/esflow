"""Opt-in bounded GPU verification. Pinned Darcy CUDA and public Egg inputs."""

import hashlib
import io
import json
import os
import subprocess as sp
import tempfile
from pathlib import Path

import modal

app = modal.App("esflow-egg")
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
worker = image.pip_install("numpy==2.2.6", "cupy-cuda12x==13.6.0")
ROOT = Path(__file__).resolve().parents[1]


def require_workspace(expected):
    """Verify the account associated with the credentials before any paid call."""
    active = modal.Workspace.from_context()
    active.hydrate()
    if not expected or active.name != expected:
        raise RuntimeError(f"Modal workspace {active.name!r} differs from requested {expected!r}")
    print(f"Verified Modal workspace {active.name}", flush=True)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def extract(files):
    for key, data in files.items():
        path = Path(key)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


@app.function(image=image, cpu=6, memory=16384, timeout=420, retries=0, max_containers=1)
def compile_batch(files):
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        extract(files)
        sp.run(
            [
                "cargo",
                "build",
                "--offline",
                "--locked",
                "--release",
                "--features",
                "cuda",
                "--bin",
                "egg-batch",
            ],
            env=dict(os.environ, CUDA_ARCH="sm_90"),
            check=True,
        )
        return Path("target/release/egg-batch").read_bytes()


def device():
    return sp.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
        text=True,
    ).strip()


def install(files, binary):
    import sys

    extract(files)
    Path("egg-batch").write_bytes(binary)
    Path("egg-batch").chmod(0o700)
    sys.path.insert(0, os.getcwd())


@app.function(
    image=worker, gpu="H100!", cpu=2, memory=8192, timeout=150, retries=0, max_containers=1
)
def qualify(files, binary):
    import time

    import cupy as cp
    import numpy as np

    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        install(files, binary)
        from egg_driver import simulate

        q = cp.linalg.solve(cp.eye(8), cp.eye(8))
        assert float(q.trace()) == 8
        z = np.load("input.npz")
        report = dict(
            device=device(),
            binary=sha(binary),
            cupy=cp.__version__,
            numpy=np.__version__,
            batches=[],
        )
        for end in [12, 120]:
            start = time.perf_counter()
            y, stats, worst = simulate("./egg-batch", "egg.DATA", z["logk"], z["ratio"], end)
            report["batches"].append(
                dict(
                    end=end,
                    elapsed=time.perf_counter() - start,
                    stats=stats,
                    closure=worst,
                    values=y.tolist(),
                )
            )
            print(end, [s["solver_s"] for s in stats], flush=True)
        return report


@app.local_entrypoint()
def pilot(workspace: str, darcy: str = ""):
    require_workspace(workspace)

    import sys

    sys.path.insert(0, str(ROOT / "bench"))
    from egg_driver import TRAIN, inputs_bytes, sources

    path = Path(darcy) if darcy else ROOT.parent / "darcy"
    files = inputs_bytes(path, TRAIN[:2])
    files["egg_driver.py"] = (ROOT / "bench/egg_driver.py").read_bytes()
    cache = ROOT / ".data/egg-split"
    cache.mkdir(parents=True, exist_ok=True)
    src = sources(path)
    source_hash = sha(b"".join(k.encode() + b"\0" + src[k] for k in sorted(src)))
    binary = compile_batch.remote(src)
    (cache / "egg-batch").write_bytes(binary)
    (cache / "source").write_text(source_hash)
    result = qualify.remote(files, binary)
    result.update(inputs={k: sha(v) for k, v in files.items()}, source=source_hash)
    (cache / "pilot.json").write_text(json.dumps(result, allow_nan=False))
    print(result["device"], [b["elapsed"] for b in result["batches"]])


def cached(root, darcy):
    from egg_driver import sources

    cache = root / ".data/egg-split"
    src = sources(darcy)
    source_hash = sha(b"".join(k.encode() + b"\0" + src[k] for k in sorted(src)))
    binary = (cache / "egg-batch").read_bytes()
    report = json.loads((cache / "pilot.json").read_text())
    if report["source"] != source_hash or sha(binary) != report["binary"]:
        raise ValueError("GPU pilot and batch build differ")
    return binary, cache


@app.function(
    image=worker,
    gpu="H100!",
    cpu=2,
    memory=8192,
    timeout=225,
    retries=0,
    max_containers=4,
    single_use_containers=True,
)
def baseline(files, binary, offset):
    import numpy as np

    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        install(files, binary)
        from egg_driver import simulate

        z = np.load("input.npz")
        y, s, e = simulate("./egg-batch", "egg.DATA", z["logk"], z["ratio"], 120)
        return dict(
            offset=offset,
            binary=sha(binary),
            device=device(),
            stats=s,
            closure=e,
            values=y.tolist(),
        )


@app.local_entrypoint()
def prior(workspace: str, darcy: str = ""):
    require_workspace(workspace)

    import sys

    import numpy as np

    sys.path.insert(0, str(ROOT / "bench"))
    from egg_driver import TRAIN, inputs_bytes

    path = Path(darcy) if darcy else ROOT.parent / "darcy"
    binary, cache = cached(ROOT, path)
    files = inputs_bytes(path, TRAIN)
    z = np.load(io.BytesIO(files["input.npz"]))

    def parts():
        for j in range(0, 80, 20):
            if (cache / f"prior-{j}.json").exists():
                continue
            b = io.BytesIO()
            np.savez_compressed(b, logk=z["logk"][j : j + 20], ratio=z["ratio"][j : j + 20])
            yield (
                {
                    "input.npz": b.getvalue(),
                    "egg.DATA": files["egg.DATA"],
                    "egg_driver.py": (ROOT / "bench/egg_driver.py").read_bytes(),
                },
                binary,
                j,
            )

    for result in baseline.starmap(parts(), order_outputs=False):
        (cache / f"prior-{result['offset']}.json").write_text(json.dumps(result, allow_nan=False))
        print("Completed prior", result["offset"], flush=True)


@app.function(
    image=worker, gpu="H100!", cpu=2, memory=8192, timeout=120, retries=0, max_containers=1
)
def check_analysis(files, data):
    import cupy as cp
    import numpy as np

    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        install(files, b"")
        from egg_split import METHODS, MODES, Geology, analyze

        z = np.load("input.npz")
        y = np.load("history.npy")
        errors = {}
        for method in METHODS:
            answers = []
            for xp in (np, cp):
                geo = Geology(z["logk"], z["mask"], method, MODES, xp)
                x = analyze(
                    geo,
                    geo.initial,
                    y,
                    np.asarray(data),
                    np.random.default_rng(42).normal(size=y.shape),
                    4.0,
                    16.0,
                    1.01,
                )
                answers.append(geo.decode(x))
            errors[method] = float(np.max(np.abs(answers[0] - answers[1])))
            if not errors[method] < 1e-7:
                raise ValueError(errors)
        return errors


@app.function(
    image=worker,
    gpu="H100!",
    cpu=2,
    memory=8192,
    timeout=720,
    retries=0,
    max_containers=60,
    single_use_containers=True,
)
def solve_case(identity, method, data, files, binary):
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        install(files, binary)
        from egg_split import run_device

        report, blob = run_device(identity, method, data)
        report.update(
            device=device(), binary=sha(binary), inputs={k: sha(v) for k, v in files.items()}
        )
        return report, blob


def design(path):
    import numpy as np
    from egg_driver import TRAIN, inputs_bytes
    from egg_split import history

    binary, cache = cached(ROOT, path)
    files = inputs_bytes(path, TRAIN)
    for p in ("bench/egg_driver.py", "bench/egg_split.py", "python/esflow/calibration.py"):
        files[Path(p).name] = (ROOT / p).read_bytes()
    parts = []
    for j in range(0, 80, 20):
        a = json.loads((cache / f"prior-{j}.json").read_bytes())
        if a["offset"] != j or a["binary"] != sha(binary):
            raise ValueError("invalid baseline")
        parts.extend(a["values"])
    y = history(np.asarray(parts)[:, :12])
    if y.shape != (80, 40):
        raise ValueError("wrong training ensemble")
    stream = io.BytesIO()
    np.save(stream, y)
    files["history.npy"] = stream.getvalue()
    return binary, cache, files


@app.local_entrypoint()
def compare(workspace: str, max_new_cases: int, darcy: str = ""):
    require_workspace(workspace)

    import sys

    sys.path.insert(0, str(ROOT / "bench"))
    sys.path.insert(0, str(ROOT / "python/esflow"))
    from egg_split import METHODS, TEST, measurements

    path = Path(darcy) if darcy else ROOT.parent / "darcy"
    binary, cache, files = design(path)
    obs = measurements()
    out = cache / "runs"
    out.mkdir(exist_ok=True)
    jobs = []
    for i in TEST:
        for name in METHODS:
            if (out / f"{i}-{name}.json").exists():
                continue
            jobs.append((i, name, obs[i].tolist()))
    if len(jobs) > max_new_cases:
        raise ValueError(f"{len(jobs)} new cases exceed authorized count {max_new_cases}")
    print("New GPU cases", len(jobs), flush=True)
    if not jobs:
        return
    errors = check_analysis.remote(files, obs[TEST[0]].tolist())
    print("Preflight CPU vs GPU", errors, flush=True)
    (cache / "analysis.json").write_text(json.dumps(errors))
    failures = []
    for result in solve_case.starmap(
        jobs, kwargs={"files": files, "binary": binary}, order_outputs=False, return_exceptions=True
    ):
        if isinstance(result, Exception):
            failures.append(str(result)[-800:])
            print("FAILED", failures[-1], flush=True)
            continue
        report, blob = result
        stem = f"{report['identity']}-{report['method']}"
        if sha(blob) != report["predictions_sha256"]:
            raise ValueError("transfer failure")
        (out / f"{stem}.npz").write_bytes(blob)
        (out / f"{stem}.json").write_text(json.dumps(report, allow_nan=False))
        print("Completed", stem, round(report["elapsed"], 2), flush=True)
    if failures:
        raise RuntimeError(failures)
