# Reproduction guide

Run from the esflow root. The standalone tests require no simulators.
All Python examples use CPython 3.12. The Rust toolchain is 1.92.0 and
the core and PyO3 extension have independent Cargo lockfiles.

## Verify and package

```sh
cargo fmt --all --check
cargo fmt --manifest-path bindings/Cargo.toml --check
cargo clippy --locked --all-targets -- -D warnings
cargo clippy --locked --manifest-path bindings/Cargo.toml -- -D warnings
cargo test --locked --all-targets
cargo test --locked --doc
python3.12 -m venv .venv
.venv/bin/python -m pip install 'maturin>=1.10,<2'
.venv/bin/maturin build --release --locked -o dist
.venv/bin/python -m pip install --no-index dist/*.whl
.venv/bin/python -m unittest discover -s tests -v
```

## Local inputs

Use clean siblings at these revisions for source-identical builds. Existing
working copies can be used for development. Binary hashes will vary.

| Simulator | Source revision |
|---|---|
| Darcy FIELD and METRIC CLI | 8eca0c657d23b6710d3a7f57822a9e11553df1e1 |
| Rumbal CLI and native adapter | 3974ca37817839b92d2c27512b8af8cef06332d1 |
| Darcy vendored in the native adapter | 90038fff4ef269a93cde05b50c878cf07d82b566 |

The following setup commands download public inputs if missing. The Egg
archive is pinned by SHA-256 and remains in the ignored .data directory.
The [dataset paper](https://doi.org/10.1002/gdj3.21) describes the original
geology. Honor upstream licenses. Source trees and data are kept separate.

```sh
(cd ../darcy && python3.12 bench/fetch.py && python3.12 bench/egg/prepare.py && python3.12 bench/norne/fetch.py)
cargo build --release --locked --manifest-path ../darcy/Cargo.toml --bin darcy --bin darcy-history
(cd ../rumbal && python3.12 native/verify_pin.py && cargo build --release --locked && cargo build --release --locked --manifest-path native/Cargo.toml --target-dir target)
.venv/bin/python bench/egg.py
```

## Recreate results without replacing the archive

```sh
mkdir -p target/replay
.venv/bin/python bench/linear.py --output target/replay/linear.json
.venv/bin/python bench/standalone.py --output target/replay/standalone.json
.venv/bin/python bench/coupled.py --output target/replay/coupled.json
.venv/bin/python bench/policies.py --archive target/replay/coupled.json --output target/replay/policies.json
.venv/bin/python bench/spatial.py --case spe1 --members 32 --output target/replay/spe1.json
.venv/bin/python bench/spatial.py --case egg --members 8 --output target/replay/egg.json
.venv/bin/python bench/spatial.py --case egg --members 32 --steps 4 --output target/replay/egg32.json
.venv/bin/python bench/spatial.py --case egg --published --members 100 --steps 2 --workers 4 --output target/replay/egg100.json
.venv/bin/python bench/norne.py --steps 2 --members 4 --fit 1 --end 2 --output target/replay/norne-cpu.json
```

The native replay checks all quantiles against the preserved reference,
using the CPython Gaussian stream from the original pilot. The earlier
reference generator in results/reference runs **from Rumbal** with arguments
`23 24 25`. The other experiments use their own seeds. Record a fresh
comparison when the input hashes or model definitions change.

Norne accepts explicit fit and end report numbers for longer histories.
The fixed observation sources are the archived Flow pressure reports.
Set the cut before the end. As in any conditional hindcast, later scheduled
rates may contain information unavailable in a prospective forecast.
Use `--devices 0` or a list of physical GPU indices on a CUDA-enabled
Norne binary. The native adapter has a separate CUDA build and an explicit
backend flag. Norne's METRIC interface does not include Rumbal equipment.

Standalone Darcy uses default CNV 1e-4, balance 1e-7 and linear tolerance
0.01. Norne uses a three-day cap with Newton-only feedback and no replay
endpoints. The coupled adapter uses CNV and balance 1e-11 and linear tolerance
1e-10 with fixed daily steps. All field inputs are local. CPU runs used macOS
arm64, one simulator thread per worker. No timing comparison or warm-up was
performed. Reports include member work, solver errors and input identities.

## Optional hardware verification

`bench/modal_gpu.py` is a separate, billable verification entrypoint. It
sends approved simulator snapshots, esflow sources, cached crate sources,
the pinned public Norne inputs and a synthetic coupled fixture. It requires
a configured Modal account and dependencies cached for offline Cargo vendoring.
Only start it with authorization for the upload and cost. From the project
root its invocation is `modal run bench/modal_gpu.py`. The workflow compiles
the locked CUDA regression binaries on a CPU worker, then executes them
and both ensemble studies on a single H100. Fresh output goes to `target/gpu.json`. The CPU and GPU function
limits are 480 and 240 seconds respectively, with no retries. The measured
run used Modal 1.7.1 and CUDA 12.8.1. The GPU does the Darcy forward solves.
The Rust smoother and gathering pressure iteration remain on host.

To rerun the header probes on a local copy with the public inputs available,
use `cargo test --release --locked --manifest-path ../darcy/Cargo.toml --lib header_matches -- --include-ignored`.

## Full Egg experiment

The [forecast protocol](egg-plan.md) fixes the split and scores. This is a CPU
study on Darcy's Cartesian FIELD path. To verify the archived rates, input
identities, event probabilities, scores and quantiles from the wheel, run the
following commands. These use the saved forecasts and need no simulator,
external inputs or network access.

```sh
.venv/bin/python bench/egg_score.py
.venv/bin/python -m unittest discover -s tests -p 'test_egg_forecast.py' -v
```

To simulate afresh, first prepare the local Egg files as described above.
The prior archive is verified by SHA-256. The builder reads a single revision
from the local Darcy Git repository into a new directory, adding one producer
rate printout at accepted reports. It leaves the Darcy working tree alone.
Use Python 3.12, Rust 1.92.0 and an unused observer build directory. Reuse the
existing binary on subsequent runs. Cache entries are keyed by the executable
and rendered input hashes. The cache supports restarting an interrupted run.
Use a new cache path for independent measurements.

```sh
.venv/bin/python bench/egg.py
.venv/bin/python bench/egg_observer.py
.venv/bin/python bench/egg_forecast.py --workers 7 --cache target/egg-cache --out target/egg-life
.venv/bin/python bench/egg_score.py --input target/egg-life --output target/egg-life
.venv/bin/python bench/egg_figure.py --input target/egg-life/curves.json.gz --output target/egg-life/forecast.svg
.venv/bin/python bench/egg_posterior.py --manifest target/egg-life/frozen.json --models target/egg-cache/posterior-logkx.f64le.gz
```

The optional precomputation `bench/egg_runs.py` fills the same cache with the
reference history and the 100 prior runs. The main command performs those
runs if absent. The full standard model is simulated only after saving both
forecast ensembles. The script refuses differences in the historical prefix.
The reference and prior use the same Darcy physics as the posterior.

For an independent report check, supply a stock release executable built
from the listed Darcy revision to
`.venv/bin/python bench/egg_verify.py --stock ../darcy/target/release/darcy --input target/egg-life --output target/verification.json`.
The test compares all 120 field reports and non-timing diagnostics of prior
member 1. It also checks the 480 producer samples of the observer build.
Use the same platform and toolchain for byte-level comparisons.

### Reusing posterior maps

The compressed posterior is kept locally outside Git. The file contains
100 consecutive rows of 25,200 little-endian doubles, natural log Kx in
mD with I fastest. Rebuilding a deck uses the corresponding published
vertical ratio and preserves each inactive cell. With the saved local cache,
verify all models or export a single input to a new file.

```sh
mkdir -p target
.venv/bin/python bench/egg_posterior.py
.venv/bin/python bench/egg_posterior.py --member 54 --output target/egg-54.DATA
```

The checks use both the posterior row and the final rendered deck hashes.
For a fresh fit use the paired `--models` and `--manifest` paths in the full
replay above. Intermediate states, raw simulator restart files and published
input archives are excluded from the results.

### Checking sensitivity to tighter solver tolerances

After the forecast, use the same observer build and populated cache with
`.venv/bin/python bench/egg_balance.py --workers 7 --cache target/egg-cache`.
This reconstructs the three intermediate ensembles, selects histories with
absolute normalized cumulative inventory error of at least one part per
million and reruns those with tenfold tighter CNV, material balance and
linear tolerances. It writes `target/egg-balance.json` separately. The
reference through the forecast period is never requested by this diagnostic.
