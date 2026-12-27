# esflow

ES-MDA history matching in Rust with a Python interface to forward models. The
Rust library uses only the standard library. Python calls the same update via
PyO3. The optional joint experiment links Rumbal and its vendored Darcy
in a separate executable. The core and wheel build independently.

## Start locally

Use Rust 1.92.0 and Python 3.12 for the recorded experiments. From this directory,
build the locked extension and run the offline tests.

```sh
cargo test --locked --all-targets
cargo test --locked --doc
python3.12 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python bench/linear.py --output target/linear.json
```

The Python wheel uses the CPython 3.10+ stable ABI. A local Apple Silicon wheel
can be installed offline with `.venv/bin/python -m pip install --no-index dist/*.whl`.
The base Python interface needs no runtime dependencies. The optional
`calibration` extra adds NumPy for the new studies. Use
`cargo doc --locked --no-deps --open` for the Rust API.

## Blind forecasts and joint history matching

- [Egg 80/20 benchmark](results/egg-split/README.md) compares direct log
  permeability, PCA and nonlinear Gaussian latent updates on an 80/20 split of
  published realizations. [Interim results](docs/egg-split.md) cover six
  complete test cases. The [local Metal runner](docs/egg-split.md#local-metal-continuation)
  can continue a cached H100 study on Apple silicon.
- [Coupled diagnosis](docs/joint.md) matches reservoir, well, lift, pipe and
  metering uncertainty in one 12-parameter inversion. Extra instrumentation
  identified the cause and direction in 23 of 24 controlled synthetic tests.

## Full Egg waterflood

[Inspect the 3,600-day experiment](results/egg-life/README.md) or run
`.venv/bin/python bench/egg_score.py` to verify the forecasts offline. All
100 published permeability realizations are fitted to 40 synthetic readings
through day 360. The last 108 reports test the distributions of field oil,
producer water cut, breakthrough times and incremental volumes. The
[study protocol](docs/egg-plan.md) and [reproduction guide](docs/reproduce.md#full-egg-experiment)
describe the split, local ES-MDA update and data files.

## Estimate a parameter and forecast a new operating condition

```python
from random import Random
from esflow import assimilate, score

rng = Random(17)
prior = [[rng.gauss(5, 1)] for _ in range(256)]
fit = assimilate(prior, lambda batch: [[2 * x] for x, in batch],
                 data=[12.0], sigma=[0.5], steps=4, seed=2026)
future = [3 * x for x, in fit["models"]]
print(score(future, truth=18.0))
```

`forward` gets every member once per pass, then once for posterior predictions.
Rebuild each history from its initial state and return only observations used
for fitting. Evaluate held-out dates and prospective controls separately on the
resulting models. For a coupled example see [the two-well experiment](bench/coupled.py).

| Phase | Implementation | Recorded check |
|---|---|---|
| 1. Inference | [Rust update](src/analysis.rs), [Python binding](bindings/src/lib.rs), [driver](python/esflow/__init__.py) | [200 linear Gaussian trials](results/linear.json) |
| 2. Simulation | [Rumbal JSON paths](python/esflow/models.py), [native FIELD coupling](bench/coupled.py) | [Gas and ESP examples](results/standalone.json), [three-seed pilot replay](results/coupled.json) |
| 3. Geology | [Grid priors](src/spatial.rs), [distance and network taper](python/esflow/geo.py) | [SPE1](results/spe1.json), [Full Egg forecasts](results/egg-life/README.md) |
| 4. Field scale | [Device scheduler](python/esflow/runner.py), [Norne METRIC driver](bench/norne.py) | [CPU](results/norne-cpu.json), [H100](results/gpu.json) |
| 5. Decisions | [Discounted economics and search](python/esflow/optimize.py), [weighted risk](src/decision.rs) | [Six schedules under three handling limits](results/policies.json) |
| 6. Geological representations | [Bounded log K and residual-preserving decoders](python/esflow/calibration.py) | [Geological checks](results/egg-split/generator.json) |
| 7. Forecast calibration | [Localized GPU smoother](bench/egg_split.py), [discrepancy model and scores](python/esflow/evaluation.py) | [Interim paired scores](results/egg-split/scores.json) |
| 8. Coupled diagnosis | [Rust bridge](joint/src/main.rs), [joint inversion](bench/joint.py) | [Instrumentation study](results/joint.json) |

Read the [results and limitations](results/README.md), [method and API](docs/method.md)
and [reproduction guide](docs/reproduce.md). The hardware archive includes
two host probe failures due to missing headers in the first upload. The two
GPU experiments completed and the host probes were separately rerun locally.

## Boundaries

The software is experimental. Forecasts are conditional on the prior, error model,
physics and schedule. Realization spread alone cannot establish calibrated field
probabilities. Distinguish between a simulated rate, a binding set point and an
independent meter. Use trusted local inputs only. Deck includes can open other
files. Do not publish restricted decks, raw restarts or credentials.
