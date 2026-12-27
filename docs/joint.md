# Where did the production loss come from?

The [synthetic experiment](../bench/joint.py) asks whether a decline can
be assigned to geology, a completion, lift equipment, the gathering network
or a bad meter. It is a separate small FIELD case. Egg provides no observed
surface network or lift telemetry.

**Field totals identified the dominant cause and its direction in 5 of 24 tests.
Additional measurements raised this to 23 of 24.** Those counts cover eight
isolated perturbations with three independent draws of the prior and meter
noise. The same synthetic truth recurs across those draws. Treat the numbers
as a controlled diagnostic for this network.

| Single change | Field totals | Instrumented |
|---|---:|---:|
| Lower reservoir horizontal permeability | 2/3 | 3/3 |
| Higher P1 skin | 1/3 | 3/3 |
| Lower P2 completion productivity | 1/3 | 3/3 |
| Lower ESP head | 0/3 | 3/3 |
| Lower delivered lift gas | 0/3 | 3/3 |
| Higher shared pipe roughness | 0/3 | 2/3 |
| Lower choke discharge coefficient | 0/3 | 3/3 |
| Under-reading production meter | 1/3 | 3/3 |

The remaining error assigned a roughness change to allocation bias. The
three additional mixed cases shift all 12 parameters together. They count
towards forecast scores only. Even with extra sensors, the barrier change
had the wrong sign twice in the mixed cases. A good production forecast can
coexist with a poorly identified reservoir parameter.

| Physical oil forecast over days 21–44 | CRPS (m³/day) | Central 80% coverage | Mean interval width (m³/day) |
|---|---:|---:|---:|
| Prior | 3.641 | 88.9% | 22.08 |
| Field totals | 0.689 | 95.1% | 4.61 |
| Instrumented | 0.344 | 79.0% | 1.81 |

CRPS is lower for a forecast distribution that puts more probability near
the outcome. The three future reports within each case are correlated.
[Full results](../results/joint.json) include scores for water, gas and
shaft power, physical parameter quantiles and posterior latent distributions.

## Forward problem

The [optional Rust bridge](../joint/src/main.rs) links Rumbal and its pinned
Darcy library. It uses Darcy's FIELD black-oil reservoir and Rumbal's SI
multiphase network. The phase volumes passed between solvers use stock-tank
conditions. One STB equals 0.158987294928 m³ and one MSCF equals 28.316846592 m³.
The two-layer 4 × 1 grid has two producers separated by a thin resistive zone
and one water injector. A Peaceman completion supplies the connection index.
A rate target with a 4,300 psia BHP limit controls injection. Actual water
injection can be lower than the target.

P1 flows through a liquid ESP and a nonflashing choke. P2 receives external
gas lift. Both branches meet at a common manifold and discharge through a
rough pipe to a pressure-controlled separator. The dead-oil PVT tables and
pipe geometry derive from Rumbal's vertical flood and shared manifold
fixtures. There is no initial free reservoir gas. The model uses a static
network solve within each interval and a specified delivered gas rate.
It does not resolve transient slugs, a valve train or ESP gas interference.

For each pressure trial the adapter evaluates the same accepted reservoir
state with candidate producer BHPs. Rumbal solves the network on the resulting
rates and returns both pressure mismatches. Only the matched step advances
reservoir time. The bridge subtracts external lift gas before reconciling
the reservoir, integrates separator exports, and checks component transfers,
inventory, nonlinear convergence and pressure residuals before acceptance.
Across 21,849 histories or forecasts and 122,952 accepted intervals, the
largest pressure mismatch was below 0.0001 Pa. The largest cumulative
inventory residual was 1.14 × 10⁻⁶ standard m³ or less.

## Inverse problem

An 80-member standardized prior and four stochastic ES-MDA passes with
α = 4 estimate the following bounded variables jointly. Each physical value
is its centre plus the listed half-range times tanh(0.65 z).

| Variable | Centre | Half-range |
|---|---:|---:|
| Horizontal permeability multiplier outside barrier | 1 | 0.42 |
| Porosity | 0.20 | 0.045 |
| Water relative permeability interior-point multiplier | 1 | 0.45 |
| Narrow barrier permeability multiplier | 1 | 0.88 |
| P1 skin | 1.5 | 3 |
| P2 connection productivity multiplier | 1 | 0.48 |
| ESP shutoff head (m) | 140 | 65 |
| Delivered gas multiplier | 1 | 0.40 |
| Manifold trunk roughness (µm) | 80 | 70 |
| Choke discharge coefficient | 0.75 | 0.19 |
| Field meter gain | 1 | 0.08 |
| Oil allocation transfer factor | 0 | 0.10 |

The barrier represents a fault through effective cell permeability. The
two water relative permeability ordinates move together. Meter gain scales
reported production only. Allocation moves a fraction of the smaller oil
share between the producers, conserving total oil. Only one share is
assimilated. Independent Gaussian reading noise is separate from these two
systematic effects.

The models see field oil and water on days 1, 4, 8, 13 and 20. The instrumented
design adds P1 oil share, achieved injection, two reservoir pressures, both
BHPs, WH1 and manifold pressures, ESP power and separator gas. Both designs
share prior draws, field noise and perturbations. Future separator pressure,
injection, pump speed, choke opening and lift gas change together. Each
posterior must reproduce its day-20 prefix exactly on rerun before scoring
physical rates at days 26, 34 and 44.

A single-cause truth shifts one standardized coordinate by ±1.5. The diagnosis
is the coordinate with largest absolute posterior mean shift from the centered
prior. Success requires the correct coordinate and sign. This is a forced
ranking under known model physics and a fixed list of possible causes. The
design lacks a no-fault class and cannot establish real-world diagnostic accuracy.

## Reproduce locally

Use the [pinned siblings](reproduce.md#local-inputs). The optional bridge
uses Rumbal's vendored Darcy at its own pinned revision. The base esflow
library and Python wheel build independently of both simulators.

```sh
.venv/bin/python -m pip install '.[calibration]'
(cd ../rumbal && python3.12 native/verify_pin.py)
cargo test --locked --manifest-path joint/Cargo.toml
cargo build --release --locked --manifest-path joint/Cargo.toml
.venv/bin/python -m unittest discover -s tests
.venv/bin/python bench/joint.py --out target/joint.json
```

The study uses Python 3.12, NumPy 2.2.6, Rust 1.92.0 and five local CPU
workers. It needs no GPU, field data or credentials. The JSON input specifies
one fluid and one network per interval. The current bridge assumes exactly
P1, P2 and IW with the named pump and choke and this grid's probe locations.
