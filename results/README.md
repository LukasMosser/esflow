# Experiment record

All examples use synthetic measurements or simulator references. Each reference
history is excluded from the fitted rows at the forecast dates. No raw deck or
restart files are stored in this directory. [Reproduction instructions](../docs/reproduce.md)
give input revisions, solver policies and commands.

## Linear posterior

In [200 independent trials](linear.json), the latent variable and additive error
are independent standard normals. The exact posterior has mean half the
measurement and variance 0.5. With 256 members and four updates, the respective
RMSEs were 0.0564 and 0.0463. The central 80% interval covered the synthetic
truth 159 times (79.5%). This tests a scalar linear case.

## Coupled two-well replay

[Original pilot and measurements](reference/) and [fresh CPU results](coupled.json)
use the same Rumbal shared manifold, 128 realizations per seed, seeds 23–25,
and four equal passes. Each member has independent lognormal multipliers for
P1 and P2 connection factors and effective trunk diameter. Their prior medians
are 0.90, 1.15 and 1.03, with log standard deviations 0.25, 0.25 and 0.05.
The unperturbed fixture supplies truth. A single noise realization (seed 27)
uses independent standard deviations 1.5 Sm³/day for daily field oil, 1.25
Sm³/day for the P1 test, and 0.04 MPa for manifold pressure.

Match days 1–3. Shut P1 on days 4–6 and raise separator pressure from 3 to
5 MPa. Reopen it and restore 3 MPa on day 7. All 252 recorded percentiles
(three seeds × four measurement sets × seven responses × three quantiles)
matched within a maximum absolute difference of 8.53e-14 in the report units.
The regression uses both relative and absolute tolerance 1e-9.

| Cumulative observations | Mean central 80% width, day 4 oil (Sm³/day) | Mean width, day 7 trunk drop (MPa) |
|---|---:|---:|
| Prior | 17.78 | 0.544 |
| Field oil | 13.51 | 0.372 |
| Add separate P1 test | 3.17 | 0.351 |
| Add manifold pressure | 3.10 | 0.116 |

The P1 test reduces the first width by 76.6%. The pressure reading reduces
the second by 67.0%. The pressure median still overshoots truth for all
three seeds. These are Monte Carlo repeats on one history. They cannot test
coverage over different histories. The replay including schedule selection
took 5,763 simulations, 28,824 accepted steps and 232,131 coupling trials.

[Standalone Rumbal](standalone.json) uses the sample gas history and an
independent ESP shutoff-head experiment. Median gas pressure at 70 million
Sm³ withdrawn was 6.035 MPa against the ideal 6 MPa. The predicted W1
pressure at 90% pump speed was 9.109 MPa against 9.111 MPa.

## Spatial studies in FIELD units

The [3,600-day study](egg-life/README.md) uses 100 published fields, 40
synthetic measurements through day 360 and 108 withheld reports. It uses
well rates and injector pressures, four updates and column-wise localization.
The shorter baseline below is preserved for comparison.

The [60-day, 100-member study](egg100.json) uses every published permeability realization
from the [Delft Egg dataset](https://doi.org/10.4121/uuid:916c86cd-3558-4672-829a-105c62985ab2)
through the [SINTEF MRST distribution](https://github.com/SINTEF-AppliedCompSci/MRST/blob/fa4ff98c78a217d527ae0ec08ecd90c56f66809b/core/utils/dataset_manager/datasets/dataset_egg.m).
The standard model is held out. The loader checks for 101 distinct permeability
fields and identical active masks, standard permeability and schedules between
the mirror and Darcy inputs. The study restores the standard 1–7 completions.
Each member retains its Kz/Kx ratio while log Kx is updated. Member 54 specifies
its ratio with deck edits. Gaspari–Cohn localization uses scales 16, 16 and 3
cells along the grid axes. The active count was 18,553 in all 301 runs.

Three noisy block pressures (standard deviation 2 psi) at day 30 inform two
passes. Day 60 is held out. CRPS compares the entire forecast distribution
to the reference. A lower score is better.

| Day 60 target | Prior CRPS | Posterior CRPS |
|---|---:|---:|
| Block 17765 pressure, psi | 8.44 | 6.00 |
| Block 14757 pressure, psi | 11.72 | 8.36 |
| Block 16107 pressure, psi | 7.93 | 6.04 |
| Field pressure, psi | 4.78 | 4.67 |
| Field oil, STB/day | 0.01380 | 0.01386 |

The mean squared standardized pressure residual over members fell from 270.4
to 138.0. Its square root is still 11.7 assumed standard deviations. These
early observations and two updates leave a poor fit. This is a short-horizon
test of the published ensemble. It does not validate breakthrough predictions,
channel preservation or the full 3,600-day waterflood.

[Eight](egg.json) and [32](egg32.json) member exploratory studies perturb
a single FlowNet realization with correlated Gaussian log multipliers and
use the split completion layout. Their results are separate. The small
ensemble's pre-update discrepancy increased on the second pass.
[SPE1](spe1.json) uses 32 perturbed realizations with scales (4,4,1.5),
day 31 calibration and day 90 validation. The oil rate is controlled, so its
zero error carries no information about the model.

## Norne METRIC and H100

[CPU](norne-cpu.json) and [GPU](gpu.json) use four realizations and two
passes. Each realization scales permeability separately in layers 1–11
and 12–22 before directional copying. Retaining the full 44,431-cell
active grid matters because porosity changes can alter MINPV exclusions.
The observations are day 8 field pressure and D-1H BHP from Darcy's archived
OPM Flow 2024.10 run. Assigned standard deviations are 0.03 bar and 1 bar.
The forecast is conditional on historical controls. Day 25 values enter
only the scoring step.

| D-1H BHP, day 25 | Reference (bar) | Prior median | Posterior median | Prior CRPS | Posterior CRPS |
|---|---:|---:|---:|---:|---:|
| Apple Silicon CPU | 202.429 | 201.158 | 201.675 | 0.706 | 0.520 |
| H100 | 202.429 | 201.160 | 201.672 | 0.704 | 0.521 |

Water-rate CRPS worsened slightly on both backends. The simulations used
independent adaptive stepping (97 accepted CPU steps and 98 GPU steps
over 12 runs per backend). CUDA performed 589 assemblies. No time or
full-state parity claim is made. This early window did not exercise tracer
transport. Four members are insufficient to establish tail probabilities.

The separate H100 coupled smoke test replayed seed 23 with four members
on CPU and CUDA, 53 runs per backend. Maximum absolute difference across
84 percentiles was 1.28e-13. The GPU and CPU forward calculations completed.

The first Modal job exited with an error because two additional Darcy C++
host probes could not find fluid.cuh on the GPU worker. The original failure
is retained in [gpu.json](gpu.json). The worker payload now includes the CUDA
headers. All four [host probes](darcy-host-probes.txt) passed locally,
including the two normally ignored tests. The corrected remote packaging
has not been rerun.

## Posterior operating decisions

[Six candidate policies](policies.json) vary separator pressure and P1 status
during days 4–6. All run on the same 128 posterior realizations from seed
23 with all five observations. Netbacks are 400, −12 and 0.05 hypothetical
currency units per Sm³ of oil, water and gas. Cash flows after day 3 are
discounted continuously at 10% annually. Score weights are 75% expected
NPV and 25% mean NPV in the worst 10% of the ensemble. The maximum accepted
probability of exceeding the handling limit at least once is 10%.

| Oil limit (Sm³/day) | Selected pressure | P1 | Expected NPV | Lower-tail NPV | Violation frequency |
|---|---:|---|---:|---:|---:|
| 73 | 5 MPa | Open | 160,302 | 157,065 | 0/128 |
| 74 | 3 MPa | Open | 174,529 | 171,027 | 9/128 |
| 75 | 3 MPa | Open | 174,529 | 171,027 | 0/128 |

At 73 Sm³/day the 3 MPa open policy exceeds the limit in 55 members. The
discrete optimum applies only to the enumerated policies, assumed netbacks
and empirical distribution. Zero observed violations does not guarantee safety.
