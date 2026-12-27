# Egg 80/20 study

The experiment compares three ES-MDA parameterizations against the same
80-member unconditioned ensemble. Its unit of comparison is one withheld
reservoir. The 20 withheld reservoirs share a prior and fixed operating
conditions. The 108 future dates within a reservoir are correlated.

## Design

Use the 100 numbered maps from the pinned [Egg release](https://doi.org/10.1002/gdj3.21).
The standard map used for the [earlier experiment](egg-plan.md) is excluded.
The test set is the sorted Python 3.12 sample of 20 indices without
replacement from 1–100 using random.Random(7607). The 80 remaining maps
form a common training ensemble in ascending ID order. Each model retains
its own vertical/horizontal permeability ratio, including the declared
COPY and MULTIPLY rules for map 54. Ky equals Kx. Inactive cells stay fixed.

The matched histories use 12 reports at 30-day intervals. The synthetic
data comprise producer oil and water at days 90, 180, 270 and 360 and eight
injector bottomhole pressures at day 360. Standard deviations are 60 and 35
STB/day and 10 psi. Errors on successive readings of the same rate channel
have AR(1) correlation 0.35. Channels have independent errors. Draws use NumPy
seeds 90300 + ID for the observations and 30400 + ID for the perturbations,
shared by all three representations. Each worker receives only the training
maps and ratios, training history, its own 40 noisy observations and software.
The input builder reads and verifies the public archive locally.
The reference trajectories are the original CPU simulations of the 100
unconditioned maps in the [prior archive](../results/egg-life/prior.json.gz).
They are synthetic production from a different backend of the same simulator.

## Geological parameterizations

All three analyses start at the **same 80 physical maps**. Cell bounds and
bases use training maps only. Analysis is local in cell space before the
projection of each update into a reduced subspace.

| Method | State and decoder |
|---|---|
| logk | Direct active log permeability, clipped to the pooled training range |
| pca | 48 leading log-permeability PCA modes with each member's unresolved residual held fixed |
| latent | Empirical normal-score transform, 48 Gaussian PCA modes and a nonlinear inverse marginal transform, retaining the member's fine-scale residual |

The latent generator uses a Gaussian copula. The training CDF uses midranks
for ties. It is a statistical generator with no neural network training.
For both reduced models the 80 × 80 Gram system defines the basis. For
a proposed state x and fixed initial state x₀ the projection is
x₀ + (x − x₀) Vᵀ V with orthonormal rows V. A projection can couple distant
cells even when the original analysis had compact support.

The [independent generation check](../bench/geology_check.py) samples 80 new
sets of standard normal mode scores and pairs them with shuffled training
residuals, seed 528. It measures high-permeability fraction above or equal
to 2,000 mD, horizontal adjacency conditional on a high cell, log K
semivariance at one horizontal grid step and mean pointwise spread. For
each generated map, it also sums the largest four-connected high-K patch
in each layer and divides by all high-K cells. It compares those draws to
training and withheld geology after the fits. This connectivity statistic
is available for the unconditional draws. The GPU worker retained only
the first four summaries and a fingerprint of each updated ensemble.
Local continuity alone cannot establish interwell connectivity.

## Analysis and calibration

With four equal ES-MDA alphas of 4, the sum of reciprocal alphas is one.
For each of 3,600 horizontal columns, use the same weights across layers.
Whiten prediction anomalies and innovations with the Cholesky factor of
the error covariance. Apply square-root Gaspari–Cohn weights to both and
add fresh standardized perturbations scaled by √α. Correlated readings
must have identical weights. A zero weight removes a reading exactly.
The local solves use float64 NumPy on CPU or batched CuPy on CUDA.
The unlocalized limit is tested against the native Rust update.

The effective rank of whitened prediction covariance C is
tr(C)² / tr(C²). With r the current rank and r₀ the initial rank,
the taper scale in grid cells is 16 (r / max(r₀, 1))^0.25 clipped to
[12, 18]. Support ends at twice the scale. For whitened mean residual b
and m = 40 observations, the normalized innovation is bᵀ(C + I)⁻¹b / m.
Post-analysis anomalies are multiplied by 1 + 0.08 times the excess of the
square root of this diagnostic over one, with the excess clipped to [0, 1].
The two controls are bounded heuristics. The three methods use the same
rule. These runs do not isolate its causal effect against fixed localization.
Monitor spread, effective rank and the held-out rank histograms together.

The main likelihood uses the specified synthetic measurement covariance.
[Model discrepancy](../python/esflow/evaluation.py) is a separate sensitivity
calculation. Use CPU minus GPU historical rates and pressures from the
80 training pairs. Estimate the mean offset and within-location sample
covariance with 20% shrinkage towards its diagonal. Add this covariance
to the measurement errors and the offset to the predictions. Compare one
log-K analysis with and without that correction using training mean plus
one measurement standard deviation as data, radius 16, α = 4 and Gaussian
draws seeded 918. This measures numerical discrepancy alone. Structural
model error in field data could be much larger.

## Forecast and numerical checks

The prior and final pass run through day 3,600 from initial conditions.
The other three passes stop at day 360. All histories are recomputed,
with no state transfer between models. Work comprises 80 full baseline
runs and 60 cases of 3 × 80 histories plus 80 full runs. Qualification
and analysis parity are tracked separately. One execution per case,
no timed repetitions and no dedicated warm-up in each worker. The two-map
pilot separately exercises the GPU code. Timings include independent adaptive
stepping to the same 30-day reports. They are not a CPU/GPU speedup test.

Use Darcy FIELD at revision 8eca0c657d23b6710d3a7f57822a9e11553df1e1
with the template and all-layer completions of the earlier full experiment.
The [isolated batch build](../bench/egg_driver.py) adds accepted per-well
reporting and a binary permeability adapter. Each member starts with a
fresh solver. Check all requested reports, 18,553 active cells, zero gas,
positive producer totals, phase sums within 10⁻⁷ STB/day, maximum CNV
10⁻⁴ and balance 10⁻⁷. Separately count cumulative relative inventory
errors at or above 1 ppm. Preserve failed or large-error cases in the audit.
Neither the Darcy nor Rumbal checkout needs modification.

The scoring code verifies case identities, inputs, predictions and historical
hashes before loading the reference trajectories for scoring. Score every
30 days from day 390 to 3,600 inclusive against noise-free CPU predictions.
Use the empirical CRPS, ensemble-mean RMSE, central 80% coverage, mean
interval width and ten rank bins with randomized tie breaking. Compute
incremental volumes by subtracting each trajectory's own day-360 total.
Score 1% and 50% water-cut first passage with a time-averaged Brier score
over wells whose reference had not crossed at day 360. Right-censored
members remain in the denominator. Report paired differences in mean CRPS
with 10,000 bootstrap resamples of whole test IDs (seed 522). These intervals
describe the one chosen split, conditional on its shared prior.

## Verification and replay

From the esflow root, install the optional dependency and check the archived
baseline, case records, work counts and paired summaries without a GPU.

```sh
.venv/bin/python -m pip install '.[calibration]'
.venv/bin/python -m unittest discover -s tests
.venv/bin/python bench/score_split.py --verify
```

Recomputing every posterior score requires the original prediction files
and [local inputs](reproduce.md#local-inputs). The local run retains those
in the ignored .data/egg-split directory. To avoid overwriting recorded
measurements, use a new output directory. For an interrupted run, add
`--interim` to evaluate only IDs with all three methods complete. The default
requires every case.

```sh
.venv/bin/python bench/score_split.py --cache .data/egg-split --out target/rescored
```

### Paid GPU replay

The following commands build and run on Modal. Run them only with an
authorized account and compute budget. Use a clean .data/egg-split
directory for a new study. Keep the existing local cache to resume. Modal supplies H100s, CUDA 12.8.1, Python 3.12,
NumPy 2.2.6 and CuPy 13.6.0. The entry points require a workspace name and check it against the authenticated
account before any remote function call. Pass the intended CLI profile and
workspace explicitly. Set PROFILE and WORKSPACE to the two names first.
Use the local usage reports to monitor the run. The submitted files exclude credentials,
restart files, test permeability arrays and future observations.

```sh
.venv/bin/python -m pip install '.[benchmark]'
export MODAL_IMAGE_BUILDER_VERSION=2025.06
.venv/bin/modal profile list
.venv/bin/modal billing summary --profile "$PROFILE"
.venv/bin/modal run --profile "$PROFILE" bench/modal_egg.py::pilot --workspace "$WORKSPACE"
.venv/bin/modal run --profile "$PROFILE" bench/modal_egg.py::prior --workspace "$WORKSPACE"
.venv/bin/modal run --profile "$PROFILE" bench/modal_egg.py::compare --workspace "$WORKSPACE" --max-new-cases 60
.venv/bin/modal billing report --profile "$PROFILE" --for today -r h
.venv/bin/python bench/score_split.py --out target/scored
```

The pilot uses a CPU build and a two-member device qualification. Four
20-member baseline tasks supply the common prior. A CPU/GPU analysis
cross-check precedes 60 single-use tasks with a 720-second limit each in the current runner.
All functions have zero configured retries. Resuming prior or compare skips
existing reports. Set --max-new-cases to the remaining count when resuming.
The full scorer requires all cases and verifies file identities.
An interrupted run may incur additional charges when resumed.

## Local Metal continuation

The optional [local runner](../bench/metal_egg.py) uses Darcy's Metal
sparse matrix product in an isolated FIELD build. The Mac CPU handles
assembly, preconditioning, double-precision residual checks and NumPy
ES-MDA updates. The runner checks the device and dispatch counts, records
precision retries and rejects missing GPU diagnostics.

[Qualification on an M1 Pro](../results/egg-metal/qualification.json)
used the source snapshot recorded in the report, one warm-up and one
timed execution per batch. Four training maps ran through day 360 and
two through day 3,600 with independent adaptive steps. In the two full
runs the largest absolute difference from the CPU archive in field rates
was 0.020 STB/day. The largest relative endpoint cumulative oil difference
was 2.30 × 10⁻⁸ or less. The full runs used 7,457 Metal products and zero
precision retries. This is a device check on the original snapshot. A new
build must qualify on the target Mac before use.

For a fresh build, use the pinned FIELD revision above and a sibling Darcy
clone containing the merged Metal commit
`8974998ce292f783f6f8cee9b67fea80a2da0022`. The builder reads six
hash-checked files from that commit. The original local experiment used
an earlier snapshot supported by the optional `--overlay` directory.
Keep its existing executable and qualification together when resuming.

```sh
.venv/bin/python bench/metal_build.py
.venv/bin/python bench/metal_egg.py qualify
```

The continuation needs the original H100 pilot, four prior batches and
any completed cases in `.data/egg-split`, plus the local Egg inputs. These
ignored caches are separate from the published study summaries. For an
existing qualified build, start with `plan`. It checks hashes and lists
missing cases without running the simulator. The following run command
processes at most one case. It never contacts Modal.

```sh
.venv/bin/python bench/metal_egg.py plan
nice -n 15 .venv/bin/python bench/metal_egg.py run --workers 4 --limit 1
.venv/bin/python bench/score_split.py --interim --metal .data/egg-metal --out target/combined
.venv/bin/python bench/score_split.py --verify --out target/combined
```

Each case has three 80-member history passes and one 80-member full
forecast pass. Interrupted passes resume from individual verified member
files in `.data/egg-metal`. Scoring uses completed cases only. The combined
report identifies mixed-device test IDs and separately summarizes complete
triplets on each backend. Omit `--interim` to require all 60 cases.
