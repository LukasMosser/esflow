# Model and inference contract

## Update

[Emerick and Reynolds (2013)](https://doi.org/10.1016/j.cageo.2012.03.011)
describe multiple assimilation with inflated measurement errors. Here X and Y
are member-major matrices, respectively N × P parameters and N × M predictions.
Let Xc and Yc denote column-centered anomalies. R is the covariance of the
observations, L its lower Cholesky factor, and Z independent standard normal
draws with fresh values each pass. For member i the parameter increment is

```text
Cxy = Xcᵀ Yc / (N−1)
Cyy = Ycᵀ Yc / (N−1)
Δxᵢ = (ρ ⊙ Cxy) (Cyy + αR)⁻¹ (d − yᵢ + √α L zᵢ)
```

For independent errors supply `sigma`, the positive standard deviations in
the observations' own units. For correlated errors supply `covariance` in
squared or cross units. A shared allocation model or sensor bias may induce
correlated errors. Never count an allocation derived from a field meter as an
independent observation of that same field total. An additive model-error
covariance may be included in R if the independence and error assumptions are
justified. Explicit bias parameters belong in the forward model.

A schedule satisfies `sum(1 / alpha) = 1`. Four uniform passes use four
inflations of 4. Python's optional `adaptive=True` is a simple heuristic for
independent errors. It spends at most the remaining likelihood fraction and
at most the reciprocal of the current RMS standardized residual on an early
pass. It spends the remainder at the last allowed pass. This may give a large
last step. Use a fixed schedule for comparisons. Rust `assimilate` takes a fixed
schedule and seeded normal generator. Python uses `random.Random` for replay
compatibility. For exact cross-language agreement supply the same unscaled
draws directly to `update` in both languages.

Write A = Yc L⁻ᵀ and β = α(N−1). Each residual is whitened. For M ≤ N the
kernel factors AᵀA + βI. Otherwise it factors AAᵀ + βI and forms one vector
of ensemble weights per target member. In the localized dual case the
Woodbury residual reconstructs the observation weights. No explicit inverses
or P × P matrices are formed. Full R still requires M × M storage and a dense
Cholesky factorization. Highly ill-conditioned problems may lose accuracy.
Failures reject the call. The implementation does not add undisclosed jitter.

## Localization and priors

`localization` has shape P × M and entries in [0,1]. It tapers the raw
cross-covariance before whitening, leaving Cyy unchanged. A zero row freezes a
parameter. With correlated predictions, tapering one entry need not eliminate
all indirect influence through the gain. The compact fifth-order
[Gaspari–Cohn function](https://doi.org/10.1002/qj.49712555417) reaches zero
at twice the input scale. The Python `geo.spatial` helper uses anisotropic
Euclidean distances. `geo.connectivity` uses weighted undirected shortest paths.
Edge costs are supplied by the modeler. A topology alone does not determine
hydraulic sensitivity.

```python
from esflow.geo import connectivity
weights = connectivity(
    ["layer", "well", "trunk"], ["gauge", "meter"],
    [("layer", "well", 1), ("well", "gauge", 0.2),
     ("well", "trunk", 1), ("trunk", "meter", 0.2)], scale=1.0)
```

`gaussian_grid((nx,ny,nz), ranges, seed)` generates an I-fastest standard
Gaussian field by three stationary autoregressive passes. Its covariance is
exp(−Σ |Δi|/rangeᵢ). Log permeability and log completion factors preserve positivity.
`geo.bounded` maps a latent variable to a finite interval using a logistic transform.
For discontinuous facies, smoothing log permeability can blur channels. Supply
a geological decoder in the callback if preservation is required. Parameter
chunking in Python limits the size of individual Rust calls and reuses the
same noise and predictions. It refactors the small system per chunk and still
retains the ensemble in memory.

## Predictions and decisions

`assimilate` returns updated models, their predictions, actual inflations and
pre-update mean squared standardized errors for diagonal R. Python `score`
reports the empirical 10th, 50th and 90th percentiles, interval coverage of a
specified truth and the continuous ranked probability score in the target's
units. Smaller CRPS is better. These are non-exceedance quantiles of model
outputs, with no added future meter noise.

`Runner.map` preserves member order across isolated subprocesses, bounds CPU
workers, and allocates one concurrent worker per explicit GPU index using
CUDA_VISIBLE_DEVICES. The CPU handles assimilation. CUDA is used by the
selected simulator. Failed members invalidate the batch. There is no CPU
fallback, silent resampling or continuation from a rejected simulation.

`optimize` evaluates every candidate on every posterior member using common
controls. Use positive scenario weights or the equal-weight default. The score
is (1−a) times expected NPV plus a times the probability-weighted mean of the
worst tail mass, splitting the boundary atom. A violation is counted once per
member if any limit fails at any forecast step. A candidate must meet the
chosen maximum violation probability. Ties select the first feasible optimum.
An empty feasible set returns a null index. Missing evaluations abort the search.
`economics` values end-of-interval increments of cumulative standard volumes
and discounts continuously from the specified forecast boundary. The example
prices are hypothetical and no field operating recommendation is implied.
