# Egg 80/20 GPU experiment · interim

**20 of 60 posterior cases finished. Six of the twenty test reservoirs
have results for every method.** The table uses only IDs 13, 18, 37,
38, 42 and 47. ID 54 has log-K and PCA forecasts only. Its two records
count towards work and are excluded from every paired score. The remaining
40 cases are listed in [scores.json](scores.json). The study stopped for
a workspace change. The intended workspace required a payment method for
GPU access. Report these numbers as a partial result.

## Blind forecasts on the six complete cases

All methods start at the same 80 actual training realizations. They match
four dates of synthetic producer rates plus eight injector pressures in the
first 360 days. Scores cover days 390 through 3,600 and give equal weight
to each reservoir. Smaller CRPS and Brier scores are better. Coverage is
the fraction inside the central 80% ensemble interval.

| Metric | Prior | Direct log K | PCA | Gaussian latent |
|---|---:|---:|---:|---:|
| Field oil CRPS, STB/day | 28.51 | 14.78 | 15.78 | 16.13 |
| Field oil coverage | 72.5% | 87.8% | 89.4% | 87.8% |
| Producer oil CRPS, STB/day | 27.64 | 11.76 | 13.68 | 13.19 |
| Producer water CRPS, STB/day | 177.32 | 28.32 | 39.83 | 35.73 |
| Producer water cut CRPS, percentage points | 1.65 | 1.05 | 1.05 | 1.07 |
| Producer water cut coverage | 77.7% | 81.0% | 83.7% | 83.8% |
| Incremental field oil CRPS, STB | 14,315 | 9,481 | 9,095 | 9,313 |
| First 1% water cut Brier score, 10 eligible wells | 0.01093 | 0.00864 | 0.00819 | 0.00827 |

Direct log K has the lowest mean field oil CRPS here. The 95% paired
bootstrap intervals for PCA minus direct and latent minus direct include
zero. The range of outcomes across the full test set remains unknown.
Coverage can look good when the interval is too wide. For example, PCA
producer water coverage is 97.3%. Inspect [interval widths and rank
histograms](scores.json) as well as [individual cases](cases.json).

## Geological limitations

The 48 modes explain 81.1% of training log-K variance and 78.6% in the
normal-score representation. The latent posterior holds 17.2% of cells
above the high-K threshold, close to 18.3% in training. The corresponding
adjacency drops from 0.669 to 0.617. The [unconditional draw check](generator.json)
compares fresh samples against all 20 held-out geological maps. The largest
connected patch per layer accounts for about 48% of high-K cells in held-out
maps versus 16% in new draws from either reduced generator. Matching the
marginal permeability distribution leaves a major connectivity problem.
The study does not establish channel preservation.

## Audit

The [protocol](../../docs/egg-split.md) lists the controls, seeds, split,
hardware, scoring conventions and reproduction commands. The [pilot](pilot.json.gz)
ran on a Modal NVIDIA H100 80 GB. All three CPU and GPU analysis implementations
agreed within 2.5 × 10⁻¹⁴ in decoded log permeability on the preflight
comparison. Independent CPU and GPU stepping over all 80 training cases
produced a maximum 0.0225% difference in day-3,600 cumulative oil. The
[one-pass discrepancy sensitivity](model-error.json) changed active log K
by 0.00083 RMS.

The [diagnostics](diagnostics.json.gz) cover 6,480 complete simulator runs
and 259,200 reports, including the 80 baseline trajectories. They exclude
qualification and compute from interrupted tasks. Maximum absolute well
sum discrepancy was below 5.1 × 10⁻¹¹ STB/day. Two final simulations
exceeded the separate 1 ppm cumulative inventory screen. For truth 38,
latent member 60 reached 1.013 ppm oil. For truth 42, direct member 91
reached 1.037 ppm water. Both remain in the scores. No tighter-tolerance
replay was run for these cases. All runs satisfied the solver's per-step
CNV and material balance tolerances.

The local prediction archive is ignored by Git. The compressed diagnostics
include the original baseline values, predictions' SHA-256 digests and
solver counters. Run the following from the project root to verify them.

```sh
.venv/bin/python bench/score_split.py --verify
.venv/bin/python bench/score_split.py --interim --out target/interim
```
