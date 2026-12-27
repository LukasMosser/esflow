# Egg forecast through day 3,600

**The history match improved the field forecast. Individual wells still
showed substantial timing and uncertainty errors.** Over the 108 withheld
reports, field oil CRPS fell by 44.7%. The mean Brier score for the three
unseen breakthroughs fell by 38.0%. The posterior predicted PROD3's
breakthrough 120 days early at the median.

![Field oil production and individual water cuts with pointwise 80% prior and posterior intervals](forecast.svg)

## Forecast performance

CRPS evaluates the forecast distribution in the target units. Lower is
better. Coverage is the fraction of withheld observations between the
ensemble's 10th and 90th percentiles. The field rows cover 108 reports.
The pooled rows give equal weight to each of 432 producer reports.

| Forecast | Prior CRPS | Posterior CRPS | Prior coverage | Posterior coverage |
|---|---:|---:|---:|---:|
| Field oil, STB/day | 27.60 | 15.27 | 88.9% | 90.7% |
| Field water, STB/day | 27.61 | 15.27 | 88.9% | 90.7% |
| Producer oil, STB/day | 40.04 | 10.26 | 76.2% | 63.4% |
| Producer water, STB/day | 270.27 | 37.54 | 50.7% | 77.1% |
| Producer water cut, percentage points | 2.08 | 1.07 | 74.8% | 60.2% |

Median field oil RMSE fell from 79.81 to 43.42 STB/day. The mean width of
the producer oil intervals shrank from 122.14 to 53.07 STB/day. For PROD1
and PROD3 those intervals covered only 20.4% and 33.3% of withheld reports.
PROD3 oil median RMSE increased from 45.21 to 63.15 STB/day. For PROD2 water
the posterior interval covered only 10.2% of reports. The field total hides
errors in allocation across wells. Forecast intervals need testing on
independent truths before use for operating risk.

### Volumes produced after day 360

Each member's own day 360 cumulative production is subtracted from its
day 3,600 total before computing quantiles. Oil and water are in STB.

| Variable | Reference | Prior median | Posterior 10th | Posterior median | Posterior 90th |
|---|---:|---:|---:|---:|---:|
| Oil | 1,762,441 | 1,736,185 | 1,701,331 | 1,745,082 | 1,777,769 |
| Water | 11,198,718 | 11,224,999 | 11,183,383 | 11,216,075 | 11,259,811 |

The median future oil volume was 0.98% below the reference. Its CRPS
improved by 35.4%, from 16,838 to 10,870 STB. Full-life oil production,
which includes fitted history, was 3,122,943 STB in the reference and
3,121,875 STB at the posterior median. The incremental comparison isolates
the forecast error.

### Breakthrough at 1% water cut

Dates are simulation days on a 30-day reporting grid. Percentiles use the
first report at which the empirical crossing CDF reaches the requested
probability. The Brier score averages squared errors in the probability of
having crossed by each forecast date. It includes members predicting an
event before day 360. Scores are small because most of the 108 dates follow
the event. The timing errors below provide additional context.

| Producer | Reference | Prior median | Posterior median | Posterior 10th–90th | Prior Brier | Posterior Brier |
|---|---:|---:|---:|---:|---:|---:|
| PROD1 | 390 | 390 | 420 | 360–480 | 0.00215 | 0.00375 |
| PROD3 | 570 | 390 | 450 | 360–570 | 0.03431 | 0.02044 |
| PROD4 | 510 | 450 | 510 | 390–600 | 0.01125 | 0.00541 |

PROD2 crossed on day 180 during history and was excluded from the aggregate.
The mean score fell from 0.01590 to 0.00987. PROD1 worsened, and the median
forecasts reversed the order of PROD3 and PROD4. All four producers reached
50% water cut after the cutoff. Their mean Brier score at that threshold
fell from 0.01901 to 0.00630. No crossing was censored at day 3,600.

### History and numerical diagnostics

The RMS standardized residual of the ensemble mean progressed from 4.95
to 1.37, 1.19, 1.08 and 1.03. The corresponding RMS over all members fell
from 6.40 to 1.37. Of 7,421,200 active parameter updates, 14,018 (0.19%)
reached the pooled prior permeability bounds of 1.7 and 7,000 mD.

The study used 502 simulations, comprising 100 prior forecasts, three
batches of 100 intermediate histories, 100 posterior forecasts and two
reference runs. There were 27,732 reports, 33,663 accepted steps and 113
retries. No member was discarded. Across the 201 full runs, the largest
discrepancy between a field rate and the sum of its producer rates was
5.10e-11 STB/day or less. The independent verification and sensitivity
runs below are excluded from the study counts.

## What was fitted

Use the [prespecified protocol](../../docs/egg-plan.md) and
[reproduction commands](../../docs/reproduce.md#full-egg-experiment).
The [Delft Egg benchmark](https://doi.org/10.1002/gdj3.21) is synthetic.
The prior uses all 100 published v2 maps from the [Delft dataset](https://doi.org/10.4121/uuid:916c86cd-3558-4672-829a-105c62985ab2)
distributed through [SINTEF MRST](https://github.com/SINTEF-AppliedCompSci/MRST/blob/fa4ff98c78a217d527ae0ec08ecd90c56f66809b/core/utils/dataset_manager/datasets/dataset_egg.m).
All 101 horizontal permeability fields are distinct on the 18,553 active
cells. The standard field is reserved for generating observations and
scoring. The converted FIELD deck restores the original completions across
layers 1–7. Eight injectors and four producers follow the fixed schedule.

The observations comprise 32 quarterly oil and water rates and eight injector
pressures at day 360. A single noise draw per measurement is shared by all
members. ES-MDA updates active log permeability locally for each of 2,715
grid columns. Holding the vertical ratios fixed and bounding permeability
does not preserve channel connectivity. The updated maps are continuous
estimates of permeability.

The reference history was first stopped at day 360. The 100 prior and
100 posterior trajectories were saved with [the frozen manifest](frozen.json)
before the full reference run. Its first twelve reports matched the short
reference exactly. Each member has its own independent trajectory beginning
at day zero. Future measurements never enter the update. The same-model
reference and known future controls make this a test of geological uncertainty
under idealized assumptions. These 108 dates are correlated observations of
one field, so coverage is descriptive.

## Reproducibility and solver checks

The run used seven CPU workers, one AMG thread per process, Rust 1.92.0
and Python 3.12 on macOS arm64. No GPU or cloud workers were used. Darcy
revision `8eca0c657d23b6710d3a7f57822a9e11553df1e1` ran with default
solver limits and independent adaptive timesteps to 30-day reports. The
only simulator edit in the isolated benchmark build prints each producer's
accepted oil, water and gas rates. The builder now wraps that print over
multiple lines. The [stock and reformatted builds](verification.json) both
matched the archived run for prior member 1 on every field CSV byte and
all non-timing counters. The reformatted build also reproduced all 480
producer samples.

The [sensitivity check](balance.json) covers an intermediate case exceeding
the 1 ppm cumulative inventory screen in Darcy's earlier Egg regression.
Member 32 after update 3 had a relative water inventory error of 1.048 ppm.
Tenfold tighter solver tolerances reduced it to 0.00108 ppm. The largest
change across the fitted readings was 0.0282 assumed standard deviations.
The original run remains in the analysis. This checks a single simulation
and does not measure propagation through the smoother.

The two gzip archives contain the field CSVs, well reports, deck hashes and
solver statistics in member order. The [full reference](truth.json) links
to the manifest by SHA-256. [Scores](scores.json) and the compressed curves
can be regenerated offline with `bench/egg_score.py`. The archived
[early pressure experiment](../egg100.json) remains separate. The
[posterior reader](../../bench/egg_posterior.py) verifies and reconstructs
each member from the local log permeability cache.
