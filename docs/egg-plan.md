# Egg forecast protocol

This is a synthetic same-simulator experiment. Use Darcy's CPU FIELD solver on
the standard Egg permeability map for the reference, reserving the 100 other
published v2 maps for the prior. Use the published fixed schedule and complete
all twelve wells through layers 1–7. Do not use future production observations
to tune the method. Use the same independent, adaptive forward stepping for all
runs and include every member in the score.

## Split and observation model

Report every 30 days from 30 through 3,600. Match through day 360. At days 90,
180, 270 and 360, observe each producer's oil and water rates with independent
Gaussian standard deviations of 60 and 35 STB/day. Observe each of the eight
injector bottom-hole pressures at day 360 with a 10 psi standard deviation.
Use seed 903 for one set of synthetic measurement errors and seed 304 for
fresh ES-MDA perturbations. Keep the Gaussian readings even near zero. Do
not count field sums, water cuts, fixed production BHPs or injection targets
as extra observations. All 40 measurements have equal weight in the reported
standardized mean square. Report RMS for both the ensemble mean and all members.

## Estimator and blinding

Use four equal ES-MDA inflations of 4. Update active log Kx within the pooled
prior log permeability range, keep Ky equal to Kx and retain each member's
Kz/Kx ratio. Use one local analysis per column for all active layers. For a
well at horizontal grid distance d, give its observations Gaspari–Cohn weight
w with scale 16 cells and support 32 cells. Omit zero weights. Divide the
observation standard deviation by √w and reuse standardized draws at all
columns. Record each bound hit. Inactive inputs stay fixed.

Simulate the prior through day 3,600 to obtain the baseline. The analysis
receives only historical predictions. Simulate the three intermediate
ensembles only through day 360. Run the final ensemble from initial
conditions through day 3,600. Write the parameter fingerprint, data, both
forecast ensembles and a manifest before requesting the reference through
day 3,600. Require a matching reference prefix. The full reference is
accessible only to the scoring step on a fresh run.

## Prespecified checks

- Compare empirical CRPS on 108 strictly future dates for field oil and
  water rates and the four producer rates and water cuts. Report mean CRPS,
  median RMSE, central 80% pointwise coverage and mean interval width.
  Average wells and dates equally when pooling like quantities.
- Compute incremental produced oil and water as each trajectory's simulator
  total at day 3,600 less its own day 360 total. Report empirical 10th,
  50th and 90th percentiles and CRPS. Keep total-life quantities separate.
- Define breakthrough as the first monthly report with water cut at least
  1%. Also record first 50% water cut. Retain crossings during history as
  diagnostics. Exclude a well from the future-event average if the reference
  already reached that threshold by the cutoff. Report the mean Brier score
  of the cumulative crossing probability over all 108 future reports. Keep
  every member, including those predicting an early event or no event by
  day 3,600. Treat the latter as right censored.
- Require 18,553 active cells, valid dates, finite samples, zero gas, positive
  producer liquids, and reconciliation of the four wells with field oil
  and water within 1e-7 STB/day. Keep default solver limits of 1e-4 CNV,
  1e-7 material balance and 0.01 linear tolerance. Fail on a missing member.

The metrics describe a single reference under known controls. Success on the
history and narrower intervals alone do not establish forecast skill.
