# Protocol E6: detection delay by monitoring indicator (exploratory)

Fixed on 28 November 2026, before the experiment was run. Exploratory: this analysis was not part of the protocols for E1 to E4a. Any later change to the rules below is recorded in the deviation log at the end of this file.

## Question

When reviewer expertise declines under adaptive governance (scenario D), how soon, and how reliably, does each monitoring indicator raise an alarm? Each indicator is held to the same false-alarm rate.

## Design

- Vectors: the 5,000 Latin hypercube vectors (seed 20261009), horizon 96 months, RK4, dt = 0.125.
- Arms, paired on the same vectors:
  - "decay": scenario D as in the paper;
  - "no-decay": scenario D with μ = 0.

  The arms differ only in expertise decay, so reliance, use, error prevalence and workload change in both. An indicator that moves for those reasons moves in both arms and cannot earn detections.
- Measurement: quarterly (months 0, 3, …, 96). Baseline: the month-3 measurement, the first after adoption.
- Indicators, with the direction of deterioration:
  1. **Q**, repository quality (share of correct stored items); a fall is deterioration.
  2. **e_new**, error share among newly admitted items; a rise.
  3. **catch_op**, operational catch probability of erroneous reviewed drafts, risk-weighted (h·catch_H + (1 − h)·catch_L); a fall.
  4. **flags_per_draft**, user flags per AI draft generated; a fall (fewer flags would suggest fewer errors noticed).
  5. **hit_std**, a standardised seeded-error test: deep review, review-time multiplier 1, no provenance effect, criterion at the run's own c0, so hit_std = Φ(d_deep·(E/E0)^β_E/2 − c0); a fall.
- Measurement noise (primary): each quarterly measurement of Q, e_new, catch_op and hit_std is a binomial proportion from n = 200 adjudicated items, where hit_std uses 200 seeded erroneous items. flags_per_draft is measured from all flags in the quarter (Poisson). Noise seed: 20261128. Sensitivity: n = 50 and n = 1,000, plus noiseless.
- Alarm rule: deterioration d(t) = signed change from the month-3 baseline. Alarm at the first quarter t > 3 where d(t) > θ_I.
- Threshold θ_I: set per indicator so that 10% of no-decay runs alarm at some quarter up to month 96. Sensitivity: 5% and 20%.
- Capability decline (the event to detect): the first quarter at which E/E0 < 0.90 in the decay arm ("onset"). Runs with onset by month 96 are "declined runs".

## Outcomes, per indicator

1. Share of declined runs that alarm by month 96 (sensitivity at the fixed false-alarm rate).
2. Delay from onset to alarm among declined runs that alarm (median, 25th and 75th percentiles). Negative values mean the alarm came before onset.
3. Share of declined runs that alarm within 12 months of onset.
4. Share of decay-arm runs without decline that alarm.
5. The same outcomes among declined runs with severe loss (E/E0 at month 96 < 0.75).

## Interpretation fixed in advance

- An indicator is called an **early warning** if it alarms within 12 months of onset in at least half of declined runs at the 10% false-alarm rate.
- It is called **uninformative** if its detection share among declined runs is no more than 0.10 above its alarm share among non-declined decay runs.

## Deviation log

- 28 November 2026, after the primary run (addition, not a replacement): the primary rule compares single quarterly samples of 200 items, and sampling noise then dominates the test-based indicators. A post hoc **pooled** analysis is added. Each quarter is measured as before, the alarm statistic is the trailing four-quarter mean (about 800 items a year), and the month-3 baseline uses one larger assessment of 800 items. Threshold calibration, onset and outcomes are unchanged. It is reported as exploratory, beside the primary results.

File paths and the title line were updated when the code was placed in this repository; the rules and the deviation log are unchanged.
