# Well-level variance model (2022 and 2018 plates)

How much of a growth number comes from the strain, the run date, the plate
position and the single well? Code: `tecan_growth/variance.py`; run:
`python scripts/10_variance_model.py` (about 15 minutes on 4 cores; `--quick`
for a smoke run). Every number below is in `results/variance/`.

## Bottom line

* **Rich medium (2022 LB, 13 strains, 69 wells, 3 run dates).** The strain
  explains most of the variance of every model-free measure: 68% for maximum
  slope, 59% for observed gain, 63% for AUC. **Day-to-day variation could not
  be told apart from zero**. Its 95% upper bound is about the size of the
  well-to-well variation: day SD / well SD = 0.41 [0, 0.95] for max slope,
  0 [0, 0.76] for gain, 0.57 [0, 1.16] for AUC. With only three dates this is
  a bound, not a precise estimate.
* **Wells are noisy on these plates.** Well-to-well SD on the log scale is
  0.38 [0.30, 0.45] for max slope and 0.37 [0.29, 0.44] for gain (roughly 37 to
  38% CV), against 0.05 to 0.15 within one 2025 plate. Part of it is position:
  triplicates sit in rows A, D and G, and the edge rows A and H read low
  (row SD 0.23 for max slope, 0.27 for gain).
* **Glucose medium (2022 G, 22 strains, 135 wells, 5 dates).** Growth is weak
  (median gain 0.04 OD). Day-to-day is about equal to well-to-well for gain
  (ratio 1.20 [0.72, 1.79]) and AUC (1.04 [0.52, 1.59]), and three times it for
  max slope (2.99 [1.94, 4.32]).
* **Pesticide alone (2022 P).** No well grows (largest gain 0.056 OD). These
  wells only show the noise floor: SD 0.006 OD between wells and 0.006 between
  days.
* **One-plate triplicate error bars are too narrow.** Once day-to-day variance
  is included, the standard error of a strain's LB max slope is a median 3.0
  times the naive triplicate SE, and up to 13 times for strains run on one
  date.
* **Gompertz is noisier than the model-free measures.** Gompertz A has well SD
  0.51 against 0.37 for observed gain, and Gompertz lambda (lag) hit its bound
  on many LB wells, which is why it shows a 53% "day" share. Use max slope,
  gain and AUC for comparisons; Gompertz mu (an OD/h slope, not a specific
  rate) behaves like max slope.
* **2018 cannot say anything about day-to-day variation.** Two dates, and the
  6 December LB wells peak at 6.5 to 7.5 h and then fall below their starting
  OD, so that run looks like it failed rather than grew slowly. Its "day"
  shares (68 to 99% for gain, AUC and Gompertz) reflect that one run.

No operator effect is estimated: operator, year, strain set and read interval
change together. Every day-to-day number here is within Nate Walton's 2022
series.

## Numbers for planning plates (growth rate)

On the log scale of LB max slope, so SDs read as roughly CVs:

| Component | SD [95% interval] | Without the 8 wells the replicate check flags |
|---|---|---|
| Run date + strain-by-date (day-to-day) | 0.15 [0, 0.33] | 0.20 [0, 0.35] |
| Plate row | 0.23 [0, 0.45] | 0.22 [0, 0.41] |
| Well (residual) | 0.38 [0.30, 0.45] | 0.27 [0.21, 0.32] |

A triplicate mean from one new run therefore lands within a CV of about 0.30
of the strain's long-run value (day plus row and well over three wells), and
0.28 without the flagged wells. One well on a new day: about 0.47.

## Method

1. **Per-well measures** (`well_metrics`), on blank-subtracted wells that are
   not clipped at zero, using the shared catalog loader (each run date its own
   plate, nothing averaged across dates): observed gain (max of a 5-point
   running median minus starting OD), max slope (steepest 2 h least-squares
   slope), lag (tangent at the steepest point meeting the starting OD; only for
   wells gaining 0.05 OD or more), AUC above the starting OD over 0 to 47.5 h,
   and a Zwietering Gompertz with offset fitted up to the first peak plus 2 h.
   Gompertz A is the window's asymptote, so observed gain is always reported
   beside it.
2. **Model** (`CrossedREML`), per medium and measure:
   `y = mu + strain + date + strain:date + row + well`, all random, fitted by
   restricted maximum likelihood with an analytic gradient. Day-to-day is
   `date + strain:date`. LB measures that scale multiplicatively are logged;
   glucose and pesticide-alone wells stay in OD units because many sit near
   zero. Five variances and one mean, nothing more, because the earlier
   Bayesian fits in this project did not converge (R-hat 2.4 to 3.5).
3. **Intervals**: parametric bootstrap (400 refits), percentile.

## Checked on simulated data first

* **Interval coverage on the exact 2022 layouts** (`sim_coverage.csv`; 120
  simulated datasets on the LB layout, 60 on the glucose layout, three true
  mixes from "no day effect" to "day dominates"). Nominal 95% intervals cover
  the true day SD, well SD and day/well ratio 83 to 98% of the time. The row SD
  interval is the weakest at 73 to 87%. Point estimates of strain and day SD
  run up to about 20% low, as REML with few levels does.
* **The whole chain** (`sim_curves.csv`; 40 runs): Gompertz curves on the LB
  layout with known variance in log A, 30-min reads and read noise, reduced to
  per-well measures, then fitted. Recovered shares match the truth on average
  (day 0.16 against 0.16, strain 0.69 against 0.71, well 0.10 against 0.08),
  with a run-to-run SD of about 0.1 on the day share.

## Sensitivity and caveats

* Leaving out the 8 wells the existing replicate check flags
  (`flagged_wells.csv`) raises the LB day/well ratio for max slope from 0.41 to
  0.76 [0, 1.44], mostly by shrinking the well SD. The conclusion "day-to-day
  is at most comparable to well-to-well in LB" holds both ways.
* IMID1Y in LB has one near-flat well on each of the first two dates (A2) and
  is the noisiest strain. Nothing excludes it here; plate-aware QC should
  decide.
* The 2022 plates put blanks in fixed positions, and on two dates some media
  borrow another pesticide's blank (see the catalog notes). That matters for
  the weak glucose and pesticide-alone signals, not for LB.
* **Malathion near-clones.** On the 2022 plates the malathion strains grow only
  in glucose (0.02 to 0.05 OD) and not at all on malathion alone. Every
  difference among Mal1 and Mal3 to Mal8, and Mal2, is inside the day-noise
  interval (glucose gain plus or minus 0.06 OD for a strain run on one date).
  Only Mal3 and Mal7 were repeated across dates. These plates cannot separate
  near-clone differences from day-to-day noise.

## Files

| File | What |
|---|---|
| `wells.csv` | One row per sample well, all 11 plates, every measure |
| `components.csv` | SDs, shares and day/well ratio with intervals, per group, medium and measure |
| `condition_intervals.csv` | Per strain: mean, naive SE, SE with day variance, next-run interval |
| `sensitivity.csv`, `flagged_wells.csv` | The same fits without replicate-flagged wells |
| `sim_coverage.csv`, `sim_curves.csv` | The simulation checks |
| `within_plate_2025.csv` | Pooled within-plate well SD on the 2025 plates |
| `variance_fractions.png/.svg` | Shares of variance per measure (2022) |
