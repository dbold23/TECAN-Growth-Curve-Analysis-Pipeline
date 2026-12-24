# Simulation-trained curve inference (proposal 7)

One network reads a raw OD curve and returns, in one pass:

- a **posterior over A, mu and lambda**: a mixture of eight full-covariance
  Gaussians in log space, so it can be skewed, correlated or have two peaks;
- **P(GOOD)** for the pipeline's binary call;
- a **failure family**: `good`, `no_growth`, `too_noisy`, `contamination` or
  `plate_context`, plus the closest of the simulator's 64 scenarios;
- an **out-of-distribution flag**: the curve's embedding is further from the
  training curves of its assigned family than 99 % of validation curves.

This is neural posterior estimation, a form of simulation-based inference
(Papamakarios & Murray 2016; Cranmer, Brehmer & Louppe 2020). The network is
trained only on curves from `synthetic_data/`, never on lab data.

> **The network learns the simulator, not the lab.** Every guarantee below is
> a guarantee about curves the simulator can produce. A real fault the
> simulator never makes, such as a settling pyrethroid emulsion, gets an
> answer that can be confident and wrong. The only real labels in the
> repository are one person's February 2026 audit of the pipeline's own calls
> (85 usable curves). The 631-curve audit set is on no branch. Nothing here
> shows that the model generalises to the lab, and the real-well results
> below are evidence that in places it does not.

## Results

Numbers come from `results/curve_inference/report.json`, written by
`make inference-eval`. Figures are in the same folder.

### Inside the simulator: 42,000 held-out curves

The test split uses seeds 300000 and up, the training split 100000 and up,
and the published benchmark seed 42, so no curve is shared.
37,632 test curves have a growth phase (truth A >= 0.005 OD) and are scored
for parameters.

| Check | Result |
|---|---|
| Marginal 90 % interval coverage, A / mu / lambda | 0.902 / 0.899 / 0.900 |
| Joint 90 % region coverage | 0.891 |
| Joint 50 % / 95 % region coverage | 0.524 / 0.940 |
| Rank histogram (SBC), worst bin vs. uniform, A / mu / lambda | 0.95-1.07 / 0.93-1.06 / 0.81-1.12 |
| Median relative error of the posterior median, A / mu / lambda | 0.7 % / 0.6 % / 0.8 % |
| GOOD/BAD accuracy (balanced) | 97.3 % (96.0 %) |
| P(GOOD) expected calibration error, Brier score | 0.003, 0.019 |
| Failure family accuracy | 97.3 % |
| Out-of-distribution flag rate | 0.9 % (1 % by construction) |

![calibration](../results/curve_inference/calibration.png)

On average the posterior is calibrated. With 37,632 curves the rank test can
detect small departures, and it does: all three chi-square p-values are below
0.01, and lambda's histogram has too few ranks at the top end, so the upper
tail of the lambda posterior is a little too heavy. The departures are a few
percent per bin.

Calibration averaged over the prior can hide a scenario where the posterior is
badly wrong, so coverage is also reported per scenario
(`per_scenario_coverage.png`). On 12 of the 64 scenarios the joint 90 % region
covers only 75-85 %. The posterior is overconfident there. The worst are
`replicate_dropout` (0.75), `edge_well_evaporation` (0.81), and
`pesticide_only`, `death_phase_moderate`, `richards_asymmetric` and
`noise_ladder_1` (0.83 each). Treat interval widths on curves that look like
these as optimistic.

"Calibrated" here means calibrated against the simulator's mixture of
scenarios, with every scenario drawn equally often. It is not a statement about
how often real curves of each kind occur.

### The published seed-42 benchmark (`synthetic_data/benchmark/v2`)

The same 1,139 curves the pipeline was scored on are regenerated, and checked
row by row against `per_curve.csv`.

| | This model | Pipeline (first-peak) |
|---|---|---|
| Accuracy, headline 960 curves | 97.7 % | 87.6 % |
| Accuracy, all 1,139 | 96.8 % | 81.9 % |
| 95 % interval contains true A / mu / lambda | 94 % / 95 % / 95 % | 18 % / 31 % / 20 % |
| Median relative error, A / mu / lambda | 0.8 % / 0.8 % / 0.9 % | 4.5 % / 2.6 % / 5.5 % |

The pipeline's interval is its fit ± 1.96 standard errors, on the 837-909
curves it fitted. Judged by the median |error / SE| over every fitted
benchmark curve, its standard errors are about 10 times too small for A and
lambda, and 5 times too small for mu.

**This comparison flatters the model.** The model was trained on the same
simulator with different seeds, so the benchmark is in distribution for it.
The pipeline's rules were not fitted to the simulator in the same way. The
model also scores 97 % and 100 % on `contaminated_blank` and
`replicate_outlier_high`, which a single averaged curve should not reveal. The
likely explanation is that it found a signature the simulator leaves on the
averaged curve, and that signature need not exist on a real plate. Read it as
proof that the network can learn the simulator, not that it catches
contaminated blanks.

### Real 2025 plates: Groups 1-4, 92 curves

The 92 blank-subtracted condition curves are in `data/raw/Group*/*_DATA/`.
Labels come from `results/tables/validation_audit.csv`, where one person checked
the pipeline's February 2026 call on each curve: 84 correct, 1 wrong, 7 unsure.
The 85 curves with a definite answer are used. That audit is not blind: the
auditor saw the pipeline's call. Per-curve output is in
`results/curve_inference/real_2025_predictions.csv`.

| | Agreement with the human label (85 curves) |
|---|---|
| This model | 86 % (12 disagreements) |
| Current pipeline (September 2026 rebuild) | 86 % (12 disagreements); 89 % on the 63 curves outside Group 2, where this model gets 87 % |
| February 2026 pipeline, the version audited | 99 % (84 of 85, close to agreement by construction) |
| Out-of-distribution flag rate | 40 % of the 92 curves, against 1 % of simulated curves |

**All 12 of the model's disagreements go the same way.** Each is a low-OD rise
that the human called GOOD and the model calls BAD. They peak at 0.03-0.27 OD,
and 11 of the 12 are water or pesticide-alone wells. The simulator labels any
rise under 0.15 OD as BAD (`minimal_growth`, `pesticide_only`, and the oracle
label rule), and the network copied that rule. Whether these wells show growth
on the pesticide is proposal 1's question. This model cannot answer it, because
the answer is fixed by a labelling rule in the simulator.

Other things the real wells show:

- The Group 1 water and pesticide-alone wells are exactly 0.000 OD for 24 h,
  because blanking clipped them at zero. The simulator has an all-zero
  scenario, but only for 100 h runs. The model returns a posterior median of
  A ≈ 0.20 OD for these zero curves, which is nonsense. P(GOOD) is still near
  0, and every one of them is flagged out of distribution. The parameters only
  mean something when the model says GOOD.
- Group 4, the pyrethroid plate, has a 65 % out-of-distribution rate, and
  Group 1 has 62 %. Group 2 has 17 % and Group 3 has 21 %. The flag is a
  heuristic distance, not a guarantee, but it puts the emulsion plates furthest
  from anything the simulator makes.
- Group 2 is blanked against well B1, which is contaminated, so its 22
  labelled curves are reported separately in `report.json`. Agreement there is
  82 % for this model and 77 % for the current pipeline.
- For curves both methods call GOOD, the model's mu is a median 7 % higher
  than the pipeline's Gompertz fit, and its A is 2 % lower. The two measure
  slightly different things: the model estimates the maximum slope of the
  curve, and the pipeline fits a Gompertz curve to a truncated window.

### Held-out scenarios: what an unseen fault looks like

This test makes the warning above concrete. A second model
(`curvenet_heldout.pt`) is trained with five scenarios left out entirely, then
scored on them. The five stand in for "a real fault the simulator does not
make".

| Held-out scenario | GOOD/BAD accuracy | Mean confidence | Joint 90 % coverage | Flagged out of distribution |
|---|---|---|---|---|
| `contamination_offset` (BAD) | **8.5 %** | 94 % | 0.73 | 0.3 % |
| `sudden_crash` (GOOD) | 100 % | 100 % | 0.30 | 0.2 % |
| `dip_and_recover` (GOOD) | 100 % | 100 % | 0.23 | 0 % |
| `diauxic_second_larger` (GOOD) | 100 % | 99 % | 0.00 | 59 % |
| `evaporation_drift` (BAD) | 100 % | 100 % | 0.07 | 30 % |
| all five | 85 % | | 0.27 | 20 % |
| the 59 scenarios it saw | 97.5 % | | 0.89 | 0.9 % |

On unseen faults, the joint 90 % credible region holds the truth 27 % of the
time instead of 90 %. A contaminated well with an offset is called GOOD 91 %
of the time, at 94 % average confidence. The out-of-distribution flag almost
never fires on it, or on the two late-decline shapes, whose posteriors are
also badly overconfident. The flag catches some of the unseen shapes and
misses the rest. It does not make the model safe on faults the simulator
lacks.

## What this does and does not license

- **It does** show that one network can replace truncation rules, a Gompertz
  fit and a classifier on simulated curves. On the simulated benchmark it is
  more accurate, and its intervals are honest where the pipeline's are 5-10
  times too narrow.
- **It does not** show anything about accuracy on real curves. The real-well
  agreement equals the current pipeline's, and the errors come from a
  simulator labelling rule. The held-out test shows what to expect from a fault
  the simulator lacks: confident answers, wrong intervals, and often no flag.
- **Before any paper claim**, it needs real labels: blind human labels on a
  few hundred real curves, the lost 631-curve audit set, or wells with a known
  answer, such as dilution series and spiked blanks. It also needs a simulator
  that produces the faults seen on these plates: emulsion settling,
  zero-clipped blanking and the Group 2 blank.
- **Novelty.** A literature search on 24 December 2026 found no prior
  application of simulation-based inference to plate-reader growth curves.
  The closest work is Avecilla et al. 2022 (PLOS Biology), which uses the same
  method on evolution experiments, and Holmes et al. 2025 (bioRxiv,
  "A foundation model for microbial growth dynamics"), which trains a
  variational autoencoder on about 306k real and 70k simulated curves for
  embeddings, not posteriors. This was a web search, not a systematic
  database search. Word any claim as "we found no prior application", and
  repeat the search in PubMed or Scopus first.
- Haldane Ki is not inferred. One dose per pesticide cannot identify it
  (verified November 2026).

## Using it

```python
from curve_inference.predict import CurveInference
ci = CurveInference.load()                 # models/curve_inference/curvenet.pt
out = ci.predict(time_hours, od)           # one curve
out['p_good'], out['family'], out['out_of_distribution']
out['mu_q050'], out['mu_q500'], out['mu_q950']   # 90 % interval and median
```

Read the parameters only when `p_good` is high and `out_of_distribution` is
false.

## Reproducing

```
pip install -r requirements-inference.txt --extra-index-url https://download.pytorch.org/whl/cpu
make inference-data      # 238k simulated curves, about 6 min on 4 cores
make inference-train     # about 25 min on 4 CPU cores
make inference-heldout   # the stress-test model
make inference-eval      # report.json, figures, real-well table
```

Simulated data goes to `curve_inference/data/` and is git-ignored. The trained
weights, about 1.6 MB each, are committed in `models/curve_inference/`.

## Design notes

- **Input.** OD is resampled onto one absolute grid, 0-150 h every 0.5 h, with
  a mask channel for "the run has ended". Rates stay in OD/h and lags in hours
  whatever the run length. Simulated runs last 16-150 h, real ones 24-100 h.
- **Targets.** The simulator's measured truth (`true_A`, `true_mu`,
  `true_lambda`) on the noiseless curve: amplitude, maximum slope and the
  tangent-intercept lag over the primary phase. These are not the Gompertz
  parameters the sampler requested. The parameter head is trained only on
  curves with truth A >= 0.005 OD, so its output on a flat curve is an
  extrapolation.
- **Families.** The label is per curve: scenarios that use the simulator's
  oracle rule can yield GOOD curves in a BAD scenario and the reverse. See
  `labels.py`.
- **Network.** A seven-layer 1-D CNN with masked mean and max pooling, a
  128-dimensional embedding and four heads, 384k parameters in all. AdamW
  with a one-cycle schedule for 25 epochs. The epoch with the lowest
  validation loss is kept.
- **Calibration checks.** Simulation-based calibration (Talts et al. 2018)
  and expected coverage of marginal intervals and joint highest-density
  regions (Hermans et al. 2022), overall and per scenario. Reliability and
  expected calibration error for P(GOOD).
