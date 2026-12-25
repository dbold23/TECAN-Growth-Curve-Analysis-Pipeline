# Multi-phase curve atlas

This atlas covers every sample well on all 11 plate runs: 717 wells and 238 strain × medium × plate conditions. Each well's shape was read from its own growth-rate trace, with no curve model assumed.

Regenerate with:

```bash
python scripts/15_phase_benchmark.py                 # synthetic benchmark -> benchmark/
python scripts/16_phase_atlas.py                     # real plates -> this folder
```

The method is in `tecan_growth/phases.py`. In short:

1. Remove spikes from the blank-subtracted OD.
2. Smooth with a Gaussian-kernel local quadratic. The bandwidth is 1 h, wider on coarse or noisy wells.
3. Take dOD/dt from the same local fit, with its standard error.
4. Call phases from that trace:
   - A **growth phase** is a peak in the rate.
   - Two peaks count as separate phases only if the rate between them drops below half the smaller peak, and each side adds at least 0.03 OD and 8 % of the total gain.
   - A **creep** is a late phase whose peak rate is under 15 % of the main phase's and that lasts at least 10 h.
   - A **decline** is a stretch of significantly negative rate that loses at least 0.03 OD and 5 % of the peak gain.

## Benchmark against curves with known phases

The detector was tuned on the committed seed-42 suite. A fresh suite generated with seed 2027 is the held-out check.

| Shape | Tuned on (seed 42) | Held out (seed 2027) |
|---|---|---|
| Two phases, second larger (`diauxic_second_larger`) | 12/12 | 12/12 |
| Two phases, second smaller (`truncation_challenge`) | 10/12 | 12/12 |
| Decline: severe, extreme, lysis, crash, dip-and-recover | 51/51 | 51/51 |
| Decline: moderate (5-20 % loss) | 7/12 | 7/12 |
| Dip-and-recover classed as such | 12/12 | 12/12 |
| Slow secondary creep | 14/15 | 14/15 |
| No-growth curves called no growth | 77/81 | 70/81 |
| Single-phase growers with any invented event | 16/390 | 15/390 |

- The current GOOD/BAD pipeline scores 0 of 12 on `diauxic_second_larger`, because the first-peak rule cannot keep the smaller, earlier plateau. Here both phases are found in every one of those curves.
- The second-phase onset comes out about 2.5 to 3 h early. That is the trough between the two rate peaks, not the true 5 % point.
- The first phase's OD gain matches the true first amplitude within 5 % (median) when the second phase is smaller, and runs 13 % low when the second is larger, because phase 1 is still rising when phase 2 starts.
- Most false events on single-phase curves come from the high-noise and noise-ladder scenarios.
- The moderate declines that are missed lose under 7 % of the peak.

## What the real plates show

**Of the 345 wells that grow, 134 (39 %) are not a single S-curve.** Wells still rising at the end of the run count as single here. Where those 134 sit:

| Treatment | Growing wells | Not single | Single |
|---|---|---|---|
| LB | 66 | 42 | 24 |
| Pesticide + LB | 160 | 69 | 91 |
| Pesticide + glucose | 48 | 12 | 36 |
| Pesticide alone | 54 | 11 | 43 |
| Water | 17 | 0 | 17 |

Rich media carry almost all the non-single shapes. Water carries none.

Shape classes over all 717 wells (`wells.csv`):

| Class | Wells | Left after removing optics- and emulsion-flagged events |
|---|---|---|
| no_growth | 372 | 372 |
| single | 188 | 258 |
| single_incomplete (still rising at the end) | 23 | 23 |
| single_decline | 45 | 22 |
| single_creep | 32 | 7 |
| multiphase | 40 | 30 |
| multiphase_decline | 4 | 1 |
| dip_recover | 13 | 4 |

### Shapes that replicate in all wells of a condition

These are the strongest candidates, from `catalog.csv` with `n_agree == n_wells`:

- **IMID8, second growth phase.** It shows in LB and in imidacloprid + LB on plate G3, 6 of 6 wells. The second phase starts at 15.75 h in both media, at about 0.35 to 0.45× the first phase's peak rate, and it adds about 45 % of the total gain.
  - The boundary sits at raw OD 0.89 to 0.97 in LB, below the range where the reader bends, so the LB call survives the conservative filter.
  - The same strain at the same time in two media points to the strain, not the pesticide.
- **LCY2 in LB (G3), second growth phase,** 3/3 wells, onset about 25 h. The boundary is at raw OD 0.98 to 1.09, so it sits on the edge of the optical caution range.
- **IMID5 on the 2018 plates.** It is multiphase in imidacloprid + LB on both run dates (2 of 3 wells each). This is the one second phase that repeats across days.
- **Malathion strains in LB and malathion + LB (G2), late creep.** MAL1, MAL5, MAL8 and MAL10 creep in 3/3 wells of LB, malathion + LB, or both, from about 15 to 26 h onward, rising slowly to raw OD 1.9 to 2.0.
  - This is the slow second phase that the figures thread fits as a second Gompertz.
  - Every one of these creeps starts above raw OD 1.56, so its size cannot be trusted. See the caveats below.
- **Declines in LB.** MAL4 and MAL8 (G2) fall 25 to 33 % of peak from about 46 h. PERM4 (G4) falls 41 % from 55 h. PERM7 (G4) dips 45 % at 53 h and then partly recovers. All 3/3 wells, all from raw OD above 1.8.
- **DIAZ8 in diazinon + glucose, decline at low OD.** 3/3 wells on 30 July and 3/3 on 8 August 2022. On 5 August the same wells lose only 6 to 16 %, below the call threshold.
  - Peak raw OD is only 0.25 to 0.28, so this decline is not an optical effect and the medium is not an emulsion.
  - It is the cleanest decline in the dataset.
- **PERM4 on permethrin alone, two phases,** 3/3 wells, second onset about 42 h. This is the permethrin grower from the low-biomass thread, but the medium is a settling emulsion and the gain is under 0.1 OD. It needs the low-biomass test, not this atlas, to count.

### Replicate agreement is weak outside those

Only 42 % of pesticide + LB conditions have all wells in the same class. The figures are 70 % for LB, and 86 to 87 % for pesticide alone and water, where most wells don't grow.

On the 2022 plates, strain and medium pairs repeated across dates got the same consensus class in 32 of 41 pairs. Most of the matches are no-growth or single.

## Caveats: what counts as biology

- **Optics.**
  - Above raw OD of about 1 the reader's response flattens, and there is no dilution calibration to correct it. Flagged `above_linear_od`: 33 of 41 late creeps, 52 of 89 later declines and 16 of 68 later growth phases.
  - A reader whose response only flattens can make a phase look smaller, shorter or flatter. It cannot create a second acceleration after a slowdown, or a fall in OD, while biomass keeps rising.
  - So second phases and declines high on the curve are real changes in turbidity, but their sizes and rates are compressed and not comparable to low-OD values.
  - A creep above OD 1.5 could be continued growth that the reader shows as a crawl. Lysis, clumping, settling of cells, or condensation on the lid would all also change turbidity. OD cannot tell these apart.
- **Emulsion settling.**
  - Pyrethroid blanks fall from about 0.45 to 0.25 OD (bifenthrin, permethrin, lambda-cyhalothrin; see `blank_drift.csv`).
  - Every phase in those media is flagged `emulsion_medium`.
  - The "single" growth that the atlas reports on bifenthrin alone (G1) is blanked growth against a settling blank. Treat it as unresolved until the low-biomass test models settling.
- **Contaminated blanks.**
  - Group 2 B1 is excluded.
  - New in this atlas: on the 2018 plate of 6 December, LB blanks **A5 and G4 grow to OD 1.04 and 1.46**, while H4 stays at 0.11. Before they were excluded, every imidacloprid + LB well on that date went strongly negative after about 9 h. They are excluded in `EXCLUDE` in `scripts/16_phase_atlas.py`. The plate QC thread has been told.
- **The 2022 and 2018 "LB" wells** are named pesticide + LB by assumption in the catalog loader. No file says whether pesticide was added.
- **Read interval.** The 2022 and 2018 plates are read every 30 min for 47.5 h, against every 15 min for 24 to 100 h in 2025. Late creeps and declines after 47 h cannot appear on the older plates.

## Files

| File | Contents |
|---|---|
| `wells.csv` | One row per well: class, conservative class, tags, flags, all shape scores. |
| `phases.csv` | One row per detected phase: kind, onset, peak-rate time, end, peak dOD/dt, specific rate, OD change, raw OD at onset, flags. |
| `catalog.csv` | One row per plate × medium × strain: replicate classes, consensus (at least two thirds of wells), conservative consensus, median traits. |
| `class_counts.csv` | Classes by treatment, before and after removing flagged events. |
| `blank_drift.csv` | Each medium's blank start, end, minimum and maximum. |
| `class_gallery.png` | The clearest example of each class: OD and dOD/dt with phases shaded. |
| `catalog_heatmap.png` | Consensus class per strain and medium on each plate. `*` marks a class that changes under the conservative filter. |
| `benchmark/`, `benchmark_seed2027/` | Synthetic benchmark per curve, by scenario, and the summary. |

**Trait names are model-free:** `phase2_onset_h`, `phase2_rate` (peak dOD/dt of the second phase, OD/h), `phase2_rate_ratio`, `later_gain_share`, `decline_onset_h`, `decline_rate` (OD/h), `decline_frac` (largest post-peak loss over total gain). They are not Gompertz parameters, and they are not meant to replace the fitted second-phase columns from the figures work.

## Cross-check with the fitted second phase

The figures work fits a second Gompertz to what is left after the first-phase window: `second_phase_yield.csv` on branch `claude/project-thread-wv2cfj`, commit e38a532. That fit is the one parametric second-phase estimate. The atlas reports model-free events only.

`scripts/17_crosscheck_second_phase.py` compares the two over the 73 conditions on the 2025 plates and writes `crosscheck_second_phase.csv`:

| Fit says | Atlas late phase in at least 2/3 of wells | Atlas says none |
|---|---|---|
| two phases | 8 | 15 |
| one phase | 6 | 31 |
| second phase still rising | 3 | 2 |
| plateau not reached | 1 | 7 |

The two agree on 39 of the 60 conditions where the fit gives a clear one- or two-phase answer. The disagreements have three causes:

- **Definition (most of the 15).** The fit counts a slow tail of the first phase as a second phase whenever a second Gompertz improves the fit. The atlas needs a new rise in growth rate after a pause, or a rise after a plateau. Examples are IMID3 in imidacloprid + LB, and PERM4 and PERM7 in permethrin + LB.
- **Declines.** MAL4 and MAL8 in LB, PERM4 in LB and LCY3 in lambda-cyhalothrin + LB decline after the peak in all wells. The fit stops at the peak, so it sees a small second phase before the fall. The atlas sees the fall.
- **The contaminated blank.** The atlas finds a late creep in 3/3 wells for MAL1, MAL4, MAL5, MAL8 and MAL10 in malathion + LB. The fit reads them as one phase, from averaged curves that still subtract Group 2 B1, which grows. Removing B1 should bring them into line.

Two conditions in G3 LB, LCY2 and IMID5, are clear second accelerations in the atlas (3/3 and 2/3 wells) but one phase in the fit. They are worth a look on the fit side.

The atlas's phase-1 end, where the rate falls below 10 % of its peak, lands a median 7 h after the fit's truncation time and barely correlates with it (r = 0.15). The two mark different things, so neither should replace the other.
