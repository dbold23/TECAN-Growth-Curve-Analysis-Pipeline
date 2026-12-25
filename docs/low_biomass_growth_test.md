# Low-biomass growth test: does a strain grow with the pesticide as its only food?

Code: `tecan_growth/lowbiomass.py`, `scripts/15_low_biomass_growth_test.py`, `tests/test_lowbiomass.py`.
Outputs: `results/low_biomass/`. Built on the per-well loader in `tecan_growth/catalog.py`.

## What can be claimed

A strain called **grows** shows reproducible growth in the pesticide-alone wells,
above the noise of blank wells and above the same strain in water on the same
plate. That is all. OD measures cloudiness, not cells. There is no colony count,
no measurement of pesticide loss, and no solvent-only well, so growth on the
pesticide cannot be told apart from growth on its carrier solvent. The word
"degradation" does not follow from any row below.

## Method

Subtracting a blank does not work on these plates. Pyrethroid blanks fall from
about 0.50 to 0.25 OD as the emulsion settles, the settling amplitude differs
1.6-fold between neighbouring blank wells, and every blank sits in columns 1-3
while every sample sits in columns 4-12. A flat non-grower therefore scores
about 0.07 OD after subtraction (the first-pass figure for CISPERM1 and CYPERM2).

Each well is instead fitted on its own as a **non-increasing baseline** (free
form, pool-adjacent-violators) plus a **Gompertz growth curve**. The statistic
is `gain`, the growth component realised by the end of the run. The baseline
can only fall and the growth can only rise, so settling cannot masquerade as
growth. Using the realised value rather than the Gompertz asymptote matters:
the asymptote of a slow drift is unbounded and gave a blank null up to 0.34 OD.

The three controls, each measured:

1. **Blank null.** The same fit on the 106 uncontaminated blank wells:
   median 0.003, 95th percentile 0.023, maximum 0.041 OD. The per-well threshold is 0.041.
2. **Detection limit.** Known Gompertz growth (three shapes) added to real blank wells and re-fitted.
3. **Water control.** Every pesticide well must exceed every water well of that strain, and the median
   excess over water must itself exceed 0.041.

Blanks that rise more than 0.10 OD above their own running minimum are excluded:
five are, including the known Group 2 MALATHIONANDLB B1 (OD 2.0) and Group 1 H2O B1 and Group 2 LB A1,
plus two on the 2018 plate (G6 2018-12-06 A5 and G4).

## Detection limit

Share of spiked blank wells with `gain` above 0.041 (growth that finishes inside the run):

| Growth added (OD) | Other media | Pyrethroid emulsion, late/mid growth | Pyrethroid emulsion, early growth |
|---|---|---|---|
| 0.05 | 66-94% | 33-50% | 22% |
| 0.075 | 95-97% | 83-92% | 39% |
| 0.10 | 97-100% | 100% | 56% |
| 0.15 | 100% | 100% | 72% |

Growth that starts early on a settling emulsion is partly absorbed by the falling
baseline, so a "no growth" call on a permethrin, bifenthrin or lambda-cyhalothrin
well cannot rule out early growth below about 0.15 OD. Recovered gain is also
attenuated (about 0.09 out for 0.10 in, less for early growth): read `gain` as a
lower bound on OD, not as biomass.

## Results, 2025 plates (23 conditions with a water control)

| Strain | Pesticide | Median gain | Water | Call |
|---|---|---|---|---|
| IMID2 | imidacloprid | 0.246 | 0.151 | grows (water also grows) |
| PERM7 | permethrin | 0.154 | 0.063 | grows |
| PERM4 | permethrin | 0.119 | 0.043 | grows |
| MAL4 | malathion | 0.050 | 0.000 | grows by the rule, but marginal: 2 of 3 wells above null, noisy traces, and the fitted baseline steps down late in the run. Treat as unconfirmed |
| IMID8 | imidacloprid | 0.091 | 0.077 | equivocal, excess 0.015 is inside blank noise |
| MAL8 | malathion | 0.074 | 0.082 | equivocal, grows as much in water |
| 17 others | | below 0.04 | | no growth |

With three wells a side the best one-sided exact p-value the layout allows is 0.05
(0.10 here with ties), so p-values are reported but the call does not rest on them.
No condition is significant after Benjamini-Hochberg correction (q = 0.21); the
calls rest on the margins above, and each is one plate, one day.

## Check of the first-pass numbers in the proposal

* PERM4 / PERM7 grow on permethrin: **confirmed**, three of three wells each, and above water
  (0.12 / 0.15 against 0.04 / 0.06). The proposal's 0.25 / 0.28 was inflated by blank pairing.
* CISPERM1 / CYPERM2 score 0.07 from blank settling: **confirmed**; the new statistic gives 0.001.
* Bifenthrin and lambda-cyhalothrin gains of 0.03-0.09 are inside the artifact: **confirmed**; all are below 0.04 (BIF2 0.036).
* IMID8 and four of five malathion strains gain as much or more in water: **mostly confirmed**. IMID8 and MAL8 do;
  MAL1 and MAL10 are non-growers in both. MAL4 is the exception (0.050 against 0.000 in water) and IMID2 grows
  more on imidacloprid than in water, which the first pass missed.

## Isolation log check (`TECAN Growth Assay.xlsx`)

The only strain logged as taking over 72 h that has wells on these plates is IMID5, and it is not called a grower (IMID1Y has no 2025 wells). No slow isolate looks like a fast grower; all five fast-growing calls are strains the log lists at 1-3 days or does not record.
The log cannot corroborate the three clearest calls: PERM4, PERM7 and IMID2 have no
pesticide-plate result recorded (`PS Pulled` is empty and `Length P Growth` is a
spreadsheet error). MAL4's log entry is a 0-day pesticide-plate time (plated and pulled
the same day), so it is uninformative as well. IMID8 and MAL1 are logged as 72 h positives;
IMID8 is equivocal here and MAL1 shows no OD growth.

## What is not covered

* **2022 and 2018 plates (Groups 5, 6)** have no water medium, so the carryover control does not exist and nothing on them
  can be called. 6 of 69 conditions clear the blank null; they are listed in `strain_calls.csv` as `equivocal`.
  The 2022/2018 "LB" wells are named `{PESTICIDE}ANDLB` by the catalog's assumption, and some media borrow another pesticide's blank.
* The 2018 plate has two blanks rising to OD 1.0-1.4 and no temperature record.
* Doses are unknown, so none of this speaks to concentration dependence.

## What would settle it

A dose series per pesticide, solvent-only wells, colony counts at the start and end of the run, and a pesticide
measurement (or at least a heat-killed or no-inoculum control run alongside).
