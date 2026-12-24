# Next-round plate design (proposal 6)

Simulation and plate arithmetic over the repository's own noise models and the
blank wells of the four 2025 plates. Regenerate everything with
`python scripts/16_design_next_round.py` (add `--remeasure` to re-derive the
measured blank bands from `data/raw` and check they still match). Full tables,
including the placeholder list, are in `results/next_round_design/REPORT.md`;
ready-to-run plate keys and maps are in `results/next_round_design/plates/`.

## Which numbers are placeholders

Two of the three power questions rest on a number nobody has measured yet.

| Placeholder | Value | Replaced by |
|---|---|---|
| `detection_limit_od` | 0.08 OD, blank-paired statistic only | a spike-in run through that statistic. Proposal 1 (PR #4) has now measured the *split-fit* limit, 0.041 OD, recorded as `detection_limit_split_fit_od`; it does not transfer, see below |
| `between_day_mu_cv`, `between_day_a_cv` | 0.35, 0.15 | proposal 2 (PR #9). Measured 0.15 [0, 0.33] on 3 LB dates; 0.35 kept as the conservative top of that interval |
| `strain_by_day_mu_cv` | 0.15 | proposal 2 (PR #9) point estimate, interval 0-0.32; three dates cannot separate it from zero, so it is a stated assumption and the report sweeps it to 0.33 |
| `inhibition_ic50_dose_fraction`, `inhibition_hill_slope` | 0.5x, 1.0 | the lab's own dose series, once run |
| `pyrethroid_max_soluble_multiple` | 4x current dose | the lab's stock concentration and carrier solvent |

Once a sibling thread has the real value, `DESIGN_ASSUMPTIONS.replace(key, value,
source=...)` promotes it to measured and the report stops flagging it.

Measured from the plates: pyrethroid-alone blanks settle by 0.03-0.41 OD (time
constant 2.6-81 h), and three wells of one medium disagree about the net change
by 0.027 OD (0.014 aqueous). The contaminated Group 2 B1 blank is excluded.

## Reconciling with the low-biomass test (PR #4)

PR #4 fits each well as a falling baseline plus a rising growth curve, with no blank
subtraction. Its null is 0.041 OD (106 clean blanks) and it detects 0.10-0.15 OD of
early growth on a settling pyrethroid 56-72 % of the time. This module's blank-paired
statistic detects a 0.15 OD rise 48 % of the time with 3 wells and 6 blanks, so the two
agree on the order of magnitude and the well-level fit is the stronger analysis. Putting
0.041 OD into the blank-paired test is not valid: its false-positive rate on emulsions
rises from 6 % to 10 %. Blank subtraction is itself a source of false positives, which
is the second reason blanks are interleaved with samples here rather than kept in columns
1-3: on the dose plates 20-30 % of blanks fall in columns 1-3 and blanks occupy at least
nine of the twelve columns.

## What the simulations say

- **Plate layout.** None of the four 2025 plates has a solvent-only or a
  glucose-alone control, and every medium sits in a block of 2-3 rows, so a row
  gradient moves a medium and its blank together.
- **Dose series.** The whole five-dose ladder goes on every plate, and plates
  split by strain. One strain per plate fills 96 wells (5 doses x 3 wells, 6
  blanks per pesticide-alone medium, LB arm at 3 rungs, plus solvent, glucose,
  water and LB controls). Splitting a ladder across plates confounds dose with
  plate: with the placeholder between-plate spread, a 35 % partial effect drops
  from 97 % power at 4 % false positives to 36 % power at 16 % false positives.
- **Doses and replicates.** If growth can be shut down, five doses x 3 wells
  detects inhibition every time and places the IC50 within 2x about 96-100 % of
  the time. For a 35 % partial effect (bifenthrin-sized), detection is 97 % when
  the ladder brackets the IC50 but only 65 % when the IC50 sits 5x below the
  bottom rung, and placing the IC50 within 2x succeeds under half the time.
  Plan for "does it inhibit", not "what is Ki".
- **Growth on pesticide alone.** On a pyrethroid emulsion, a true 0.15 OD rise is
  detected 48 % of the time with 3 wells and 6 blanks and 52 % with 6 wells.
  Letting the dispensed plate sit at run temperature for 48 h before inoculation
  lifts that to 72-74 %, with false positives near zero. Adding wells barely
  helps because the dominant error is each well's own settling. Aqueous
  pesticides reach 79-90 %. The hold-time gain assumes settling is exponential
  and is the least certain number here, so test it on one blank-only plate first.
- **Repeat days.** With day as the unit of analysis, the dates needed per arm depend
  on the day-to-day spread. PR #9 measured 0.15 on 2022 LB (95 % interval 0-0.33,
  from only 3 dates, so an upper bound of about the well spread); this module keeps
  0.35 as the conservative case. Telling two arms apart takes 2 / 3 / 4 days per arm
  for a 3x / 2x / 1.5x growth-rate difference at 0.15, 3 / 4 / 8 at 0.25, and 3 / 5 /
  more than 10 at 0.35. One run per arm can never reach significance.
- **Near-clone comparison.** `NEXT_MALATHION_NEARCLONES` puts Mal1 to Mal8 (seven
  near-clones plus Mal2, a different lineage) on one 90-well plate, to be run on
  several dates. One plate means the day effect is shared and cancels in
  strain-versus-strain differences. For a 1.5x growth-rate difference, on a 2025-like
  plate (well CV 0.10) the different lineage is detected 61 % / 88 % / 98 % of the time
  with 3 / 4 / 5 dates. Finding which near-clone differs, with no prior guess and a
  correction for 7 comparisons, is much harder: 18 % / 38 % / 62 % / 84 % at 3 / 4 / 5 /
  6 dates. On a 2022-like plate (well CV 0.38, row 0.23) the lineage test reaches 27 %
  / 40 % / 60 % / 76 % and the blind search 9-36 %, so keep strains off the edge rows,
  where rows A and H read low, or analyse with an edge term. The null arm fires at most
  7 % of the time. Power rests on `strain_by_day_mu_cv`, a stated assumption:
  PR #9's point estimate is 0.15 with a 95 % interval of 0-0.32, and with three dates the
  data cannot separate it from zero. The report sweeps it. For a 1.5x difference, the
  different lineage is found with 3 / 4 / 5 / 6 dates 62 / 85 / 98 / 99 % of the time at
  0.15, 36 / 52 / 70 / 83 % at 0.25 and 24 / 36 / 48 / 62 % at 0.33. The blind search is
  70 % at five dates and 86 % at six when the spread is 0.15, but 20-29 % at 0.33. If the
  true spread is near the top of its interval, this design needs more than six dates or
  more wells per strain, so measure it first by running the plate on three dates and
  refitting.

## Asks for the lab

1. Stock concentration, carrier solvent and final in-well dose for each pesticide.
   Without them no dose is known in mg/L and the pyrethroid cap is a guess.
2. The 30 genome assemblies, or the raw reads behind them (proposal 8).
3. The 631-curve audit set and the scripts that built it, if a copy survives.
4. Four to five dates of the near-clone plate (three gives only 61 % for a named lineage and under 20 % for a blind search), with the same plate map each date.
5. A decision on strains: the defaults in the script (PERM4, PERM7 and the
   non-grower CISPERM1 on permethrin, and so on) come from the review and can be
   edited.
6. Willingness to run a blank-only plate with a 48 h pre-hold, to check the
   settling assumption before the full dose plates.
