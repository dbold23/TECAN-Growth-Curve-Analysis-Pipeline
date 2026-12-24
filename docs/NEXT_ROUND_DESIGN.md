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
| `between_day_mu_cv`, `between_day_a_cv` | 0.35, 0.15 | proposal 2 (variance model on the 2022 repeat dates) |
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
- **Repeat days.** With day as the unit of analysis, telling two arms apart takes
  3 days per arm for a 3x growth-rate difference, 5 for 2x, and more than 10 for
  1.5x (placeholder day-to-day spread). One run per arm can never reach
  significance.

## Asks for the lab

1. Stock concentration, carrier solvent and final in-well dose for each pesticide.
   Without them no dose is known in mg/L and the pyrethroid cap is a guess.
2. The 30 genome assemblies, or the raw reads behind them (proposal 8).
3. The 631-curve audit set and the scripts that built it, if a copy survives.
4. A decision on strains: the defaults in the script (PERM4, PERM7 and the
   non-grower CISPERM1 on permethrin, and so on) come from the review and can be
   edited.
5. Willingness to run a blank-only plate with a 48 h pre-hold, to check the
   settling assumption before the full dose plates.
