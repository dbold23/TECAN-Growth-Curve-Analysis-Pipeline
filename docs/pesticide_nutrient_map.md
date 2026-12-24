# The pesticide-by-nutrient map

**What it answers.** For every strain that grows in rich medium, does adding its
pesticide change how fast it grows, how long it waits before it starts, or how
much biomass it ends with?

**How.** Each well is measured on its own, with no curve fitted and no replicate
averaged beforehand, and the three pesticide + LB wells are compared against the
same strain's three LB wells **on the same plate**. Run
`python3 scripts/15_pesticide_nutrient_map.py`; the tables and the figure land in
`results/tables/Pesticide_Nutrient_Map/`.

Three measures a well, all from the blank-corrected trace:

| Measure | Definition | Not to be read as |
|---|---|---|
| `max_slope_od_per_h` | steepest ordinary-least-squares slope over a sliding 2 h window | a specific growth rate; it is not divided by OD, so it gives no doubling time |
| `lag_h` | where the tangent at that steepest window crosses the well's own starting OD | the moment the first cell divided |
| `yield_od` | highest smoothed blank-corrected OD reached, minus the starting OD | cell count; above ~1.5 OD the reading saturates |

A cell counts as **evidence** only when the three pesticide wells agree with each
other and none of them overlaps any of the three LB wells. With three wells a
side that is the strongest statement the design supports: no p-value is
reported, because with 3 against 3 the smallest two-sided rank p is 0.1 whatever
the effect size, so a p-value here would be a statement about the sample size
rather than about the pesticide.

## What the map shows

23 strain × pesticide cells over the four 2025 plates, 6 pesticides, 717 wells
measured.

**Bifenthrin slows growth and lowers yield.** Rate ratios 0.62, 0.65, 0.64 for
BIF2, BIF9 and BiF7, with replicates separated in all three. Yield falls in all
four strains, to 0.88–0.93 of LB, which is the most consistent single block in
the map. **BIF6 is the exception on rate**: measured straight from the wells its
rate ratio is 1.13, not below 1. The committed Gompertz fits give 0.73 for BIF6
and so report four of four slowed. The two methods disagree on the direction for
BIF6, and nothing in the data settles which is right, so both belong in the
manuscript: *three of four by measured maximum slope, four of four by Gompertz
µ.*

**Permethrin slows PERM4 and PERM7** (rate ratios 0.65 and 0.59, replicates
separated) while leaving final yield unchanged (0.99 and 0.98). Same shape as
bifenthrin on rate, unlike it on yield.

**Malathion slows four of five** malathion isolates (0.71–0.90), MAL4 the
exception, and changes yield by at most 6%. These numbers are only available
because Group 2 well B1 — the malathion + LB blank, which grows to OD 2.0 — is
dropped; see below.

**Imidacloprid and lambda-cyhalothrin do little in most strains**, and what they
do is not one direction: rate ratios 0.76–1.38 for imidacloprid, 0.89–0.94 for
four of five lambda-cyhalothrin strains.

**Three cells go the other way and are the most interesting ones in the table.**
FLUPC8 is 2.7× faster with flupyradifurone than in LB, LCY3 is 2.1× faster with
lambda-cyhalothrin and reaches 1.4× the yield, IMID8 1.4× faster and 1.45×
the yield. All three are replicate-separated, so they are not noise, and all
three are strains that grow *poorly* in LB.

## The pattern that should be checked before any of this is written up

Across the 21 cells with a usable pair, the LB control rate and the effect are
correlated at **r = −0.64** (control rate against log2 ratio): the better a
strain grows in LB, the more the pesticide appears to slow it; the worse it
grows in LB, the more the pesticide appears to help it.

That is what a difference between the two *media* would look like, not a
pesticide effect — if the pesticide + LB wells carry even slightly more or
fresher nutrient than the LB wells, slow strains gain and fast strains, already
at the ceiling, cannot. It is equally what regression to the mean looks like
when a noisy control is in the denominator. Nothing in these plates separates
the two, because there is no solvent-only control and no record of how each
medium was made. Until that is settled, the speed-ups in FLUPC8, LCY3 and IMID8
are a finding about the medium as much as about the pesticide.

## The permethrin outliers: an artifact, with the mechanism

The proposal flagged CISPERM1 and CYPERM2, which barely grow in LB (0.02 and
0.11 OD) yet average 0.36 and 0.72 with permethrin added. The per-well data
shows what happened. Neither strain grows in LB at all. In permethrin + LB, one
CISPERM1 well of three (D11) and two CYPERM2 wells of three (H5, H6) rise to
0.96–1.22 OD, while their siblings stay flat below 0.03. The risers start at
56, 65 and 83 h on a 100 h run, four to twenty times later than every other
growing well on that plate.

One well of three rising very late, with its replicates flat, is a late
contamination event, not a pesticide effect. The averages in the April tables
come from averaging a flat well with a contaminated one. Both cells are marked
`mixed_growth` and excluded from the map, and the rule that excludes them —
replicates of one condition disagreeing about whether the well grew at all —
costs nothing elsewhere: no other cell on any plate trips it.

The settling permethrin emulsion is a separate and much smaller problem. The
permethrin + LB blank falls 0.111 OD over the run, which blank subtraction adds
back to every well of that medium. Over 100 h that is about 0.001 OD/h against
measured slopes of 0.3–0.5 OD/h, and at most 0.12 OD against yields near 1.8.
It cannot account for the 35–41% slowing in PERM4 and PERM7, and it biases in
the wrong direction to do so. Every other pesticide + LB blank on the 2025
plates moves by less than 0.03 OD.

## Blank wells dropped

A blank well is dropped when it peaks more than 0.10 OD above the median peak of
the other blanks of its medium. That is a rule, applied to all eleven plates, not
a list of known bad wells; it drops four:

| Plate | Well | Medium | Peak OD |
|---|---|---|---|
| G1 | B1 | H2O | 0.42 |
| G2 | A1 | LB | 0.34 |
| G2 | B1 | MALATHIONANDLB | 2.00 |
| G6-20181206 | G4 | IMIDACLOPRIDANDLB | 1.46 |

G2 B1 is the known contaminated blank. G2 A1 matters for this map as well: it is
an LB blank, so it inflated every LB control on the malathion plate. The 2018
blank (G6 G4) is a new find and belongs to the quality-control work, not here.

## What this map cannot do

* **Pesticides cannot be ranked against each other.** Each one sits on its own
  plate with its own strains at a dose no file records. Rows may be compared
  within a plate; columns of the map may not be read as a toxicity ranking.
* **No solvent control exists.** Every effect here may belong to the carrier
  rather than to the pesticide. This is not a caveat that more analysis removes.
* **The 2022 and 2018 plates contribute nothing**, and not for want of loading
  them. They carry no plain-LB medium at all: every well is pesticide (`P`),
  pesticide + glucose (`G`) or the `LB`-coded wells whose pesticide content no
  file confirms. Whichever reading of those `LB` wells is right, there is no
  within-plate pair, so the glucose background has no glucose-alone baseline and
  no comparison can be built from it.
* **Gompertz `A` is not a yield.** The fit window often closes before the
  plateau, so `A` sits below the OD the culture reached — worst on LCY3 in LB
  (0.47 against 1.18 observed). The yield column here is the observed maximum,
  and `A` is not used.
* **MAL10's rate ratio is 0.71 here and 0.06 in the committed results table.**
  That table was built with the contaminated G2 B1 blank in place. The committed
  number should not be quoted.
* **Three wells a condition.** Separation of replicates is the claim; a
  confidence interval on these ratios needs the day-to-day variance that the
  hierarchical model (proposal 2) would supply.

## Files

| File | Contents |
|---|---|
| `wells.csv` | one row a well: the three measures, whether it grew, which blank was subtracted, how far that blank drifted |
| `effects.csv` | one row a strain × pesticide × measure: medians, ratio, the range over all nine well pairings, and the `is_evidence` flag |
| `blanks.csv` | every blank well on every plate, its drift and peak, and whether it was used |
| `method_check.csv` | per-well slope ratio beside the committed Gompertz µ ratio, per cell |
| `effect_map.png`, `effect_map.svg` | the map |
