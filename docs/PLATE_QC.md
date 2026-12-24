# Plate-aware quality control

`tecan_growth.plateqc` checks the raw wells of a whole plate before any curve
is fitted. A classifier that sees one blank-subtracted, replicate-averaged
curve cannot see faults that live in the other wells: a blank that grew, a
replicate that never got cells, one contaminated well among three, a blank that
settles faster than the samples beside it. These checks can.

```python
from tecan_growth.catalog import load_catalog
from tecan_growth.plateqc import run_plate_qc, analyze_plate_qc, well_features
from tecan_growth.settings import AnalysisSettings

b = {x.plate_id: x for x in load_catalog()}["G2"]
report = run_plate_qc(b.run, b.key, blank_map=b.blank_map, plate_id=b.plate_id)
print(report.to_markdown())                 # the plate report
report.flags                                # every flag: level, target, check, severity, value, threshold, message, action
report.conditions                           # one row per condition: qc_status pass / corrected / fail, and why
results, report = analyze_plate_qc(b.run, b.key, AnalysisSettings.interactive_defaults(), blank_map=b.blank_map)
results.table[["curve_id", "is_good_before_qc", "is_good", "qc_status", "qc_reason"]]
```

## What is exposed for other analyses

| Object | What it gives |
|---|---|
| `tecan_growth.catalog.load_catalog()` | All 11 plate runs (828 keyed wells), one `PlateBundle` per run date: raw wells, key, `blank_map`, operator, date |
| `well_features(run, key)` | One row per well: position, edge, role, baseline, rise, settling (`end_change`), time to half rise, area, noise |
| `well_long(run, key)` | Every well's raw trace as a long table |
| `run_plate_qc(...)` | `PlateQCReport`: flags, condition verdicts, corrected `blank_map`, `blank_vectors`, `exclude_wells` |
| `report.corrected_preprocess(run, key)` | The usual `ProcessedPlate`, with every correction applied |
| `analyze_plate_qc(...)` | `PlateResults` with `qc_status`, `qc_reason`, `is_good_before_qc` columns, and a `plate_qc` gate on each curve |
| `detect_phases(t, od)` | Growth bursts in one curve; whether a later phase is larger, and where the first one ends |
| `preprocess_plate(..., blank_map=, exclude_wells=, blank_vectors=)` | Override which blanks serve a media, leave wells out, or supply a blank trace |

## The checks

Each flag has a severity: `info` (worth knowing), `warn` (corrected or
suspicious), `fail` (the condition cannot be trusted and becomes BAD).

| Check | Level | Rule (default) | Effect |
|---|---|---|---|
| `blank_growth` | well | blank rises > 0.10 OD above its first-hour level | fail; blank dropped |
| `blank_drift_up` | well | blank rises 0.05 to 0.10 OD | warn |
| `blank_settling` | well | blank falls > 0.05 OD (emulsion settling) | info |
| `blank_disagrees` | well | a clean blank differs from its media's other clean blanks by > 0.05 OD on average | warn |
| `blank_replaced` | media | some blanks grew, clean ones remain | media blanked with the clean ones |
| `blank_rebuilt` | media | every blank of the media grew | blank held at its level before growth began |
| `blank_settling_mismatch` | media | blanks fall >= 0.05 OD more than the media's non-growing sample wells | warn: rises of that size are an artefact |
| `blank_settling_spread` | media | a media's blanks settle >= 1.5-fold differently | info |
| `blanks_segregated` | plate | every blank is in columns no sample uses | info: position cannot be separated from blanking |
| `high_start` | well | sample starts >= 0.12 OD above its blank and that is >= 13 % of its final level | fail when it is most of the condition's wells |
| `replicate_dropout` | well | one of three wells rises < max(0.05 OD, 10 % of the others) while the others agree | well left out |
| `replicate_outlier_high` / `_low` | well | one well rises >= 0.15 OD and >= 50 % away from two agreeing replicates | high: left out; low but growing: kept, warn |
| `replicate_lone_grower` | condition | only one of three wells grew | fail |
| `replicate_late_growth` | condition | the wells that grew reach half their rise after max(50 % of the run, 36 h) while a sibling stays flat | fail (late contamination possible) |
| `replicates_discordant` | condition | two wells disagree, or three with no majority | fail |
| `replicate_timing` | condition | growing replicates reach half their rise > 25 % of the run apart | warn |
| `second_phase_larger` | condition | the curve has two growth phases and the later one adds more | first phase used as the fit window |
| `edge_drift` | well | a non-growing edge well drifts > 0.05 OD more than non-growing interior wells | warn for blanks, info for samples |
| `position_gradient` | plate | a row or column rises >= 15 % against replicates elsewhere | info |
| `temperature_unstable` | plate | after a 30 min warm-up, range > 2 C or > 5 % of reads > 1 C from the median | warn |
| `irregular_reads` | plate | read intervals off the median by > 10 % | info, warn if a gap is over twice the interval |

Every threshold is a field of `QCSettings`.

## Validation

`python scripts/10_validate_plate_qc.py` reproduces both tables below
(first-peak window, seed 42; `--adaptive` for the cross-validated rule).
Outputs: `synthetic_data/benchmark/plate_qc/` and `results/tables/plate_qc/`.

### The five benchmark scenarios that scored 0 of 122

Each curve is regenerated with the benchmark's own generator and seeds
(`true_A` matches `ground_truth.csv`) and written onto a plate: the
generator's replicate wells on a blank level, plus blank wells.

| Scenario | n | Correct before | Plate QC | How it is scored |
|---|---|---|---|---|
| contaminated blank (the media's only blank grew) | 30 | 0 | **28** | blank rebuilt and fitted A within 10 % of the clean truth (all 30 detected; 2 land at -10.4 % and -11.4 %) |
| contaminated blank (one of three blanks grew) | 30 | 0 | **30** | same |
| contamination offset, offset restored | 35 | 2 | **27** | BAD |
| replicate dropout | 25 | 0 | **25** | dead well left out |
| high replicate outlier (one well grew) | 20 | 0 | **20** | BAD |
| two phases, second larger | 12 | 0 | **12** | GOOD (fit on phase 1; A median 12 % below truth) |
| **total** (first layout of each) | **122** | **2** | **112** | |

Two things the scoring hides:

* **The benchmark's `contamination_offset` cannot be detected by any method
  as generated.** The generator subtracts a blank that already contains the
  offset (`synthetic_data/src/data_generator.py`, `blank_sub = ... +
  initial_od + blank_offset`), so every one of the 35 curves starts at
  0.00-0.12 OD like a normal grower. The row above restores the offset where
  the scenario says it is. As generated, plate QC finds 0 of 35, and so would
  anything else. The 8 it still misses with the offset restored are those
  under 13 % of the final level, the band where `high_baseline_good` (a
  legitimate GOOD scenario) also lives.
* For a fault QC repairs, "correct" means repaired, not BAD. The benchmark
  labels contaminated-blank and dropout curves BAD because their *averaged*
  curve is wrong; after the repair the fit is of the real wells.

Controls: 229 curves from 15 GOOD and BAD scenarios through the same plate
path. Correct 211 before, 212 after. No GOOD control lost its GOOD call;
18 were flagged at warn or fail, 15 of them `contamination` (BAD either way).

### Real plates

All 238 conditions on the 11 plates (first-peak window): 209 pass, 24
corrected, 5 fail. Eight verdicts change:

| Plate | Condition | Before | After | Why |
|---|---|---|---|---|
| G2 | MALATHIONANDLB-MAL10 | BAD | GOOD | blank B1 grew to 1.9 OD; blanked with B2, B3 |
| G4 | PERMETHRINANDLB-CISPERM1 | GOOD | BAD | only D11 grew (0.94 OD), two wells flat |
| G4 | PERMETHRINANDLB-CYPERM2 | GOOD | BAD | H5, H6 grew only after 48 h, H4 flat |
| G6-20181206 | IMIDACLOPRIDANDLB, 5 strains | BAD | GOOD | LB blanks A5 and G4 grew to 0.96 and 1.37 OD; blanked with H4 |

Other faults found: G1 B1 (H2O blank, +0.19 OD from 2 h) and G2 A1 (LB blank,
+0.19 OD after 85 h) dropped; G2 LAMBDACYHALOTHRIN-LCY1 and 2022-07-27
IMIDACLOPRIDANDLB-IMID1Y fail on replicates (BAD already); G1
LambdaCyhalothrin-LCY4 starts 0.17 OD above its blank in all three wells and
never grows. On G4 the permethrin blanks fall 0.24 OD against 0.16 for the
non-growing samples, so blank subtraction adds about 0.08 OD of false growth
to every permethrin well; lambda-cyhalothrin on G3 shows the same at 0.065 OD.
No real curve was flagged `second_phase_larger`; no 2022 plate left its
temperature band.

## Blank settling: rises smaller than this are not growth

Pyrethroid emulsions settle, so their blanks fall over the run. Blanks sit in
columns 1-3 and samples in 4-12, and the samples do not fall as far. Subtracting
the blank therefore adds apparent growth to every sample of the media
(`blank_settling_mismatch`):

| Plate | Media | Blanks fall | Non-growing samples fall | False growth added |
|---|---|---|---|---|
| G4 | PERMETHRIN | 0.241 OD | 0.160 OD | **0.080 OD** |
| G3 | LAMBDACYHALOTHRIN | 0.091 OD | 0.026 OD | **0.065 OD** |

Any blank-subtracted rise of this size or smaller in those media is no
evidence of growth on the pesticide. This is what scored non-growers
CISPERM1 and CYPERM2 at about 0.07 OD. Per-well baseline models that avoid
blank subtraction (the pesticide-alone analysis) are the way around it.

## Limits

* The 2022 plates have one blank per medium and pesticide at most, so a bad
  blank there has no clean neighbour; the rebuild holds it at its pre-growth
  level, which cannot follow settling.
* The 36 h floor on "late" growth separates the two real cases (CYPERM2 at
  56-83 h on a 95 h run; slow 2022 LB growers at about 25 h on a 47.5 h run). It
  is set on those two, not on a labelled set.
* The `high_start` threshold sits where two synthetic scenarios overlap by
  design; on real plates no growing well comes near it.
* Rules were tuned on 11 plates; a new layout (blanks spread across the plate,
  more replicates) should be rechecked with the validation script.
* `tests/test_docs.py::test_ledger_commands_name_paths_that_exist` and
  `tests/test_synthetic_benchmark.py::test_committed_report_matches_committed_results`
  fail on `main` too; PR 2 fixes them.
