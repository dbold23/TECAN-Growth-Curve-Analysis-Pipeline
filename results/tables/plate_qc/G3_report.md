# Plate QC report - G3

Overall: **warn**. 24 conditions: 24 pass, 0 corrected, 0 fail.

Temperature: median 37.1 C, range 36.7-37.4 C after warm-up, 0.0 % of reads outside +/-1 C.
Reads: 400 every 15.0 min over 99.7 h; 0 irregular interval(s).
Edge vs interior replicates: median rise ratio 1.05 over 2 condition(s) with both (edge lower in 1).

## Blanks

| media | blank wells | action | clean wells |
|---|---|---|---|
| LB | A1, A2, A3 | kept | A1, A2, A3 |
| H2O | B1, B2, B3 | kept | B1, B2, B3 |
| IMIDACLOPRID | C1, C2, C3 | kept | C1, C2, C3 |
| LAMBDACYHALOTHRIN | E1, E2, E3 | kept | E1, E2, E3 |
| IMIDACLOPRIDANDLB | D1, D2, D3 | kept | D1, D2, D3 |
| LAMBDACYHALOTHRINANDLB | F1, F2, F3 | kept | F1, F2, F3 |

## Flags (warn and fail)

| level | target | check | severity | message |
|---|---|---|---|---|
| well | E1 | blank_drift_up | warn | Blank E1 (LAMBDACYHALOTHRIN) rose 0.050 OD: watch for contamination or evaporation |
| well | E2 | blank_drift_up | warn | Blank E2 (LAMBDACYHALOTHRIN) rose 0.051 OD: watch for contamination or evaporation |
| well | E3 | blank_drift_up | warn | Blank E3 (LAMBDACYHALOTHRIN) rose 0.056 OD: watch for contamination or evaporation |
