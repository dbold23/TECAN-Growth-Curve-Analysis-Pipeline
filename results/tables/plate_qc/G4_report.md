# Plate QC report - G4

Overall: **fail**. 20 conditions: 18 pass, 0 corrected, 2 fail.

Temperature: median 37.1 C, range 36.7-37.4 C after warm-up, 0.0 % of reads outside +/-1 C.
Reads: 382 every 15.0 min over 95.2 h; 0 irregular interval(s).
Edge vs interior replicates: median rise ratio 0.00 over 1 condition(s) with both (edge lower in 1).

## Blanks

| media | blank wells | action | clean wells |
|---|---|---|---|
| LB | A1, A2, A3 | kept | A1, A2, A3 |
| H2O | B1, B2, B3 | kept | B1, B2, B3 |
| PERMETHRIN | C1, C2, C3 | kept | C1, C2, C3 |
| PERMETHRINANDLB | D1, D2, D3 | kept | D1, D2, D3 |
| LAMBDACYHALOTHRIN | E1, E2, E3 | kept | E1, E2, E3 |
| LAMBDACYHALOTHRINANDLB | F1, F2, F3 | kept | F1, F2, F3 |

## Flags (warn and fail)

| level | target | check | severity | message |
|---|---|---|---|---|
| well | D3 | blank_drift_up | warn | Blank D3 (PERMETHRINANDLB) rose 0.051 OD: watch for contamination or evaporation |
| well | D1 | blank_disagrees | warn | Blank D1 differs from the other PERMETHRINANDLB blank(s) by 0.059 OD on average |
| media | PERMETHRIN | blank_settling_mismatch | warn | PERMETHRIN: blanks fall 0.241 OD over the run but its non-growing sample wells fall only 0.160; blank subtraction adds about 0.080 OD of false growth to every sample (rises this small are not evidence of growth) |
| media | LAMBDACYHALOTHRIN | blank_settling_mismatch | warn | LAMBDACYHALOTHRIN: blanks fall 0.091 OD over the run but its non-growing sample wells fall only 0.026; blank subtraction adds about 0.065 OD of false growth to every sample (rises this small are not evidence of growth) |
| condition | PERMETHRINANDLB-CISPERM1 | replicate_lone_grower | fail | PERMETHRINANDLB-CISPERM1: only well D11 grew (0.94 OD); 2 replicate(s) stayed flat (0.01, 0.00): contamination of one well, or growth that did not reproduce |
| condition | PERMETHRINANDLB-CYPERM2 | replicate_late_growth | fail | PERMETHRINANDLB-CYPERM2: well H4 stayed flat while H5, H6 grew only late (half their rise after 48 h): late contamination cannot be ruled out |
