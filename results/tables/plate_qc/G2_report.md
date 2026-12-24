# Plate QC report - G2

Overall: **fail**. 24 conditions: 12 pass, 11 corrected, 1 fail.

Temperature: median 37.1 C, range 36.7-37.3 C after warm-up, 0.0 % of reads outside +/-1 C.
Reads: 400 every 15.0 min over 99.7 h; 0 irregular interval(s).
Edge vs interior replicates: median rise ratio 1.04 over 3 condition(s) with both (edge lower in 1).

## Blanks

| media | blank wells | action | clean wells |
|---|---|---|---|
| LB | A1, A2, A3 | dropped A1 | A2, A3 |
| MALATHIONANDLB | B1, B2, B3 | dropped B1 | B2, B3 |
| H2O | C1, C2, C3 | kept | C1, C2, C3 |
| MALATHION | D1, D2, D3 | kept | D1, D2, D3 |
| LAMBDACYHALOTHRINANDLB | G1, G2, G3 | kept | G1, G2, G3 |
| LAMBDACYHALOTHRIN | E1, E2, E3 | kept | E1, E2, E3 |

## Flags (warn and fail)

| level | target | check | severity | message |
|---|---|---|---|---|
| well | A1 | blank_growth | fail | Blank A1 (LB) rose 0.19 OD above its start from 85.5 h: contaminated, not used as a blank |
| well | B1 | blank_growth | fail | Blank B1 (MALATHIONANDLB) rose 1.82 OD above its start from 11.0 h: contaminated, not used as a blank |
| media | LB | blank_replaced | warn | LB: contaminated blank(s) A1 left out; blanked with A2, A3 |
| media | MALATHIONANDLB | blank_replaced | warn | MALATHIONANDLB: contaminated blank(s) B1 left out; blanked with B2, B3 |
| condition | LAMBDACYHALOTHRIN-LCY1 | replicate_lone_grower | fail | LAMBDACYHALOTHRIN-LCY1: only well H12 grew (0.25 OD); 2 replicate(s) stayed flat (0.00, 0.00): contamination of one well, or growth that did not reproduce |
