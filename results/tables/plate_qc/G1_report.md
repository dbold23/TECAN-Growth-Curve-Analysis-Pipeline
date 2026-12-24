# Plate QC report - G1

Overall: **fail**. 24 conditions: 17 pass, 6 corrected, 1 fail.

Temperature: median 37.0 C, range 36.7-37.3 C after warm-up, 0.0 % of reads outside +/-1 C.
Reads: 96 every 15.0 min over 23.7 h; 0 irregular interval(s).
Edge vs interior replicates: median rise ratio 1.12 over 2 condition(s) with both (edge lower in 0).

## Blanks

| media | blank wells | action | clean wells |
|---|---|---|---|
| LB | A1, A2, A3 | kept | A1, A2, A3 |
| H2O | B1, B2, B3 | dropped B1 | B2, B3 |
| Bifenthrin | C1, C2, C3 | kept | C1, C2, C3 |
| LambdaCyhalothrin | E1, E2, E3 | kept | E1, E2, E3 |
| BifenthrinANDLB | D1, D2, D3 | kept | D1, D2, D3 |
| LambdaCyhalothrinANDLB | G1, G2, G3 | kept | G1, G2, G3 |
| Flupyradifurone | F1, F2, F3 | kept | F1, F2, F3 |
| FlupyradifuroneANDLB | H1, H2, H3 | kept | H1, H2, H3 |

## Flags (warn and fail)

| level | target | check | severity | message |
|---|---|---|---|---|
| well | B1 | blank_growth | fail | Blank B1 (H2O) rose 0.19 OD above its start from 2.2 h: contaminated, not used as a blank |
| media | H2O | blank_replaced | warn | H2O: contaminated blank(s) B1 left out; blanked with B2, B3 |
| well | C10 | high_start | warn | C10 (LambdaCyhalothrin-LCY4) starts 0.162 OD above its blank, 100 % of its final level, and never grows: cloudier medium, precipitate or a wrong blank |
| well | C11 | high_start | warn | C11 (LambdaCyhalothrin-LCY4) starts 0.172 OD above its blank, 100 % of its final level, and never grows: cloudier medium, precipitate or a wrong blank |
| well | C12 | high_start | warn | C12 (LambdaCyhalothrin-LCY4) starts 0.174 OD above its blank, 97 % of its final level, and never grows: cloudier medium, precipitate or a wrong blank |
