# V5 (V4.4 + goalkeeper filter + zone partners), fixed camera

## Chosen settings (validation only)

- goalkeeper filter: margin 10 m (validation top-1 84.3)
- zone partners: grid 9x4, k 3, min frames 100 (validation top-1 83.4)

## TEST (831 re-entries; hard 615; group 113; crowded 227)

| method | top-1 | 95 % CI | top-3 | hard | group | crowded | not crowded |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Random | 23.9 | 22.7–25.1 | 61.2 | 23.5 | 15.5 | 26.5 | 22.9 |
| Last seen | 79.7 | 76.9–82.4 | 95.5 | 74.6 | 60.2 | 83.7 | 78.1 |
| V3 | 88.8 | 86.6–90.7 | 97.2 | 85.7 | 76.1 | 85.0 | 90.2 |
| V4.4 | 89.0 | 86.9–91.0 | 97.1 | 86.0 | 78.8 | 85.5 | 90.4 |
| V4.4 + GK filter | 89.4 | 87.2–91.3 | 97.2 | 86.5 | 78.8 | 85.9 | 90.7 |
| V4.4 + zone partners | 89.0 | 86.9–91.0 | 97.1 | 86.0 | 76.1 | 85.0 | 90.6 |
| V5 (both) | 89.4 | 87.4–91.3 | 97.2 | 86.5 | 76.1 | 85.5 | 90.9 |

| time away | n | Random | Last seen | V3 | V4.4 | V4.4 + GK filter | V4.4 + zone partners | V5 (both) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| < 1 s | 146 | 21.5 | 100.0 | 99.3 | 99.3 | 99.3 | 99.3 | 99.3 |
| 1-2 s | 120 | 22.7 | 97.5 | 99.2 | 99.2 | 99.2 | 99.2 | 99.2 |
| 2-5 s | 206 | 24.5 | 84.5 | 95.1 | 95.1 | 95.1 | 95.1 | 95.1 |
| 5-10 s | 127 | 26.5 | 70.9 | 80.3 | 80.3 | 81.1 | 81.1 | 81.9 |
| 10-20 s | 104 | 22.8 | 64.4 | 82.7 | 83.7 | 84.6 | 82.7 | 83.7 |
| 20-30 s | 65 | 19.1 | 47.7 | 70.8 | 70.8 | 70.8 | 70.8 | 70.8 |
| > 30 s | 63 | 30.9 | 58.7 | 69.8 | 71.4 | 73.0 | 71.4 | 73.0 |

| comparison | only first right | only second right | p | 95 % CI of the difference (points) |
| --- | ---: | ---: | ---: | --- |
| V4.4 vs V3 | 5 | 3 | 0.73 | -0.4 to 1.0 |
| V4.4 + GK filter vs V3 | 8 | 3 | 0.23 | -0.1 to 1.3 |
| V4.4 + zone partners vs V3 | 2 | 0 | 0.5 | 0.0 to 0.6 |
| V5 (both) vs V3 | 5 | 0 | 0.062 | 0.1 to 1.2 |
| V4.4 + GK filter vs V4.4 | 3 | 0 | 0.25 | 0.0 to 0.8 |
| V4.4 + zone partners vs V4.4 | 5 | 5 | 1 | -0.7 to 0.7 |
| V5 (both) vs V4.4 | 8 | 5 | 0.58 | -0.5 to 1.2 |

Close exit point (truth's predicted spot within 5 m, not the quick match): 213, V3 right 203.

| version | overruled vs V3 | fixed vs V3 | broke vs V4.4 |
| --- | ---: | ---: | ---: |
| V4.4 | 1 | 1 | 0 |
| V4.4 + GK filter | 1 | 1 | 0 |
| V4.4 + zone partners | 0 | 0 | 1 |
| V5 (both) | 0 | 0 | 1 |

| neighbour pair (mix-ups) | V3 | V4.4 | V4.4 + GK filter | V4.4 + zone partners | V5 (both) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sabaly / Koulibaly | 1 | 1 | 1 | 1 | 1 |
| Koulibaly / Cissé | 2 | 2 | 2 | 2 | 2 |
| Kouyaté / N. Mendy (CM) | 1 | 1 | 1 | 1 | 1 |
| Blind / de Jong | 3 | 3 | 3 | 3 | 3 |
| Gakpo / Dumfries | 2 | 3 | 3 | 2 | 2 |

Goalkeeper filter: a keeper removed at 437 re-entries (437 removals, truth removed 0); top-1 changed at 3 (fixed 3, broke 0).
Zone partners: a clue at 635 re-entries; 2435 votes, 53.1 % from zone partners (the rest from the structural fallback).

## VALIDATION (229 re-entries; hard 182; group 65; crowded 64)

| method | top-1 | 95 % CI | top-3 | hard | group | crowded | not crowded |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Random | 22.4 | 20.1–24.8 | 57.5 | 20.9 | 11.4 | 28.9 | 19.9 |
| Last seen | 68.6 | 62.4–74.7 | 88.2 | 65.4 | 44.6 | 70.3 | 67.9 |
| V3 | 83.4 | 78.6–88.2 | 90.8 | 80.8 | 72.3 | 81.2 | 84.2 |
| V4.4 | 84.3 | 79.0–88.6 | 91.7 | 81.9 | 72.3 | 81.2 | 85.5 |
| V4.4 + GK filter | 84.3 | 79.0–88.6 | 92.1 | 81.9 | 72.3 | 81.2 | 85.5 |
| V4.4 + zone partners | 83.4 | 78.6–88.2 | 91.3 | 80.8 | 72.3 | 81.2 | 84.2 |
| V5 (both) | 83.4 | 78.6–88.2 | 91.7 | 80.8 | 72.3 | 81.2 | 84.2 |

| time away | n | Random | Last seen | V3 | V4.4 | V4.4 + GK filter | V4.4 + zone partners | V5 (both) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| < 1 s | 20 | 32.3 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| 1-2 s | 36 | 18.1 | 91.7 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| 2-5 s | 47 | 25.2 | 85.1 | 97.9 | 97.9 | 97.9 | 97.9 | 97.9 |
| 5-10 s | 28 | 25.1 | 85.7 | 96.4 | 100.0 | 100.0 | 96.4 | 96.4 |
| 10-20 s | 53 | 17.5 | 41.5 | 60.4 | 62.3 | 62.3 | 60.4 | 60.4 |
| 20-30 s | 33 | 19.6 | 33.3 | 66.7 | 66.7 | 66.7 | 66.7 | 66.7 |
| > 30 s | 12 | 31.7 | 58.3 | 66.7 | 66.7 | 66.7 | 66.7 | 66.7 |

| comparison | only first right | only second right | p | 95 % CI of the difference (points) |
| --- | ---: | ---: | ---: | --- |
| V4.4 vs V3 | 2 | 0 | 0.5 | 0.0 to 2.2 |
| V4.4 + GK filter vs V3 | 2 | 0 | 0.5 | 0.0 to 2.2 |
| V4.4 + zone partners vs V3 | 0 | 0 | 1 | 0.0 to 0.0 |
| V5 (both) vs V3 | 0 | 0 | 1 | 0.0 to 0.0 |
| V4.4 + GK filter vs V4.4 | 0 | 0 | 1 | 0.0 to 0.0 |
| V4.4 + zone partners vs V4.4 | 0 | 2 | 0.5 | -2.2 to 0.0 |
| V5 (both) vs V4.4 | 0 | 2 | 0.5 | -2.2 to 0.0 |

Close exit point (truth's predicted spot within 5 m, not the quick match): 62, V3 right 55.

| version | overruled vs V3 | fixed vs V3 | broke vs V4.4 |
| --- | ---: | ---: | ---: |
| V4.4 | 0 | 0 | 0 |
| V4.4 + GK filter | 0 | 0 | 0 |
| V4.4 + zone partners | 0 | 0 | 0 |
| V5 (both) | 0 | 0 | 0 |

| neighbour pair (mix-ups) | V3 | V4.4 | V4.4 + GK filter | V4.4 + zone partners | V5 (both) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sabaly / Koulibaly | 0 | 0 | 0 | 0 | 0 |
| Koulibaly / Cissé | 0 | 0 | 0 | 0 | 0 |
| Kouyaté / N. Mendy (CM) | 2 | 2 | 2 | 2 | 2 |
| Blind / de Jong | 0 | 0 | 0 | 0 | 0 |
| Gakpo / Dumfries | 0 | 0 | 0 | 0 | 0 |

Goalkeeper filter: a keeper removed at 138 re-entries (138 removals, truth removed 0); top-1 changed at 1 (fixed 0, broke 0).
Zone partners: a clue at 167 re-entries; 628 votes, 55.1 % from zone partners (the rest from the structural fallback).

## Failure scenarios (test): accuracy, and fixed / broke vs V4.4

| scenario | n | V3 | V4.4 | + GK filter | + zone partners | V5 |
| --- | ---: | ---: | ---: | --- | --- | --- |
| neighbour pair | 443 | 83.5 | 84.2 | 84.2 (+0/−0) | 83.7 (+3/−5) | 83.7 (+3/−5) |
| build-up / settled play | 340 | 89.1 | 89.1 | 89.1 (+0/−0) | 89.4 (+3/−2) | 89.4 (+3/−2) |
| long absence, many in reach | 109 | 65.1 | 66.1 | 67.0 (+1/−0) | 66.1 (+2/−2) | 67.0 (+3/−2) |
| crowded box | 227 | 85.0 | 85.5 | 85.9 (+1/−0) | 85.0 (+1/−2) | 85.5 (+2/−2) |
| set-piece-like (players still) | 235 | 87.2 | 87.7 | 88.1 (+1/−0) | 87.7 (+2/−2) | 88.1 (+3/−2) |
| group entry | 113 | 76.1 | 78.8 | 78.8 (+0/−0) | 76.1 (+1/−4) | 76.1 (+1/−4) |
| switch of play | 188 | 89.9 | 90.4 | 91.0 (+1/−0) | 89.9 (+0/−1) | 90.4 (+1/−1) |
| same spot | 68 | 76.5 | 76.5 | 76.5 (+0/−0) | 76.5 (+0/−0) | 76.5 (+0/−0) |
| counter-attack / transition | 68 | 89.7 | 89.7 | 91.2 (+1/−0) | 89.7 (+0/−0) | 91.2 (+1/−0) |
| thin data | 70 | 88.6 | 90.0 | 90.0 (+0/−0) | 88.6 (+0/−1) | 88.6 (+0/−1) |
| camera held | 31 | 83.9 | 83.9 | 83.9 (+0/−0) | 83.9 (+0/−0) | 83.9 (+0/−0) |

## Stable chained metric (test; names reset to the truth every 120 s; mean over segments, 95 % CI over segments)

| measure | V4.4 | V5 |
| --- | --- | --- |
| segments | 7 | 7 |
| chained top-1 | 57.6 (37.0–77.7) | 61.5 (42.3–79.8) |
| identity accuracy (on-screen player-time named right) | 58.9 (40.3–77.8) | 64.9 (46.9–81.8) |
| one long chain, top-1 (luck-driven, for reference) | 18.3 | 33.1 |
| V5 − V4.4, top1 (points, CI over segments) | 3.9 (2.0 to 5.9); V5 better in 5, V4.4 in 0 | |
| V5 − V4.4, identity (points, CI over segments) | 6.0 (3.1 to 8.9); V5 better in 6, V4.4 in 0 | |

| segment | events | V4.4 top-1 | V5 top-1 | V4.4 identity | V5 identity |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 106 | 67.0 | 72.6 | 62.1 | 72.9 |
| 2 | 124 | 11.3 | 17.7 | 17.3 | 23.3 |
| 3 | 162 | 78.4 | 82.1 | 75.1 | 84.2 |
| 4 | 51 | 37.2 | 41.2 | 46.0 | 55.5 |
| 5 | 209 | 32.5 | 40.2 | 37.0 | 43.6 |
| 6 | 90 | 80.0 | 80.0 | 74.7 | 74.8 |
| 7 | 86 | 96.5 | 96.5 | 99.8 | 99.8 |
