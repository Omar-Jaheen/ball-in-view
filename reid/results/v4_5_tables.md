# V4.5 (V4.4 + four additions), fixed camera

## Chosen settings (validation only)

| addition | settings | validation top-1 |
| --- | --- | ---: |
| mem | mem_sigma 5.0, mem_partner 2.0, c_mem 0.1, mem_margin None | 80.3 |
| tslot | tslot_spread 3.0, tslot_min_away 15.0, c_tslot 0.0, tslot_margin 0.5 | 80.3 |
| gk | gk_margin 5.0, c_gk 1.0, gk_gap None | 80.3 |
| group | c_group 0.5, lt_dt 1.0, lt_d 20.0 | 85.6 |

## TEST (831 re-entries; hard 615; group 113; held 31; crowded 227)

| method | top-1 | 95 % CI | top-3 | hard | group | held | moving | crowded | not crowded |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 23.9 | 22.7–25.1 | 61.2 | 23.5 | 15.5 | 25.1 | 23.8 | 26.5 | 22.9 |
| Last seen | 79.7 | 76.9–82.4 | 95.5 | 74.6 | 60.2 | 71.0 | 80.0 | 83.7 | 78.1 |
| V3 | 88.8 | 86.6–90.7 | 97.2 | 85.7 | 76.1 | 83.9 | 89.0 | 85.0 | 90.2 |
| V4.4 | 89.0 | 86.9–91.0 | 97.1 | 86.0 | 78.8 | 83.9 | 89.2 | 85.5 | 90.4 |
| V4.4 + left together | 88.6 | 86.3–90.6 | 97.1 | 85.4 | 75.2 | 83.9 | 88.8 | 84.6 | 90.1 |
| V4.4 + departure memory | 89.0 | 86.9–91.0 | 97.0 | 86.0 | 76.1 | 83.9 | 89.2 | 85.0 | 90.6 |
| V4.4 + tighter empty slot | 89.0 | 86.9–91.0 | 97.1 | 86.0 | 78.8 | 83.9 | 89.2 | 85.5 | 90.4 |
| V4.4 + goalkeeper rule | 89.2 | 86.9–91.2 | 96.9 | 86.0 | 77.9 | 83.9 | 89.4 | 86.3 | 90.2 |
| V4.5 (all four) | 88.6 | 86.3–90.6 | 96.8 | 85.4 | 70.8 | 83.9 | 88.8 | 85.0 | 89.9 |

| time away | n | Random | Last seen | V3 | V4.4 | V4.4 + left together | V4.4 + departure memory | V4.4 + tighter empty slot | V4.4 + goalkeeper rule | V4.5 (all four) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| < 1 s | 146 | 21.5 | 100.0 | 99.3 | 99.3 | 99.3 | 99.3 | 99.3 | 99.3 | 99.3 |
| 1-2 s | 120 | 22.7 | 97.5 | 99.2 | 99.2 | 99.2 | 99.2 | 99.2 | 99.2 | 99.2 |
| 2-5 s | 206 | 24.5 | 84.5 | 95.1 | 95.1 | 95.1 | 95.1 | 95.1 | 95.1 | 95.1 |
| 5-10 s | 127 | 26.5 | 70.9 | 80.3 | 80.3 | 81.1 | 80.3 | 80.3 | 79.5 | 81.1 |
| 10-20 s | 104 | 22.8 | 64.4 | 82.7 | 83.7 | 82.7 | 82.7 | 83.7 | 81.7 | 80.8 |
| 20-30 s | 65 | 19.1 | 47.7 | 70.8 | 70.8 | 66.2 | 72.3 | 70.8 | 75.4 | 70.8 |
| > 30 s | 63 | 30.9 | 58.7 | 69.8 | 71.4 | 69.8 | 71.4 | 71.4 | 73.0 | 68.3 |

| comparison | only first right | only second right | p | 95 % CI of the difference (points) |
| --- | ---: | ---: | ---: | --- |
| V4.4 vs V3 | 5 | 3 | 0.73 | -0.4 to 1.0 |
| V4.4 + left together vs V3 | 6 | 8 | 0.79 | -1.2 to 0.6 |
| V4.4 + departure memory vs V3 | 6 | 4 | 0.75 | -0.5 to 1.1 |
| V4.4 + tighter empty slot vs V3 | 5 | 3 | 0.73 | -0.4 to 1.0 |
| V4.4 + goalkeeper rule vs V3 | 13 | 10 | 0.68 | -0.7 to 1.4 |
| V4.5 (all four) vs V3 | 13 | 15 | 0.85 | -1.4 to 1.1 |
| V4.4 + left together vs V4.4 | 1 | 5 | 0.22 | -1.1 to 0.1 |
| V4.4 + departure memory vs V4.4 | 3 | 3 | 1 | -0.6 to 0.6 |
| V4.4 + tighter empty slot vs V4.4 | 0 | 0 | 1 | 0.0 to 0.0 |
| V4.4 + goalkeeper rule vs V4.4 | 9 | 8 | 1 | -0.8 to 1.1 |
| V4.5 (all four) vs V4.4 | 11 | 15 | 0.56 | -1.6 to 0.7 |

Close exit point (truth's predicted spot within 5 m, not the quick match): 213, V3 right 203.

| version | overruled (broke) | fixed |
| --- | ---: | ---: |
| V4.4 | 1 | 1 |
| V4.4 + left together | 1 | 1 |
| V4.4 + departure memory | 2 | 1 |
| V4.4 + tighter empty slot | 1 | 1 |
| V4.4 + goalkeeper rule | 3 | 1 |
| V4.5 (all four) | 4 | 1 |

## VALIDATION (229 re-entries; hard 182; group 65; held 14; crowded 64)

| method | top-1 | 95 % CI | top-3 | hard | group | held | moving | crowded | not crowded |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 22.4 | 20.1–24.8 | 57.5 | 20.9 | 11.4 | 17.6 | 22.7 | 28.9 | 19.9 |
| Last seen | 68.6 | 62.4–74.7 | 88.2 | 65.4 | 44.6 | 64.3 | 68.8 | 70.3 | 67.9 |
| V3 | 83.4 | 78.6–88.2 | 90.8 | 80.8 | 72.3 | 78.6 | 83.7 | 81.2 | 84.2 |
| V4.4 | 84.3 | 79.0–88.6 | 91.7 | 81.9 | 72.3 | 78.6 | 84.7 | 81.2 | 85.5 |
| V4.4 + left together | 85.6 | 80.8–90.0 | 92.6 | 83.5 | 76.9 | 78.6 | 86.0 | 81.2 | 87.3 |
| V4.4 + departure memory | 84.7 | 79.9–89.1 | 91.3 | 82.4 | 73.8 | 78.6 | 85.1 | 82.8 | 85.5 |
| V4.4 + tighter empty slot | 84.3 | 79.0–88.6 | 91.7 | 81.9 | 72.3 | 78.6 | 84.7 | 81.2 | 85.5 |
| V4.4 + goalkeeper rule | 84.3 | 79.0–88.6 | 92.1 | 81.9 | 72.3 | 78.6 | 84.7 | 82.8 | 84.8 |
| V4.5 (all four) | 85.6 | 80.8–90.0 | 92.6 | 83.5 | 78.5 | 78.6 | 86.0 | 84.4 | 86.1 |

| time away | n | Random | Last seen | V3 | V4.4 | V4.4 + left together | V4.4 + departure memory | V4.4 + tighter empty slot | V4.4 + goalkeeper rule | V4.5 (all four) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| < 1 s | 20 | 32.3 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| 1-2 s | 36 | 18.1 | 91.7 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| 2-5 s | 47 | 25.2 | 85.1 | 97.9 | 97.9 | 97.9 | 97.9 | 97.9 | 97.9 | 97.9 |
| 5-10 s | 28 | 25.1 | 85.7 | 96.4 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 96.4 |
| 10-20 s | 53 | 17.5 | 41.5 | 60.4 | 62.3 | 64.2 | 64.2 | 62.3 | 60.4 | 64.2 |
| 20-30 s | 33 | 19.6 | 33.3 | 66.7 | 66.7 | 72.7 | 66.7 | 66.7 | 66.7 | 72.7 |
| > 30 s | 12 | 31.7 | 58.3 | 66.7 | 66.7 | 66.7 | 66.7 | 66.7 | 75.0 | 75.0 |

| comparison | only first right | only second right | p | 95 % CI of the difference (points) |
| --- | ---: | ---: | ---: | --- |
| V4.4 vs V3 | 2 | 0 | 0.5 | 0.0 to 2.2 |
| V4.4 + left together vs V3 | 5 | 0 | 0.062 | 0.4 to 4.4 |
| V4.4 + departure memory vs V3 | 3 | 0 | 0.25 | 0.0 to 3.1 |
| V4.4 + tighter empty slot vs V3 | 2 | 0 | 0.5 | 0.0 to 2.2 |
| V4.4 + goalkeeper rule vs V3 | 3 | 1 | 0.62 | -0.9 to 2.6 |
| V4.5 (all four) vs V3 | 7 | 2 | 0.18 | 0.0 to 4.8 |
| V4.4 + left together vs V4.4 | 3 | 0 | 0.25 | 0.0 to 3.1 |
| V4.4 + departure memory vs V4.4 | 1 | 0 | 1 | 0.0 to 1.3 |
| V4.4 + tighter empty slot vs V4.4 | 0 | 0 | 1 | 0.0 to 0.0 |
| V4.4 + goalkeeper rule vs V4.4 | 1 | 1 | 1 | -1.3 to 1.3 |
| V4.5 (all four) vs V4.4 | 5 | 2 | 0.45 | -0.9 to 3.5 |

Close exit point (truth's predicted spot within 5 m, not the quick match): 62, V3 right 55.

| version | overruled (broke) | fixed |
| --- | ---: | ---: |
| V4.4 | 0 | 0 |
| V4.4 + left together | 0 | 0 |
| V4.4 + departure memory | 0 | 1 |
| V4.4 + tighter empty slot | 0 | 0 |
| V4.4 + goalkeeper rule | 1 | 0 |
| V4.5 (all four) | 2 | 1 |

## Failure scenarios (test): accuracy, and fixed / broke vs V4.4

| scenario | n | V3 | V4.4 | + left together | + memory | + tight slot | + goalkeeper | V4.5 |
| --- | ---: | ---: | ---: | --- | --- | --- | --- | --- |
| neighbour pair | 443 | 83.5 | 84.2 | 83.3 (+1/−5) | 83.5 (+0/−3) | 84.2 (+0/−0) | 83.5 (+3/−6) | 81.9 (+3/−13) |
| build-up / settled play | 340 | 89.1 | 89.1 | 88.5 (+0/−2) | 89.1 (+0/−0) | 89.1 (+0/−0) | 88.5 (+2/−4) | 87.9 (+2/−6) |
| long absence, many in reach | 109 | 65.1 | 66.1 | 62.4 (+0/−4) | 67.0 (+3/−2) | 66.1 (+0/−0) | 69.7 (+5/−1) | 64.2 (+6/−8) |
| crowded box | 227 | 85.0 | 85.5 | 84.6 (+0/−2) | 85.0 (+2/−3) | 85.5 (+0/−0) | 86.3 (+3/−1) | 85.0 (+5/−6) |
| set-piece-like (players still) | 235 | 87.2 | 87.7 | 87.2 (+0/−1) | 87.2 (+2/−3) | 87.7 (+0/−0) | 88.1 (+2/−1) | 87.2 (+4/−5) |
| group entry | 113 | 76.1 | 78.8 | 75.2 (+1/−5) | 76.1 (+0/−3) | 78.8 (+0/−0) | 77.9 (+1/−2) | 70.8 (+1/−10) |
| switch of play | 188 | 89.9 | 90.4 | 89.9 (+1/−2) | 90.4 (+0/−0) | 90.4 (+0/−0) | 90.4 (+2/−2) | 89.9 (+2/−3) |
| same spot | 68 | 76.5 | 76.5 | 75.0 (+0/−1) | 76.5 (+0/−0) | 76.5 (+0/−0) | 76.5 (+0/−0) | 75.0 (+0/−1) |
| counter-attack / transition | 68 | 89.7 | 89.7 | 89.7 (+0/−0) | 91.2 (+1/−0) | 89.7 (+0/−0) | 92.6 (+3/−1) | 92.6 (+3/−1) |
| thin data | 70 | 88.6 | 90.0 | 90.0 (+0/−0) | 88.6 (+0/−1) | 90.0 (+0/−0) | 90.0 (+0/−0) | 88.6 (+0/−1) |
| camera held | 31 | 83.9 | 83.9 | 83.9 (+0/−0) | 83.9 (+0/−0) | 83.9 (+0/−0) | 83.9 (+0/−0) | 83.9 (+0/−0) |

## Chained mode (test; the system keeps its own names)

| measure | V4.4 | V4.5 |
| --- | ---: | ---: |
| top1 | 18.3 | 27.8 |
| ci | [15.8, 20.9] | [24.9, 30.9] |
| top3 | 40.4 | 44.5 |
| truth_not_in_candidates_pct | 43.2 | 40.9 |
| misnamed_on_screen_mean_pct | 77.6 | 67.0 |
| misnamed_on_screen_last_5min_pct | 87.2 | 75.4 |
| wrong_runs | 79 | 135 |
| mean_wrong_run | 8.59 | 4.44 |
| longest_wrong_run | 63 | 39 |
| recovery_pct | 11.5 | 22.4 |
