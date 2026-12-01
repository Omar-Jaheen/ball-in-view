# V4.3 vs V3 and V4.2 (fixed camera, independent scoring)

## Learned roles and structural partners (test maps: frames 0-70 %)

| player | team | roster (check only) | learned role | forward m | left m | flank triangle | line neighbours | direct opponents |
| --- | --- | --- | --- | ---: | ---: | --- | --- | --- |
| Koulibaly (3) | home | RCB | defence, right inside | -11.7 | -4.8 | Kouyaté (8), Sabaly (21) | Cissé (4) | Bergwijn (7), Janssen (18) |
| Cissé (4) | home | LCB | defence, left inside | -11.8 | 4.5 | Mendy (6), Diallo (22) | Koulibaly (3) | Janssen (18), Gakpo (8) |
| Gueye (5) | home | AM | attack, centre | 8.5 | 2.1 | Mendy (6), Kouyaté (8) | Sarr (18), Dia (9) | Berghuis (11), Jong (21) |
| Mendy (6) | home | CM | midfield, left inside | -2.6 | 3.7 | Gueye (5), Sarr (18) | Diallo (22), Kouyaté (8) | Gakpo (8), Janssen (18) |
| Kouyaté (8) | home | CM | midfield, right inside | -0.7 | -6.5 | Diatta (15), Dia (9) | Mendy (6), Sabaly (21) | Bergwijn (7), Jong (21) |
| Dia (9) | home | CF | attack, centre | 13.4 | 1.4 | Kouyaté (8), Mendy (6) | Gueye (5), Diatta (15) | Dijk (4), Berghuis (11) |
| Diatta (15) | home | RW | attack, right wing | 7.9 | -13.8 | Kouyaté (8), Sabaly (21) | Dia (9) | Blind (17), Jong (21) |
| Mendy (16) | home | GK | goalkeeper | -23.2 | -0.8 | Cissé (4), Koulibaly (3) |  | Janssen (18), Bergwijn (7) |
| Sarr (18) | home | LW | attack, left wing | 7.3 | 14.3 | Mendy (6), Diallo (22) | Gueye (5) | Ligt (3), Dumfries (22) |
| Sabaly (21) | home | RB | midfield, right wing | -5.1 | -15.1 | Diatta (15), Koulibaly (3) | Kouyaté (8) | Bergwijn (7), Blind (17) |
| Diallo (22) | home | LB | midfield, left wing | -6.2 | 16.8 | Cissé (4), Sarr (18) | Mendy (6) | Janssen (18), Dumfries (22) |
| Ligt (3) | away | RCB | defence, right wing | -6.4 | -10.9 | Berghuis (11), Dumfries (22) | Dijk (4) | Sarr (18), Dia (9) |
| Dijk (4) | away | MCB | defence, centre | -10.7 | -2.4 | Berghuis (11), Jong (21) | Aké (5), Ligt (3) | Dia (9), Gueye (5) |
| Aké (5) | away | LCB | defence, left wing | -10.8 | 9.7 | Jong (21), Blind (17) | Dijk (4) | Dia (9), Diatta (15) |
| Bergwijn (7) | away | CF | attack, left inside | 13.3 | 7.6 | Jong (21), Blind (17) | Janssen (18) | Kouyaté (8), Koulibaly (3) |
| Gakpo (8) | away | AM | attack, right inside | 7.4 | -4.2 | Berghuis (11), Dumfries (22) | Janssen (18) | Mendy (6), Gueye (5) |
| Berghuis (11) | away | CM | midfield, right inside | -1.4 | -4.0 | Gakpo (8), Dijk (4) | Jong (21), Dumfries (22) | Gueye (5), Dia (9) |
| Blind (17) | away | LWB | midfield, left wing | -2.8 | 16.8 | Aké (5), Bergwijn (7) | Jong (21) | Diatta (15), Kouyaté (8) |
| Janssen (18) | away | CF | attack, centre | 14.1 | -3.5 | Berghuis (11), Jong (21) | Bergwijn (7), Gakpo (8) | Cissé (4), Mendy (6) |
| Jong (21) | away | CM | midfield, left inside | -2.2 | 7.2 | Aké (5), Dijk (4) | Blind (17), Berghuis (11) | Diatta (15), Gueye (5) |
| Dumfries (22) | away | RWB | midfield, right wing | 1.9 | -15.8 | Ligt (3), Gakpo (8) | Berghuis (11) | Sarr (18), Diallo (22) |
| Noppert (23) | away | GK | goalkeeper | -22.2 | -0.5 | Dijk (4) |  | Dia (9), Gueye (5) |

## Chosen settings (validation only)

| version | voters | dist | a | b | crowd factor | crowd n | u_max | u_half | validation top-1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V3 | | | | | | | 0 | | 79.5 |
| V4.2 | nearest 5 | | 1 | 0 | 1 | | 2.0 | 15.0 | 81.2 |
| V4.3 | structural | 40.0 | 1 | 1 | 0.0 | 4 | 2.0 | 5.0 | 80.3 |
| V4.2 + structural voters only | structural | 20.0 | 1 | 0 | 1.0 | inf | 2.0 | 30.0 | 79.9 |
| V4.2 + order check | nearest | 30.0 | 1 | 0.25 | 1.0 | inf | 4.0 | 30.0 | 80.3 |
| V4.2 + crowd factor | nearest | 30.0 | 1 | 0 | 0.25 | 8 | 1.0 | 2.0 | 81.7 |

## TEST (831 re-entries; hard 615; group 113; held 31; crowded 227)

| method | top-1 | top-3 | hard | group | held | moving | crowded | not crowded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 23.9 | 61.2 | 23.5 | 15.5 | 25.1 | 23.8 | 26.5 | 22.9 |
| Last seen | 79.7 | 95.5 | 74.6 | 60.2 | 71.0 | 80.0 | 83.7 | 78.1 |
| V3 | 88.8 | 97.2 | 85.7 | 76.1 | 83.9 | 89.0 | 85.0 | 90.2 |
| V4.2 | 89.3 | 97.0 | 86.2 | 75.2 | 87.1 | 89.4 | 84.1 | 91.2 |
| V4.3 | 84.2 | 97.4 | 80.5 | 71.7 | 80.6 | 84.4 | 85.0 | 83.9 |
| V4.2 + structural voters only | 88.8 | 97.0 | 85.9 | 77.9 | 83.9 | 89.0 | 85.0 | 90.2 |
| V4.2 + order check | 87.1 | 96.9 | 83.6 | 75.2 | 77.4 | 87.5 | 81.9 | 89.1 |
| V4.2 + crowd factor | 89.3 | 97.4 | 86.2 | 76.1 | 87.1 | 89.4 | 84.1 | 91.2 |

| time away | n | Random | Last seen | V3 | V4.2 | V4.3 | V4.2 + structural voters only | V4.2 + order check | V4.2 + crowd factor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| < 1 s | 146 | 21.5 | 100.0 | 99.3 | 99.3 | 99.3 | 99.3 | 99.3 | 99.3 |
| 1-2 s | 120 | 22.7 | 97.5 | 99.2 | 99.2 | 99.2 | 99.2 | 99.2 | 99.2 |
| 2-5 s | 206 | 24.5 | 84.5 | 95.1 | 95.1 | 86.9 | 94.7 | 92.2 | 95.1 |
| 5-10 s | 127 | 26.5 | 70.9 | 80.3 | 81.1 | 72.4 | 80.3 | 78.0 | 81.1 |
| 10-20 s | 104 | 22.8 | 64.4 | 82.7 | 81.7 | 75.0 | 80.8 | 76.9 | 82.7 |
| 20-30 s | 65 | 19.1 | 47.7 | 70.8 | 73.8 | 64.6 | 70.8 | 70.8 | 70.8 |
| > 30 s | 63 | 30.9 | 58.7 | 69.8 | 73.0 | 71.4 | 74.6 | 71.4 | 74.6 |

| comparison | only first right | only second right | p |
| --- | ---: | ---: | ---: |
| v43_vs_v3 | 6 | 44 | < 0.0001 |
| v43_vs_v42 | 14 | 56 | < 0.0001 |
| abl_struct_vs_v42 | 10 | 14 | 0.54 |
| abl_order_vs_v42 | 6 | 24 | 0.0014 |
| abl_crowd_vs_v42 | 5 | 5 | 1 |
| v42_vs_v3 | 16 | 12 | 0.57 |

Truth's predicted spot within 5 m (not the quick match): 213, V3 right 203.

| version | broke | fixed |
| --- | ---: | ---: |
| V4.2 | 1 | 2 |
| V4.3 | 17 | 1 |
| V4.2 + structural voters only | 2 | 1 |
| V4.2 + order check | 7 | 2 |
| V4.2 + crowd factor | 1 | 2 |

V4.2: when is the clue on?

| group | n | share % | top-1 | V3 top-1 |
| --- | ---: | ---: | ---: | ---: |
| decided before the clue | 292 | 35.1 | 98.3 | 98.3 |
| off: voters disagree / too few | 146 | 17.6 | 78.1 | 78.1 |
| on, full | 53 | 6.4 | 75.5 | 69.8 |
| on, half | 141 | 17.0 | 78.7 | 78.0 |
| true player away < 5 s (his clue off) | 199 | 23.9 | 95.5 | 95.5 |

V4.3: when is the clue on?

| group | n | share % | top-1 | V3 top-1 |
| --- | ---: | ---: | ---: | ---: |
| decided before the clue | 292 | 35.1 | 98.3 | 98.3 |
| off: voters disagree / too few | 134 | 16.1 | 61.2 | 61.2 |
| on, full | 31 | 3.7 | 80.6 | 93.5 |
| on, full (crowded: factor applied) | 20 | 2.4 | 100.0 | 100.0 |
| on, half | 97 | 11.7 | 72.2 | 89.7 |
| on, half (crowded: factor applied) | 58 | 7.0 | 74.1 | 74.1 |
| true player away < 5 s (his clue off) | 199 | 23.9 | 86.9 | 95.5 |

| pair | V3 | V4.2 | V4.3 | struct | order | crowd |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sabaly / Koulibaly | 1 | 0 | 3 | 1 | 3 | 0 |
| Koulibaly / Cissé | 2 | 2 | 3 | 3 | 2 | 2 |
| Kouyaté / N. Mendy (CM) | 1 | 3 | 4 | 1 | 2 | 3 |
| Blind / de Jong | 3 | 5 | 3 | 3 | 4 | 5 |
| Gakpo / Dumfries | 2 | 2 | 3 | 3 | 2 | 3 |

## VALIDATION (229 re-entries; hard 182; group 65; held 14; crowded 64)

| method | top-1 | top-3 | hard | group | held | moving | crowded | not crowded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 22.4 | 57.5 | 20.9 | 11.4 | 17.6 | 22.7 | 28.9 | 19.9 |
| Last seen | 68.6 | 88.2 | 65.4 | 44.6 | 64.3 | 68.8 | 70.3 | 67.9 |
| V3 | 83.4 | 90.8 | 80.8 | 72.3 | 78.6 | 83.7 | 81.2 | 84.2 |
| V4.2 | 85.2 | 91.3 | 82.4 | 73.8 | 78.6 | 85.6 | 81.2 | 86.7 |
| V4.3 | 83.8 | 93.4 | 81.3 | 70.8 | 85.7 | 83.7 | 81.2 | 84.8 |
| V4.2 + structural voters only | 83.8 | 91.7 | 81.3 | 72.3 | 71.4 | 84.7 | 81.2 | 84.8 |
| V4.2 + order check | 83.0 | 93.0 | 79.7 | 70.8 | 71.4 | 83.7 | 76.6 | 85.5 |
| V4.2 + crowd factor | 86.0 | 92.1 | 83.5 | 73.8 | 78.6 | 86.5 | 82.8 | 87.3 |

| time away | n | Random | Last seen | V3 | V4.2 | V4.3 | V4.2 + structural voters only | V4.2 + order check | V4.2 + crowd factor |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| < 1 s | 20 | 32.3 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| 1-2 s | 36 | 18.1 | 91.7 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| 2-5 s | 47 | 25.2 | 85.1 | 97.9 | 97.9 | 97.9 | 97.9 | 95.7 | 97.9 |
| 5-10 s | 28 | 25.1 | 85.7 | 96.4 | 92.9 | 96.4 | 100.0 | 89.3 | 96.4 |
| 10-20 s | 53 | 17.5 | 41.5 | 60.4 | 67.9 | 64.2 | 60.4 | 66.0 | 69.8 |
| 20-30 s | 33 | 19.6 | 33.3 | 66.7 | 72.7 | 66.7 | 66.7 | 66.7 | 69.7 |
| > 30 s | 12 | 31.7 | 58.3 | 66.7 | 58.3 | 58.3 | 66.7 | 58.3 | 66.7 |

| comparison | only first right | only second right | p |
| --- | ---: | ---: | ---: |
| v43_vs_v3 | 8 | 7 | 1 |
| v43_vs_v42 | 9 | 12 | 0.66 |
| abl_struct_vs_v42 | 6 | 9 | 0.61 |
| abl_order_vs_v42 | 1 | 6 | 0.12 |
| abl_crowd_vs_v42 | 3 | 1 | 0.62 |
| v42_vs_v3 | 10 | 6 | 0.45 |

Truth's predicted spot within 5 m (not the quick match): 62, V3 right 55.

| version | broke | fixed |
| --- | ---: | ---: |
| V4.2 | 1 | 1 |
| V4.3 | 0 | 0 |
| V4.2 + structural voters only | 0 | 0 |
| V4.2 + order check | 1 | 1 |
| V4.2 + crowd factor | 1 | 1 |

V4.2: when is the clue on?

| group | n | share % | top-1 | V3 top-1 |
| --- | ---: | ---: | ---: | ---: |
| decided before the clue | 61 | 26.6 | 100.0 | 100.0 |
| off: voters disagree / too few | 67 | 29.3 | 73.1 | 71.6 |
| on, full | 14 | 6.1 | 64.3 | 78.6 |
| on, half | 42 | 18.3 | 76.2 | 64.3 |
| true player away < 5 s (his clue off) | 45 | 19.7 | 97.8 | 97.8 |

V4.3: when is the clue on?

| group | n | share % | top-1 | V3 top-1 |
| --- | ---: | ---: | ---: | ---: |
| decided before the clue | 61 | 26.6 | 100.0 | 100.0 |
| off: voters disagree / too few | 64 | 27.9 | 62.5 | 64.1 |
| on, full | 11 | 4.8 | 81.8 | 81.8 |
| on, full (crowded: factor applied) | 7 | 3.1 | 85.7 | 85.7 |
| on, half | 21 | 9.2 | 66.7 | 57.1 |
| on, half (crowded: factor applied) | 20 | 8.7 | 90.0 | 90.0 |
| true player away < 5 s (his clue off) | 45 | 19.7 | 97.8 | 97.8 |

| pair | V3 | V4.2 | V4.3 | struct | order | crowd |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sabaly / Koulibaly | 0 | 0 | 1 | 0 | 0 | 0 |
| Koulibaly / Cissé | 0 | 1 | 0 | 0 | 0 | 1 |
| Kouyaté / N. Mendy (CM) | 2 | 1 | 2 | 2 | 2 | 2 |
| Blind / de Jong | 0 | 2 | 0 | 0 | 2 | 0 |
| Gakpo / Dumfries | 0 | 0 | 0 | 0 | 0 | 0 |
