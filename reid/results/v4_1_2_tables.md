# V4.1 and V4.2 vs V3 and V4 (fixed camera, independent scoring)

## Chosen settings (validation only)

| version | settings | validation top-1 |
| --- | --- | ---: |
| V3 | (unchanged) | 79.5 |
| V4.1 | strength on, u_max 0.1, u_half 5.0 s | 80.3 |
| V4.2 | zones 9x4, R 20.0 m, alpha 50.0, min N 100.0, distance weight True, u_max 2.0, u_half 15.0 s | 81.2 |

## TEST (831 re-entries; hard = 615; group = 113; held = 31)

| method | top-1 | top-3 | hard | group | held | moving |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 23.9 | 61.2 | 23.5 | 15.5 | 25.1 | 23.8 |
| Last seen | 79.7 | 95.5 | 74.6 | 60.2 | 71.0 | 80.0 |
| V3 | 88.8 | 97.2 | 85.7 | 76.1 | 83.9 | 89.0 |
| V4 | 87.7 | 98.0 | 84.9 | 80.5 | 74.2 | 88.2 |
| V4.1 (fixed partner clue) | 88.3 | 97.2 | 85.4 | 75.2 | 83.9 | 88.5 |
| V4.2 (zone company) | 89.3 | 97.0 | 86.2 | 75.2 | 87.1 | 89.4 |

| time away | n | Random | Last seen | V3 | V4 | V4.1 (fixed partner clue) | V4.2 (zone company) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| < 1 s | 146 | 21.5 | 100.0 | 99.3 | 99.3 | 99.3 | 99.3 |
| 1-2 s | 120 | 22.7 | 97.5 | 99.2 | 99.2 | 99.2 | 99.2 |
| 2-5 s | 206 | 24.5 | 84.5 | 95.1 | 88.8 | 93.2 | 95.1 |
| 5-10 s | 127 | 26.5 | 70.9 | 80.3 | 79.5 | 78.0 | 81.1 |
| 10-20 s | 104 | 22.8 | 64.4 | 82.7 | 81.7 | 82.7 | 81.7 |
| 20-30 s | 65 | 19.1 | 47.7 | 70.8 | 75.4 | 73.8 | 73.8 |
| > 30 s | 63 | 30.9 | 58.7 | 69.8 | 74.6 | 71.4 | 73.0 |

| comparison | only first right | only second right | p |
| --- | ---: | ---: | ---: |
| v41_vs_v3 | 5 | 9 | 0.42 |
| v42_vs_v3 | 16 | 12 | 0.57 |
| v41_vs_v4 | 28 | 23 | 0.58 |
| v42_vs_v41 | 22 | 14 | 0.24 |
| v4_vs_v3 | 25 | 34 | 0.3 |

Truth's predicted spot within 5 m, not the quick match: 213 re-entries, V3 right 203.

| version | broke (V3 right, version wrong) | fixed |
| --- | ---: | ---: |
| V4 | 16 | 3 |
| V4.1 (fixed partner clue) | 4 | 0 |
| V4.2 (zone company) | 1 | 2 |

V4.1 (fixed partner clue): when is the clue on?

| group | n | share % | version top-1 | V3 top-1 |
| --- | ---: | ---: | ---: | ---: |
| decided before the clue (only candidate / quick match) | 292 | 35.1 | 98.3 | 98.3 |
| off: true player away < 5 s (time gate) | 199 | 23.9 | 93.5 | 95.5 |
| off: voters disagree | 56 | 6.7 | 60.7 | 60.7 |
| on, full (all 3 agree) | 124 | 14.9 | 85.5 | 86.3 |
| on, half (2 agree) | 160 | 19.3 | 75.6 | 75.0 |

V4.2 (zone company): when is the clue on?

| group | n | share % | version top-1 | V3 top-1 |
| --- | ---: | ---: | ---: | ---: |
| decided before the clue (only candidate / quick match) | 292 | 35.1 | 98.3 | 98.3 |
| off: true player away < 5 s (time gate) | 199 | 23.9 | 95.5 | 95.5 |
| off: voters disagree | 146 | 17.6 | 78.1 | 78.1 |
| on, full (all 3 agree) | 53 | 6.4 | 75.5 | 69.8 |
| on, half (2 agree) | 141 | 17.0 | 78.7 | 78.0 |

| pair | V3 | V4 | V4.1 | V4.2 |
| --- | ---: | ---: | ---: | ---: |
| Sabaly / Koulibaly | 1 | 1 | 2 | 0 |
| Koulibaly / Cissé | 2 | 2 | 2 | 2 |
| Kouyaté / N. Mendy (CM) | 1 | 2 | 1 | 3 |
| Blind / de Jong | 3 | 2 | 2 | 5 |
| Gakpo / Dumfries | 2 | 1 | 2 | 2 |

## VALIDATION (229 re-entries; hard = 182; group = 65; held = 14)

| method | top-1 | top-3 | hard | group | held | moving |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 22.4 | 57.5 | 20.9 | 11.4 | 17.6 | 22.7 |
| Last seen | 68.6 | 88.2 | 65.4 | 44.6 | 64.3 | 68.8 |
| V3 | 83.4 | 90.8 | 80.8 | 72.3 | 78.6 | 83.7 |
| V4 | 84.3 | 92.6 | 81.9 | 72.3 | 92.9 | 83.7 |
| V4.1 (fixed partner clue) | 83.8 | 91.7 | 81.3 | 72.3 | 78.6 | 84.2 |
| V4.2 (zone company) | 85.2 | 91.3 | 82.4 | 73.8 | 78.6 | 85.6 |

| time away | n | Random | Last seen | V3 | V4 | V4.1 (fixed partner clue) | V4.2 (zone company) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| < 1 s | 20 | 32.3 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| 1-2 s | 36 | 18.1 | 91.7 | 100.0 | 100.0 | 100.0 | 100.0 |
| 2-5 s | 47 | 25.2 | 85.1 | 97.9 | 97.9 | 95.7 | 97.9 |
| 5-10 s | 28 | 25.1 | 85.7 | 96.4 | 92.9 | 100.0 | 92.9 |
| 10-20 s | 53 | 17.5 | 41.5 | 60.4 | 69.8 | 62.3 | 67.9 |
| 20-30 s | 33 | 19.6 | 33.3 | 66.7 | 63.6 | 66.7 | 72.7 |
| > 30 s | 12 | 31.7 | 58.3 | 66.7 | 58.3 | 66.7 | 58.3 |

| comparison | only first right | only second right | p |
| --- | ---: | ---: | ---: |
| v41_vs_v3 | 2 | 1 | 1 |
| v42_vs_v3 | 10 | 6 | 0.45 |
| v41_vs_v4 | 8 | 9 | 1 |
| v42_vs_v41 | 10 | 7 | 0.63 |
| v4_vs_v3 | 10 | 8 | 0.81 |

Truth's predicted spot within 5 m, not the quick match: 62 re-entries, V3 right 55.

| version | broke (V3 right, version wrong) | fixed |
| --- | ---: | ---: |
| V4 | 1 | 1 |
| V4.1 (fixed partner clue) | 0 | 0 |
| V4.2 (zone company) | 1 | 1 |

V4.1 (fixed partner clue): when is the clue on?

| group | n | share % | version top-1 | V3 top-1 |
| --- | ---: | ---: | ---: | ---: |
| decided before the clue (only candidate / quick match) | 61 | 26.6 | 100.0 | 100.0 |
| off: true player away < 5 s (time gate) | 45 | 19.7 | 95.6 | 97.8 |
| off: voters disagree | 37 | 16.2 | 54.1 | 54.1 |
| on, full (all 3 agree) | 31 | 13.5 | 87.1 | 83.9 |
| on, half (2 agree) | 55 | 24.0 | 74.5 | 72.7 |

V4.2 (zone company): when is the clue on?

| group | n | share % | version top-1 | V3 top-1 |
| --- | ---: | ---: | ---: | ---: |
| decided before the clue (only candidate / quick match) | 61 | 26.6 | 100.0 | 100.0 |
| off: true player away < 5 s (time gate) | 45 | 19.7 | 97.8 | 97.8 |
| off: voters disagree | 67 | 29.3 | 73.1 | 71.6 |
| on, full (all 3 agree) | 14 | 6.1 | 64.3 | 78.6 |
| on, half (2 agree) | 42 | 18.3 | 76.2 | 64.3 |

| pair | V3 | V4 | V4.1 | V4.2 |
| --- | ---: | ---: | ---: | ---: |
| Sabaly / Koulibaly | 0 | 0 | 0 | 0 |
| Koulibaly / Cissé | 0 | 0 | 0 | 1 |
| Kouyaté / N. Mendy (CM) | 2 | 1 | 2 | 1 |
| Blind / de Jong | 0 | 0 | 0 | 2 |
| Gakpo / Dumfries | 0 | 0 | 0 | 0 |

