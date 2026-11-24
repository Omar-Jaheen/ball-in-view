# reid V1 vs V2 (match 3812, period 1)

Test frames 60393-86275. V1 re-run with its own code gives the same answers in the V2 runner: **True**.

## Chosen V2 settings (validation only)

170 validation re-entries, 4320 settings tried.

| setting | value |
| --- | ---: |
| speed | 2 |
| a | 5 |
| w_max | 0.25 |
| t_half | 15 |
| cell | 5 |
| T | 2 |

Validation top-1: V2 76.5, last seen 67.1, V1 58.2, random 24.8.

## Setting (a) team known

709 test re-entries, 5.32 candidates on average.

| Method | top-1 | top-3 | hard (V1) top-1 | hard (V1) top-3 | chained top-1 | chained top-3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 24.9 | 63.3 | 24.2 | 62.1 | 9.4 | 27.0 |
| Last seen | 76.3 | 95.2 | 71.5 | 94.0 | 13.4 | 28.1 |
| V1 pipeline | 56.0 | 87.2 | 45.5 | 83.8 | 23.4 | 46.1 |
| V1 + fix 1 (distance-first score) | 79.5 | 95.8 | 75.8 | 94.7 | 22.3 | 40.8 |
| V1 + fix 2 (better quick match) | 62.2 | 89.6 | 55.8 | 87.3 | 24.8 | 46.1 |
| V1 + fix 3 (group entries) | 56.0 | 87.2 | 45.8 | 83.8 | 22.4 | 45.1 |
| V2 full | 81.2 | 95.8 | 77.8 | 94.7 | 21.0 | 43.4 |
| V2 without fix 1 | 62.6 | 89.6 | 56.4 | 87.3 | 25.5 | 45.7 |
| V2 without fix 2 | 81.2 | 95.9 | 78.0 | 94.9 | 27.4 | 45.6 |
| V2 without fix 3 | 80.0 | 95.8 | 76.2 | 94.7 | 21.6 | 42.2 |

Hard (V1) = the 550 events V1's quick match does not decide. Hard (V2) = the 515 events V2's quick match does not decide:

| Method | hard (V2) top-1 | hard (V2) top-3 |
| --- | ---: | ---: |
| Random | 25.2 | 63.8 |
| Last seen | 68.9 | 93.8 |
| V1 pipeline | 51.8 | 86.4 |
| V1 + fix 1 (distance-first score) | 73.6 | 94.6 |
| V1 + fix 2 (better quick match) | 49.3 | 86.0 |
| V1 + fix 3 (group entries) | 52.0 | 86.4 |
| V2 full | 75.7 | 94.6 |
| V2 without fix 1 | 49.7 | 86.0 |
| V2 without fix 2 | 75.5 | 94.6 |
| V2 without fix 3 | 73.8 | 94.6 |

By time away, top-1 %:

| time away | n | Random | Last seen | V1 pipeline | V1 + fix 1 (distance-first score) | V1 + fix 2 (better quick match) | V1 + fix 3 (group entries) | V2 full | V2 without fix 1 | V2 without fix 2 | V2 without fix 3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| < 1 s | 108 | 23.7 | 100.0 | 70.4 | 99.1 | 100.0 | 70.4 | 99.1 | 100.0 | 100.0 | 100.0 |
| 1-5 s | 253 | 24.4 | 87.7 | 58.1 | 90.5 | 62.1 | 57.3 | 90.5 | 62.1 | 90.5 | 90.1 |
| 5-30 s | 280 | 24.3 | 62.9 | 48.2 | 66.8 | 48.9 | 48.9 | 70.7 | 50.0 | 70.4 | 67.9 |
| > 30 s | 68 | 31.0 | 51.5 | 57.4 | 60.3 | 57.4 | 57.4 | 61.8 | 57.4 | 61.8 | 60.3 |

Group entries (2+ same-team players entering on one frame) and camera, top-1 %:

| events | n | Random | Last seen | V1 pipeline | V1 + fix 1 (distance-first score) | V1 + fix 2 (better quick match) | V1 + fix 3 (group entries) | V2 full | V2 without fix 1 | V2 without fix 2 | V2 without fix 3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| group entries | 80 | 16.5 | 61.3 | 35.0 | 61.3 | 48.8 | 35.0 | 73.8 | 52.5 | 76.2 | 62.5 |
| single entries | 629 | 25.9 | 78.2 | 58.7 | 81.9 | 63.9 | 58.7 | 82.2 | 63.9 | 81.9 | 82.2 |
| camera held | 81 | 24.4 | 63.0 | 45.7 | 59.3 | 46.9 | 45.7 | 60.5 | 46.9 | 59.3 | 60.5 |
| camera moving | 628 | 24.9 | 78.0 | 57.3 | 82.2 | 64.2 | 57.3 | 83.9 | 64.6 | 84.1 | 82.5 |

Quick match:

| | rule | decided | decided % | right when decided % | wrong when decided |
| --- | --- | ---: | ---: | ---: | ---: |
| V1 | V1 (8 m/s, T = 3 s, exactly one fit) | 159 | 22.4 | 92.5 | 12 |
| V2 | V2 (2 m/s, T = 2 s, closest fit) | 194 | 27.4 | 95.9 | 8 |

Chained mode (the system keeps its own names):

| Method | top-1 | top-3 | truth believed in camera % | wrong runs | mean run | longest run | right after a wrong % | misnamed on screen % (mean) | last 5 min % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 9.4 | 27.0 | 48.5 | 72 | 8.79 | 41 | 11.2 | 85.1 | 91.0 |
| Last seen | 13.4 | 28.1 | 50.4 | 82 | 7.49 | 71 | 13.2 | 83.3 | 94.1 |
| V1 pipeline | 23.4 | 46.1 | 42.3 | 127 | 4.28 | 25 | 23.4 | 70.9 | 75.2 |
| V1 + fix 1 (distance-first score) | 22.3 | 40.8 | 44.0 | 122 | 4.52 | 50 | 22.0 | 75.5 | 87.8 |
| V1 + fix 2 (better quick match) | 24.8 | 46.1 | 42.6 | 132 | 4.04 | 25 | 24.6 | 70.7 | 81.2 |
| V1 + fix 3 (group entries) | 22.4 | 45.1 | 43.3 | 122 | 4.51 | 25 | 22.2 | 71.8 | 78.0 |
| V2 full | 21.0 | 43.4 | 44.4 | 107 | 5.23 | 45 | 19.0 | 71.8 | 82.1 |
| V2 without fix 1 | 25.5 | 45.7 | 42.7 | 137 | 3.85 | 44 | 25.8 | 70.4 | 82.1 |
| V2 without fix 2 | 27.4 | 45.6 | 41.6 | 136 | 3.79 | 16 | 26.3 | 67.4 | 71.7 |
| V2 without fix 3 | 21.6 | 42.2 | 44.1 | 115 | 4.83 | 32 | 20.5 | 74.3 | 87.1 |

## Appendix: setting (b) team unknown

709 test re-entries, 10.28 candidates on average.

| Method | top-1 | top-3 | hard (V1) top-1 | hard (V1) top-3 | chained top-1 | chained top-3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 12.4 | 36.3 | 12.1 | 35.6 | 4.7 | 14.1 |
| Last seen | 65.3 | 87.7 | 62.2 | 86.1 | 5.5 | 15.4 |
| V1 pipeline | 41.3 | 68.7 | 33.6 | 64.4 | 12.7 | 31.2 |
| V1 + fix 1 (distance-first score) | 68.4 | 88.9 | 65.9 | 87.9 | 15.5 | 31.6 |
| V1 + fix 2 (better quick match) | 50.9 | 74.8 | 47.2 | 72.3 | 15.2 | 33.4 |
| V1 + fix 3 (group entries) | 40.5 | 68.7 | 32.8 | 64.4 | 15.0 | 32.4 |
| V2 full | 70.8 | 89.3 | 68.2 | 88.2 | 11.0 | 26.4 |
| V2 without fix 1 | 50.4 | 74.8 | 46.6 | 72.3 | 15.8 | 33.0 |
| V2 without fix 2 | 70.2 | 89.1 | 68.2 | 88.2 | 11.8 | 27.4 |
| V2 without fix 3 | 69.1 | 89.0 | 66.6 | 88.1 | 12.6 | 25.8 |

Hard (V1) = the 595 events V1's quick match does not decide. Hard (V2) = the 510 events V2's quick match does not decide:

| Method | hard (V2) top-1 | hard (V2) top-3 |
| --- | ---: | ---: |
| Random | 12.6 | 36.9 |
| Last seen | 55.5 | 84.3 |
| V1 pipeline | 37.5 | 67.1 |
| V1 + fix 1 (distance-first score) | 60.0 | 86.1 |
| V1 + fix 2 (better quick match) | 34.9 | 66.3 |
| V1 + fix 3 (group entries) | 37.3 | 67.1 |
| V2 full | 62.5 | 86.5 |
| V2 without fix 1 | 34.7 | 66.3 |
| V2 without fix 2 | 62.0 | 86.3 |
| V2 without fix 3 | 60.2 | 86.1 |

By time away, top-1 %:

| time away | n | Random | Last seen | V1 pipeline | V1 + fix 1 (distance-first score) | V1 + fix 2 (better quick match) | V1 + fix 3 (group entries) | V2 full | V2 without fix 1 | V2 without fix 2 | V2 without fix 3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| < 1 s | 108 | 11.5 | 99.1 | 55.6 | 97.2 | 99.1 | 53.7 | 98.1 | 97.2 | 99.1 | 99.1 |
| 1-5 s | 253 | 12.2 | 77.1 | 42.7 | 80.2 | 50.2 | 40.7 | 81.8 | 49.4 | 80.2 | 81.0 |
| 5-30 s | 280 | 12.4 | 47.5 | 34.3 | 52.1 | 35.0 | 34.6 | 56.1 | 35.0 | 55.7 | 52.5 |
| > 30 s | 68 | 14.3 | 41.2 | 42.6 | 45.6 | 42.6 | 42.6 | 47.1 | 42.6 | 47.1 | 45.6 |

Group entries (2+ same-team players entering on one frame) and camera, top-1 %:

| events | n | Random | Last seen | V1 pipeline | V1 + fix 1 (distance-first score) | V1 + fix 2 (better quick match) | V1 + fix 3 (group entries) | V2 full | V2 without fix 1 | V2 without fix 2 | V2 without fix 3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| group entries | 132 | 8.6 | 56.8 | 22.7 | 51.5 | 41.7 | 18.2 | 62.1 | 38.6 | 61.4 | 53.0 |
| single entries | 577 | 13.2 | 67.2 | 45.6 | 72.3 | 53.0 | 45.6 | 72.8 | 53.0 | 72.3 | 72.8 |
| camera held | 81 | 11.3 | 45.7 | 30.9 | 38.3 | 32.1 | 30.9 | 39.5 | 32.1 | 38.3 | 39.5 |
| camera moving | 628 | 12.5 | 67.8 | 42.7 | 72.3 | 53.3 | 41.7 | 74.8 | 52.7 | 74.4 | 72.9 |

Quick match:

| | rule | decided | decided % | right when decided % | wrong when decided |
| --- | --- | ---: | ---: | ---: | ---: |
| V1 | V1 (8 m/s, T = 3 s, exactly one fit) | 114 | 16.1 | 81.6 | 21 |
| V2 | V2 (2 m/s, T = 2 s, closest fit) | 199 | 28.1 | 92.0 | 16 |

Chained mode (the system keeps its own names):

| Method | top-1 | top-3 | truth believed in camera % | wrong runs | mean run | longest run | right after a wrong % | misnamed on screen % (mean) | last 5 min % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 4.7 | 14.1 | 46.7 | 35 | 19.23 | 58 | 5.1 | 91.2 | 92.8 |
| Last seen | 5.5 | 15.4 | 50.5 | 33 | 20.3 | 125 | 4.8 | 90.9 | 99.2 |
| V1 pipeline | 12.7 | 31.2 | 44.9 | 79 | 7.84 | 58 | 12.6 | 82.4 | 92.0 |
| V1 + fix 1 (distance-first score) | 15.5 | 31.6 | 42.9 | 91 | 6.58 | 80 | 15.1 | 80.3 | 86.0 |
| V1 + fix 2 (better quick match) | 15.2 | 33.4 | 43.4 | 89 | 6.75 | 38 | 14.7 | 78.5 | 88.7 |
| V1 + fix 3 (group entries) | 15.0 | 32.4 | 45.0 | 89 | 6.78 | 40 | 14.6 | 80.4 | 88.4 |
| V2 full | 11.0 | 26.4 | 47.7 | 66 | 9.56 | 69 | 10.3 | 83.2 | 91.2 |
| V2 without fix 1 | 15.8 | 33.0 | 45.6 | 89 | 6.71 | 46 | 14.8 | 78.2 | 90.3 |
| V2 without fix 2 | 11.8 | 27.4 | 48.5 | 70 | 8.93 | 39 | 11.1 | 82.7 | 90.8 |
| V2 without fix 3 | 12.6 | 25.8 | 49.2 | 73 | 8.49 | 69 | 11.6 | 81.0 | 91.6 |
