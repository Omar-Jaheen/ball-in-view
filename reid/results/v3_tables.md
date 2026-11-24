# reid V2 vs V3 (match 3812, period 1, independent scoring)

Checks: V3's code with t_cap = 0 and absolute heatmaps gives V2's answers: **True**. V1 re-run gives the same answers: **True**. V2 top-1 before: 81.2.

## Chosen settings (validation only)

170 validation re-entries, 5504 settings tried.

| method | variant | t_cap | window | cell | w_max | t_half | speed | a | T | validation top-1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---: |
| V2 | abs | 0.0 | 1.0 | 5.0 | 0.25 | 15.0 | 2.0 | 5.0 | 2.0 | 76.5 |
| V2 + fix A (exit direction) | abs | 3.0 | 0.5 | 5.0 | 0.25 | 15.0 | 2.0 | 5.0 | 2.0 | 78.8 |
| V2 + fix B (relative heatmaps) | rel_xy | 0.0 | 1.0 | 3.0 | 1.0 | 60.0 | 2.0 | 5.0 | 2.0 | 72.4 |
| V3 (both fixes) | rel_xy | 3.0 | 0.5 | 5.0 | 0.25 | 60.0 | 2.0 | 5.0 | 2.0 | 77.1 |
| Extra: validation's free pick | abs | 5.0 | 0.5 | 10.0 | 0.25 | 15.0 | 2.0 | 5.0 | 2.0 | 79.4 |

Best validation top-1 per heatmap variant (t_cap = 0): absolute (V2) 76.5, relative in x and y 72.4, relative in x only 71.8

## Setting (a) team known

709 test re-entries. Hard = the 550 events V1's quick match does not decide (same events for every method).

| Method | top-1 | top-3 | hard top-1 | hard top-3 |
| --- | ---: | ---: | ---: | ---: |
| Random | 24.9 | 63.3 | 24.2 | 62.1 |
| Last seen | 76.3 | 95.2 | 71.5 | 94.0 |
| V1 | 56.0 | 87.2 | 45.5 | 83.8 |
| V2 | 81.2 | 95.8 | 77.8 | 94.7 |
| V2 + fix A (exit direction) | 84.2 | 96.3 | 80.7 | 95.5 |
| V2 + fix B (relative heatmaps) | 81.9 | 96.8 | 78.2 | 96.0 |
| V3 (both fixes) | 87.6 | 97.7 | 84.9 | 97.3 |
| Extra: validation's free pick | 85.2 | 97.3 | 81.6 | 96.7 |

Same events, two methods (only the first right / only the second right, exact p):

| comparison | only first right | only second right | p |
| --- | ---: | ---: | ---: |
| V3 vs V2 | 73 | 28 | < 0.0001 |
| V3 vs V2 + A (does fix B add on top of fix A?) | 55 | 31 | 0.013 |
| V2 + A vs V2 | 27 | 6 | 0.0003 |
| V2 + B vs V2 | 59 | 54 | 0.71 |
| free pick vs V2 | 47 | 19 | 0.0008 |
| V3 vs last seen | 94 | 14 | < 0.0001 |

By time away, top-1 %:

| time away | n | Random | Last seen | V1 | V2 | V2 + fix A (exit direction) | V2 + fix B (relative heatmaps) | V3 (both fixes) | Extra: validation's free pick |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| < 1 s | 108 | 23.7 | 100.0 | 70.4 | 99.1 | 99.1 | 99.1 | 99.1 | 99.1 |
| 1-5 s | 253 | 24.4 | 87.7 | 58.1 | 90.5 | 97.2 | 91.3 | 96.8 | 97.2 |
| 5-30 s | 280 | 24.3 | 62.9 | 48.2 | 70.7 | 72.1 | 71.1 | 77.9 | 75.4 |
| > 30 s | 68 | 31.0 | 51.5 | 57.4 | 61.8 | 61.8 | 64.7 | 75.0 | 58.8 |

Group entries and camera, top-1 %:

| events | n | Random | Last seen | V1 | V2 | V2 + fix A (exit direction) | V2 + fix B (relative heatmaps) | V3 (both fixes) | Extra: validation's free pick |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| group entries | 80 | 16.5 | 61.3 | 35.0 | 73.8 | 77.5 | 68.8 | 75.0 | 81.2 |
| camera held | 81 | 24.4 | 63.0 | 45.7 | 60.5 | 63.0 | 64.2 | 76.5 | 63.0 |
| camera moving | 628 | 24.9 | 78.0 | 57.3 | 83.9 | 86.9 | 84.2 | 89.0 | 88.1 |

Quick match:

| method | decided | decided % | right when decided % |
| --- | ---: | ---: | ---: |
| V2 | 194 | 27.4 | 95.9 |
| V2 + fix A (exit direction) | 205 | 28.9 | 97.6 |
| V3 (both fixes) | 205 | 28.9 | 97.6 |

Neighbour-pair mix-ups (top-1 guesses that swap the two, both directions):

| pair | events of either | V1 | V2 | V2 + A | V2 + B | V3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sabaly / Koulibaly | 61 | 10 | 5 | 4 | 1 | 1 |
| Koulibaly / Cissé | 60 | 10 | 5 | 4 | 1 | 1 |
| Kouyaté / N. Mendy (CM) | 67 | 5 | 5 | 3 | 2 | 1 |
| Blind / de Jong | 83 | 10 | 7 | 5 | 4 | 2 |
| Gakpo / Dumfries | 62 | 4 | 4 | 3 | 1 | 1 |

## Appendix: setting (b) team unknown

709 test re-entries. Hard = the 595 events V1's quick match does not decide (same events for every method).

| Method | top-1 | top-3 | hard top-1 | hard top-3 |
| --- | ---: | ---: | ---: | ---: |
| Random | 12.4 | 36.3 | 12.1 | 35.6 |
| Last seen | 65.3 | 87.7 | 62.2 | 86.1 |
| V1 | 41.3 | 68.7 | 33.6 | 64.4 |
| V2 | 70.8 | 89.3 | 68.2 | 88.2 |
| V2 + fix A (exit direction) | 75.3 | 90.7 | 72.4 | 89.6 |
| V2 + fix B (relative heatmaps) | 70.1 | 90.7 | 67.1 | 89.4 |
| V3 (both fixes) | 77.0 | 93.1 | 74.3 | 92.3 |
| Extra: validation's free pick | 74.0 | 91.8 | 70.9 | 90.6 |

Same events, two methods (only the first right / only the second right, exact p):

| comparison | only first right | only second right | p |
| --- | ---: | ---: | ---: |
| V3 vs V2 | 90 | 46 | 0.0002 |
| V3 vs V2 + A (does fix B add on top of fix A?) | 62 | 50 | 0.3 |
| V2 + A vs V2 | 40 | 8 | < 0.0001 |
| V2 + B vs V2 | 62 | 67 | 0.72 |
| free pick vs V2 | 54 | 31 | 0.017 |
| V3 vs last seen | 116 | 33 | < 0.0001 |

By time away, top-1 %:

| time away | n | Random | Last seen | V1 | V2 | V2 + fix A (exit direction) | V2 + fix B (relative heatmaps) | V3 (both fixes) | Extra: validation's free pick |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| < 1 s | 108 | 11.5 | 99.1 | 55.6 | 98.1 | 99.1 | 98.1 | 98.1 | 99.1 |
| 1-5 s | 253 | 12.2 | 77.1 | 42.7 | 81.8 | 92.1 | 83.0 | 91.7 | 90.9 |
| 5-30 s | 280 | 12.4 | 47.5 | 34.3 | 56.1 | 57.5 | 52.9 | 60.4 | 55.7 |
| > 30 s | 68 | 14.3 | 41.2 | 42.6 | 47.1 | 48.5 | 48.5 | 57.4 | 47.1 |

Group entries and camera, top-1 %:

| events | n | Random | Last seen | V1 | V2 | V2 + fix A (exit direction) | V2 + fix B (relative heatmaps) | V3 (both fixes) | Extra: validation's free pick |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| group entries | 132 | 8.6 | 56.8 | 22.7 | 62.1 | 64.4 | 61.4 | 65.9 | 62.9 |
| camera held | 81 | 11.3 | 45.7 | 30.9 | 39.5 | 46.9 | 45.7 | 63.0 | 45.7 |
| camera moving | 628 | 12.5 | 67.8 | 42.7 | 74.8 | 79.0 | 73.2 | 78.8 | 77.7 |

Quick match:

| method | decided | decided % | right when decided % |
| --- | ---: | ---: | ---: |
| V2 | 199 | 28.1 | 92.0 |
| V2 + fix A (exit direction) | 211 | 29.8 | 94.8 |
| V3 (both fixes) | 211 | 29.8 | 94.3 |

Neighbour-pair mix-ups (top-1 guesses that swap the two, both directions):

| pair | events of either | V1 | V2 | V2 + A | V2 + B | V3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sabaly / Koulibaly | 61 | 9 | 3 | 2 | 0 | 0 |
| Koulibaly / Cissé | 60 | 5 | 4 | 3 | 0 | 0 |
| Kouyaté / N. Mendy (CM) | 67 | 4 | 3 | 2 | 0 | 1 |
| Blind / de Jong | 83 | 7 | 4 | 6 | 4 | 2 |
| Gakpo / Dumfries | 62 | 1 | 2 | 1 | 0 | 0 |

## Heatmap overlap of the neighbour pairs (1 = same map, 0 = no overlap; 5 m cells)

| pair | absolute | relative x and y | relative x only |
| --- | ---: | ---: | ---: |
| Sabaly / Koulibaly | 0.662 | 0.506 | 0.632 |
| Koulibaly / Cissé | 0.687 | 0.554 | 0.709 |
| Kouyaté / N. Mendy (CM) | 0.738 | 0.624 | 0.8 |
| Blind / de Jong | 0.661 | 0.685 | 0.766 |
| Gakpo / Dumfries | 0.591 | 0.693 | 0.731 |

## Team-centre diagnostic (never used by the model)

Rough centre vs true centre: median error 1.9 m (90 % of the time under 8.2 m); along the pitch only 1.2 m; test part 2.8 m. On average 10.0 points in the picture, 6.6 of them on screen.
