# reid V4 + camera fix (match 3812, period 1)

## Camera before vs after the fix

| | frozen (before) | fixed (after) |
| --- | ---: | ---: |
| held_pct | 42.0 | 27.0 |
| held_pct_test_part | 44.0 | 27.6 |
| held_stretches | 72 | 102 |
| held_stretches_over_5s | 46 | 39 |
| held_stretches_over_30s | 13 | 4 |
| longest_held_s | 77.5 | 55.3 |
| median_held_s | 14.3 | 3.1 |
| held_minutes_total | 20.1 | 12.9 |
| test re-entries | 709 | 831 |
| test re-entries while held | 81 | 31 |

## V1-V3 before vs after the fix (same settings, top-1 %)

| method | top1 | top3 | hard_top1 | held_top1 | moving_top1 | away < 1 s | away 1-5 s | away 5-30 s | away > 30 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 24.9 → 23.9 | 63.3 → 61.2 | 24.2 → 23.5 | 24.4 → 25.1 | 24.9 → 23.8 | 23.7 → 21.5 | 24.4 → 23.9 | 24.3 → 23.6 | 31.0 → 30.9 |
| Last seen | 76.3 → 79.7 | 95.2 → 95.5 | 71.5 → 74.6 | 63.0 → 71.0 | 78.0 → 80.0 | 100.0 → 100.0 | 87.7 → 89.3 | 62.9 → 63.5 | 51.5 → 58.7 |
| V1 | 56.0 → 57.6 | 87.2 → 85.9 | 45.5 → 45.7 | 45.7 → 41.9 | 57.3 → 58.2 | 70.4 → 74.0 | 58.1 → 58.9 | 48.2 → 49.0 | 57.4 → 54.0 |
| V2 | 81.2 → 83.8 | 95.8 → 96.1 | 77.8 → 79.7 | 60.5 → 64.5 | 83.9 → 84.5 | 99.1 → 99.3 | 90.5 → 91.4 | 70.7 → 72.6 | 61.8 → 60.3 |
| V3 | 87.6 → 88.8 | 97.7 → 97.2 | 84.9 → 85.7 | 76.5 → 83.9 | 89.0 → 89.0 | 99.1 → 99.3 | 96.8 → 96.6 | 77.9 → 79.1 | 75.0 → 69.8 |
| events (n) | 709 → 831 | | 550 → 615 | 81 → 31 | | 108 → 146 | 253 → 326 | 280 → 296 | 68 → 63 |

## V4 settings (validation only: 229 re-entries, 541 settings)

| method | partners | cell | dist | mix | u_max | u_half | validation top-1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V4 (V3 + partners, both teams) | both | 5.0 | 20.0 | 1.0 | 0.25 | 2.0 | 82.5 |
| Extra: V3 + partners, teammates only | team | 10.0 | inf | 1.0 | 0.25 | 2.0 | 82.1 |
| Extra: V3 + partners, opponents only | opp | 5.0 | 20.0 | 0.5 | 0.25 | 2.0 | 82.5 |
| Extra: validation's free pick | both | 5.0 | 20.0 | 1.0 | 0.25 | 2.0 | 82.5 |
| V3 (u = 0) | | | | | 0 | | 79.5 |

## All methods on the fixed camera (831 test re-entries; hard = the 615 V1's quick match does not decide)

| method | top-1 | top-3 | hard top-1 | hard top-3 | group | held | moving |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 23.9 | 61.2 | 23.5 | 60.9 | 15.5 | 25.1 | 23.8 |
| Last seen | 79.7 | 95.5 | 74.6 | 94.3 | 60.2 | 71.0 | 80.0 |
| V1 | 57.6 | 85.9 | 45.7 | 82.0 | 39.8 | 41.9 | 58.2 |
| V2 | 83.8 | 96.1 | 79.7 | 95.0 | 75.2 | 64.5 | 84.5 |
| V3 | 88.8 | 97.2 | 85.7 | 96.4 | 76.1 | 83.9 | 89.0 |
| V4 (V3 + partners, both teams) | 87.7 | 98.0 | 84.9 | 97.2 | 80.5 | 74.2 | 88.2 |
| Extra: V3 + partners, teammates only | 87.0 | 97.1 | 83.9 | 96.3 | 77.0 | 83.9 | 87.1 |
| Extra: V3 + partners, opponents only | 88.3 | 97.5 | 85.7 | 96.6 | 76.1 | 77.4 | 88.8 |
| Extra: validation's free pick | 87.7 | 98.0 | 84.9 | 97.2 | 80.5 | 74.2 | 88.2 |
| Extra: V3 re-tuned on the fixed camera | 88.6 | 97.4 | 85.5 | 96.6 | 78.8 | 77.4 | 89.0 |

By time away, top-1 %:

| time away | n | Random | Last seen | V1 | V2 | V3 | V4 (V3 + partners, both teams) | Extra: V3 + partners, teammates only | Extra: V3 + partners, opponents only | Extra: validation's free pick | Extra: V3 re-tuned on the fixed camera |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| < 1 s | 146 | 21.5 | 100.0 | 74.0 | 99.3 | 99.3 | 99.3 | 99.3 | 99.3 | 99.3 | 99.3 |
| 1-5 s | 326 | 23.9 | 89.3 | 58.9 | 91.4 | 96.6 | 92.6 | 93.3 | 93.6 | 92.6 | 97.2 |
| 5-30 s | 296 | 23.6 | 63.5 | 49.0 | 72.6 | 79.1 | 79.4 | 76.7 | 80.1 | 79.4 | 78.0 |
| > 30 s | 63 | 30.9 | 58.7 | 54.0 | 60.3 | 69.8 | 74.6 | 74.6 | 74.6 | 74.6 | 68.3 |

Same events, two methods:

| comparison | only first right | only second right | p |
| --- | ---: | ---: | ---: |
| v4_vs_v3 | 25 | 34 | 0.3 |
| v4_vs_last_seen | 104 | 37 | < 0.0001 |
| v4_team_vs_v3 | 18 | 33 | 0.049 |
| v4_opp_vs_v3 | 22 | 26 | 0.67 |

Neighbour-pair mix-ups:

| pair | V1 | V2 | V3 | V4 |
| --- | ---: | ---: | ---: | ---: |
| Sabaly / Koulibaly | 10 | 5 | 1 | 1 |
| Koulibaly / Cissé | 10 | 6 | 2 | 2 |
| Kouyaté / N. Mendy (CM) | 5 | 4 | 1 | 2 |
| Blind / de Jong | 10 | 5 | 3 | 2 |
| Gakpo / Dumfries | 5 | 5 | 2 | 1 |

## V4 chained (the system keeps its own names)

| measure | value |
| --- | ---: |
| top1 | 25.6 |
| top3 | 43.9 |
| truth_not_in_candidates_pct | 42.0 |
| wrong_runs | 127 |
| mean_wrong_run | 4.87 |
| longest_wrong_run | 36 |
| recovery_pct | 20.4 |
| misnamed_on_screen_mean_pct | 68.3 |
| misnamed_on_screen_last_5min_pct | 79.3 |
