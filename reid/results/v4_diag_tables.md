# V4 partner clue: diagnostics tables

## Bug checks

| check | result | detail |
| --- | --- | --- |
| Offset direction is the same in training (X - P) and at a re-entry (entry - P) | PASS | X always 10 m right of P in training: vote for an entry 10 m right of P = +3.96, 10 m left = -0.66 |
| Team sides / pitch orientation handled the same in training and test | PASS | periods in the export: [1]; maps, validation and test all come from the same half, so nobody changes ends; positions are used as stored, no flipping anywhere |
| Players entering on the same frame are not used as each other's partners | PASS | 0 of 1060 re-entries had a same-frame newcomer among the partners (partners = tracks already named before this frame's newcomers are revealed, replay.py line 107 vs 135) |
| Only past training frames are used for the maps | PASS | maps for validation use frames [0, 51765); validation re-entries start at 51765. Maps for the test use [0, 60393); test re-entries start at 60393. Re-entries before their map's end: 0. (Unit test test_training_uses_only_frames_before_end also changes future frames and gets identical maps.) |
| Maps normalised per pair (no player gets large values just for having more data) | measured | {"validation": {"min": -3.95, "p5": -2.77, "median": 0.65, "p95": 2.54, "max": 3.19, "share_zero": 19.8, "top_mean_players": [["Cheikhou Kouyaté", 1.08], ["Youssouf Sabaly", 0.98], ["Krépin Diatta", 0.9]], "bottom_mean_players": [["Steven Bergwijn", 0.34], ["Edouard Mendy", -0.3], ["Andries Noppert", -0.38]]}, "test": {"min": -4.09, "p5": -2.77, "median": 1.24, "p95": 2.48, "max": 3.29, "share_zero": 0.5, "top_mean_players": [["Cheikhou Kouyaté", 1.42], ["Frenkie de Jong", 1.3], ["Nampalys Mendy", 1.29]], "bottom_mean_players": [["Ismaïla Sarr", 0.29], ["Edouard Mendy", -0.19], ["Andries Noppert", -0.41]]}} |
| With u = 0, V4 = V3 exactly (test part) | PASS | 831 re-entries compared, rankings identical: True |

## VALIDATION part

### 1. Partner clue alone vs exit point alone (top-1 %, events with 2+ candidates)

| time away | n | close | clue | v3 | v4 | clue_informative |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| < 1 s | 18 | 100.0 | 66.7 | 100.0 | 100.0 | 100.0 |
| 1-2 s | 36 | 97.2 | 72.2 | 100.0 | 100.0 | 100.0 |
| 2-5 s | 45 | 75.6 | 62.6 | 97.8 | 97.8 | 71.1 |
| 5-10 s | 27 | 48.1 | 70.7 | 96.3 | 92.6 | 96.3 |
| 10-20 s | 53 | 37.7 | 69.8 | 60.4 | 69.8 | 100.0 |
| 20-30 s | 32 | 46.9 | 28.1 | 65.6 | 62.5 | 65.6 |
| > 30 s | 11 | 54.5 | 46.3 | 63.6 | 54.5 | 90.9 |

### 2. Nearest-k partners (top-1 % of the clue alone)

| partners used | all | < 1 s | 1-2 s | 2-5 s | 5-10 s | 10-20 s | 20-30 s | > 30 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| team, k=1 | 52.9 | 55.6 | 69.7 | 53.7 | 48.8 | 54.7 | 31.2 | 55.4 |
| team, k=2 | 55.7 | 66.7 | 64.1 | 60.4 | 59.9 | 54.7 | 31.2 | 55.4 |
| team, k=3 | 57.5 | 66.7 | 69.7 | 58.2 | 67.3 | 54.7 | 37.5 | 46.3 |
| team, k=5 | 56.6 | 61.1 | 64.1 | 62.6 | 74.7 | 56.6 | 25.0 | 46.3 |
| team, k=all | 57.9 | 66.7 | 66.9 | 62.6 | 74.7 | 58.5 | 25.0 | 46.3 |
| both, k=1 | 56.0 | 61.1 | 55.6 | 56.0 | 63.3 | 64.2 | 37.5 | 46.3 |
| both, k=2 | 61.9 | 77.8 | 66.7 | 58.2 | 74.4 | 64.2 | 40.6 | 55.4 |
| both, k=3 | 61.9 | 72.2 | 72.2 | 62.6 | 70.7 | 64.2 | 37.5 | 46.3 |
| both, k=5 | 62.3 | 66.7 | 63.9 | 67.1 | 70.7 | 69.8 | 37.5 | 46.3 |
| both, k=all | 61.4 | 66.7 | 72.2 | 62.6 | 70.7 | 69.8 | 28.1 | 46.3 |

### 3. Confidence groups (top-1 % of the clue alone)

**true player, strong partners within 10 m**

| group | n | clue_top1 |
| --- | ---: | ---: |
| 0 | 121 | 49.9 |
| 1 | 52 | 75.0 |
| 2 | 32 | 71.9 |
| 3+ | 17 | 82.4 |

**true player, strong partners within 20 m**

| group | n | clue_top1 |
| --- | ---: | ---: |
| 0 | 62 | 34.5 |
| 1 | 41 | 65.9 |
| 2 | 38 | 55.3 |
| 3+ | 81 | 82.7 |

**V3's top candidate (usable by the system), strong partners within 10 m**

| group | n | clue_top1 |
| --- | ---: | ---: |
| 0 | 127 | 50.7 |
| 1 | 46 | 73.9 |
| 2 | 32 | 75.0 |
| 3+ | 17 | 82.4 |

**V3's top candidate (usable by the system), strong partners within 20 m**

| group | n | clue_top1 |
| --- | ---: | ---: |
| 0 | 66 | 38.4 |
| 1 | 40 | 65.0 |
| 2 | 39 | 56.4 |
| 3+ | 77 | 81.8 |

**agreement of the 3 nearest voters**

| group | n | clue_top1 | v4_top1 | v3_top1 |
| --- | ---: | ---: | ---: | ---: |
| nearest voters agree | 75 | 88.0 | 94.7 | 93.3 |
| nearest voters disagree | 121 | 56.2 | 76.9 | 76.0 |
| no voter | 26 | 9.1 | 84.6 | 84.6 |

### 4. Clue ratio, best vs second-best candidate

| time away | n | median_clue_ratio | p90_clue_ratio | median_after_u | p90_after_u |
| --- | ---: | ---: | ---: | ---: | ---: |
| < 1 s | 18 | 1.72 | 6.1 | 1.06 | 1.26 |
| 1-2 s | 36 | 1.48 | 4.8 | 1.06 | 1.23 |
| 2-5 s | 45 | 1.61 | 35.5 | 1.06 | 1.45 |
| 5-10 s | 27 | 1.58 | 4.0 | 1.08 | 1.28 |
| 10-20 s | 53 | 1.81 | 6.2 | 1.14 | 1.51 |
| 20-30 s | 32 | 1.1 | 2.4 | 1.04 | 1.22 |
| > 30 s | 11 | 1.31 | 17.2 | 1.06 | 1.55 |

Truth's predicted point within 5 m of the entry (not decided by the quick match): {"events_truth_within_5m_not_quick_match": 60, "v3_right": 53, "v4_right": 53, "v3_right_v4_wrong": 1, "v3_wrong_v4_right": 1, "clue_alone_against_truth": 14}

Exit point alone picks the truth (not quick match): {"events_exit_alone_right_not_quick_match": 88, "v4_wrong": 8, "v3_wrong": 2}

### 5. Voters per event (for the true player)

{"events": 222, "on_screen_mean": 9.6, "used_mean": 9.6, "used_median": 10.0, "effective_mean": 7.55, "effective_median": 7.63, "share_no_voter": 11.7, "share_effective_below_2": 17.6, "strength_p10_p50_p90": [0.59, 0.77, 0.91]}


## TEST part

### 1. Partner clue alone vs exit point alone (top-1 %, events with 2+ candidates)

| time away | n | close | clue | v3 | v4 | clue_informative |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| < 1 s | 143 | 97.9 | 56.6 | 99.3 | 99.3 | 100.0 |
| 1-2 s | 117 | 90.6 | 63.2 | 99.1 | 99.1 | 100.0 |
| 2-5 s | 200 | 79.0 | 61.5 | 95.0 | 88.5 | 100.0 |
| 5-10 s | 121 | 53.7 | 62.0 | 79.3 | 78.5 | 100.0 |
| 10-20 s | 101 | 58.4 | 67.3 | 82.2 | 81.2 | 100.0 |
| 20-30 s | 64 | 48.4 | 56.5 | 70.3 | 75.0 | 96.9 |
| > 30 s | 57 | 52.6 | 77.2 | 66.7 | 71.9 | 100.0 |

### 2. Nearest-k partners (top-1 % of the clue alone)

| partners used | all | < 1 s | 1-2 s | 2-5 s | 5-10 s | 10-20 s | 20-30 s | > 30 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| team, k=1 | 51.5 | 45.8 | 53.1 | 50.0 | 50.6 | 57.7 | 45.7 | 64.9 |
| team, k=2 | 57.6 | 49.3 | 57.4 | 59.0 | 60.5 | 63.6 | 50.4 | 64.9 |
| team, k=3 | 58.3 | 53.5 | 56.6 | 56.0 | 62.1 | 65.6 | 55.1 | 64.9 |
| team, k=5 | 58.8 | 53.5 | 54.9 | 57.0 | 59.7 | 68.6 | 52.0 | 75.4 |
| team, k=all | 58.7 | 52.8 | 54.9 | 57.0 | 58.8 | 69.6 | 52.0 | 75.4 |
| both, k=1 | 58.6 | 47.6 | 59.8 | 59.5 | 65.3 | 61.4 | 44.0 | 77.2 |
| both, k=2 | 57.8 | 48.3 | 54.7 | 61.5 | 66.1 | 60.4 | 44.0 | 68.4 |
| both, k=3 | 61.5 | 55.2 | 59.0 | 61.5 | 62.0 | 66.3 | 58.1 | 77.2 |
| both, k=5 | 63.2 | 60.1 | 63.2 | 62.0 | 66.1 | 63.4 | 56.5 | 75.4 |
| both, k=all | 62.4 | 56.6 | 63.2 | 61.5 | 62.0 | 67.3 | 56.5 | 77.2 |

### 3. Confidence groups (top-1 % of the clue alone)

**true player, strong partners within 10 m**

| group | n | clue_top1 |
| --- | ---: | ---: |
| 0 | 419 | 57.3 |
| 1 | 253 | 64.0 |
| 2 | 92 | 77.2 |
| 3+ | 39 | 71.8 |

**true player, strong partners within 20 m**

| group | n | clue_top1 |
| --- | ---: | ---: |
| 0 | 139 | 54.1 |
| 1 | 198 | 53.0 |
| 2 | 202 | 65.3 |
| 3+ | 264 | 71.6 |

**V3's top candidate (usable by the system), strong partners within 10 m**

| group | n | clue_top1 |
| --- | ---: | ---: |
| 0 | 426 | 57.6 |
| 1 | 243 | 65.0 |
| 2 | 97 | 74.2 |
| 3+ | 37 | 70.3 |

**V3's top candidate (usable by the system), strong partners within 20 m**

| group | n | clue_top1 |
| --- | ---: | ---: |
| 0 | 145 | 56.0 |
| 1 | 196 | 53.6 |
| 2 | 198 | 63.6 |
| 3+ | 264 | 71.6 |

**agreement of the 3 nearest voters**

| group | n | clue_top1 | v4_top1 | v3_top1 |
| --- | ---: | ---: | ---: | ---: |
| 1 voter | 4 | 25.0 | 100.0 | 100.0 |
| nearest voters agree | 266 | 82.0 | 92.1 | 91.4 |
| nearest voters disagree | 531 | 53.1 | 84.7 | 86.8 |
| no voter | 2 | 9.1 | 100.0 | 100.0 |

### 4. Clue ratio, best vs second-best candidate

| time away | n | median_clue_ratio | p90_clue_ratio | median_after_u | p90_after_u |
| --- | ---: | ---: | ---: | ---: | ---: |
| < 1 s | 143 | 1.37 | 3.6 | 1.06 | 1.26 |
| 1-2 s | 117 | 1.55 | 12.2 | 1.07 | 1.31 |
| 2-5 s | 200 | 1.55 | 7.2 | 1.08 | 1.32 |
| 5-10 s | 121 | 1.79 | 12.8 | 1.11 | 1.61 |
| 10-20 s | 101 | 1.52 | 6.4 | 1.1 | 1.48 |
| 20-30 s | 64 | 1.42 | 6.2 | 1.07 | 1.58 |
| > 30 s | 57 | 1.82 | 28.6 | 1.19 | 1.74 |

Truth's predicted point within 5 m of the entry (not decided by the quick match): {"events_truth_within_5m_not_quick_match": 204, "v3_right": 194, "v4_right": 181, "v3_right_v4_wrong": 16, "v3_wrong_v4_right": 3, "clue_alone_against_truth": 78}

Exit point alone picks the truth (not quick match): {"events_exit_alone_right_not_quick_match": 342, "v4_wrong": 28, "v3_wrong": 14}

### 5. Voters per event (for the true player)

{"events": 803, "on_screen_mean": 10.9, "used_mean": 10.9, "used_median": 11.0, "effective_mean": 8.61, "effective_median": 8.69, "share_no_voter": 0.2, "share_effective_below_2": 3.0, "strength_p10_p50_p90": [0.57, 0.77, 0.9]}

