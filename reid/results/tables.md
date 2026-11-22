# reid v1 results (match 3812, period 1)

Training: frames 0-60392 (2003.6 s). Test: frames 60393-86275 (859.1 s). Main settings: T = 3 s, cell = 5 m.

## All re-entries

(a) team known: 709 events; (b) team unknown: 709 events.

| Method | (a) top-1 | (a) top-3 | (b) top-1 | (b) top-3 |
| --- | ---: | ---: | ---: | ---: |
| Random | 24.9 | 63.3 | 12.4 | 36.3 |
| Quick match only | 20.7 | 20.7 | 13.1 | 13.1 |
| Last seen | 76.3 | 95.2 | 65.3 | 87.7 |
| Heatmap | 48.5 | 85.0 | 35.1 | 66.1 |
| Combined | 62.6 | 91.8 | 46.7 | 79.3 |
| Pipeline: quick match + heatmap | 56.0 | 87.2 | 41.3 | 68.7 |
| Pipeline: quick match + combined | 65.7 | 92.5 | 49.6 | 79.8 |
| Pipeline: quick match + last seen | 76.2 | 95.1 | 65.3 | 87.3 |

## Hard re-entries (quick match did not decide)

(a) team known: 550 events; (b) team unknown: 595 events.

| Method | (a) top-1 | (a) top-3 | (b) top-1 | (b) top-3 |
| --- | ---: | ---: | ---: | ---: |
| Random | 24.2 | 62.1 | 12.1 | 35.6 |
| Quick match only | 0.0 | 0.0 | 0.0 | 0.0 |
| Last seen | 71.5 | 94.0 | 62.2 | 86.1 |
| Heatmap | 45.5 | 83.8 | 33.6 | 64.4 |
| Combined | 58.0 | 90.7 | 43.5 | 77.6 |
| Pipeline: quick match + heatmap | 45.5 | 83.8 | 33.6 | 64.4 |
| Pipeline: quick match + combined | 58.0 | 90.7 | 43.5 | 77.6 |
| Pipeline: quick match + last seen | 71.5 | 94.0 | 62.2 | 86.1 |

## Setting (a) team known

Events 709, average candidates 5.32, hard events 550 (average candidates 5.41).

Quick match:

| T | decided | decided % | 0 fit | 2+ fit | correct when decided % | wrong when decided |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 s | 145 | 20.5 | 494 | 70 | 92.4 | 11 |
| 3 s | 159 | 22.4 | 422 | 128 | 92.5 | 12 |
| 5 s | 194 | 27.4 | 318 | 197 | 86.6 | 26 |

Sweep (top-1 %):

| T, cell | pipeline heatmap | pipeline combined | pipeline heatmap (restricted) | hard n | hard: heatmap | hard: heatmap top-3 | hard: combined | hard: last seen | hard: random |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T=2,cell=3 | 54.4 | 64.0 | 55.9 | 564 | 44.7 | 81.4 | 56.7 | 71.8 | 24.5 |
| T=2,cell=5 | 56.6 | 66.7 | 57.8 | 564 | 47.3 | 84.4 | 60.1 | 71.8 | 24.5 |
| T=2,cell=10 | 59.4 | 68.0 | 60.2 | 564 | 50.9 | 86.3 | 61.7 | 71.8 | 24.5 |
| T=3,cell=3 | 54.9 | 63.6 | 56.8 | 550 | 44.0 | 80.0 | 55.3 | 71.5 | 24.2 |
| T=3,cell=5 | 56.0 | 65.7 | 58.0 | 550 | 45.5 | 83.8 | 58.0 | 71.5 | 24.2 |
| T=3,cell=10 | 58.8 | 67.4 | 60.1 | 550 | 49.1 | 85.5 | 60.2 | 71.5 | 24.2 |
| T=5,cell=3 | 55.9 | 64.6 | 58.3 | 515 | 44.3 | 80.2 | 56.3 | 72.8 | 23.5 |
| T=5,cell=5 | 58.0 | 66.1 | 59.9 | 515 | 47.2 | 82.9 | 58.4 | 72.8 | 23.5 |
| T=5,cell=10 | 59.2 | 66.7 | 61.1 | 515 | 48.9 | 84.5 | 59.2 | 72.8 | 23.5 |

By time away (all events), top-1 %:

| group | n | Random | Quick match only | Last seen | Heatmap | Combined | Pipeline: quick match + heatmap | Pipeline: quick match + combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| < 1 s | 108 | 23.7 | 59.3 | 100.0 | 47.2 | 67.6 | 70.4 | 78.7 |
| 1-5 s | 253 | 24.4 | 32.8 | 87.7 | 45.8 | 64.8 | 58.1 | 69.6 |
| 5-30 s | 280 | 24.3 | 0.0 | 62.9 | 49.3 | 58.2 | 48.2 | 57.5 |
| > 30 s | 68 | 31.0 | 0.0 | 51.5 | 57.4 | 64.7 | 57.4 | 64.7 |

By time away (hard events), top-1 %:

| group | n | Random | Quick match only | Last seen | Heatmap | Combined | Pipeline: quick match + heatmap | Pipeline: quick match + combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| < 1 s | 44 | 18.8 | 0.0 | 100.0 | 27.3 | 47.7 | 27.3 | 47.7 |
| 1-5 s | 166 | 22.5 | 0.0 | 83.7 | 38.6 | 56.0 | 38.6 | 56.0 |
| 5-30 s | 273 | 24.4 | 0.0 | 64.1 | 49.5 | 59.0 | 49.5 | 59.0 |
| > 30 s | 67 | 31.3 | 0.0 | 52.2 | 58.2 | 65.7 | 58.2 | 65.7 |

Camera held at entry (all events), top-1 %:

| group | n | Random | Quick match only | Last seen | Heatmap | Combined | Pipeline: quick match + heatmap | Pipeline: quick match + combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| camera held | 81 | 24.4 | 7.4 | 63.0 | 45.7 | 50.6 | 45.7 | 49.4 |
| camera moving | 628 | 24.9 | 22.5 | 78.0 | 48.9 | 64.2 | 57.3 | 67.8 |

Camera held at entry (hard events), top-1 %:

| group | n | Random | Quick match only | Last seen | Heatmap | Combined | Pipeline: quick match + heatmap | Pipeline: quick match + combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| camera held | 71 | 24.2 | 0.0 | 63.4 | 43.7 | 47.9 | 43.7 | 47.9 |
| camera moving | 479 | 24.2 | 0.0 | 72.7 | 45.7 | 59.5 | 45.7 | 59.5 |

By pitch zone of the entry point, top-1 %:

| group | n | Random | Quick match only | Last seen | Heatmap | Combined | Pipeline: quick match + heatmap | Pipeline: quick match + combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| centre | 449 | 25.1 | 21.4 | 73.1 | 46.8 | 60.4 | 55.0 | 63.5 |
| corner area | 3 | 41.7 | 33.3 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| penalty box | 131 | 28.2 | 16.8 | 87.8 | 53.4 | 67.9 | 57.3 | 69.5 |
| wing | 126 | 20.0 | 22.2 | 75.4 | 48.4 | 64.3 | 57.1 | 69.0 |

By the triangle edge he came in through, top-1 %:

| group | n | Random | Quick match only | Last seen | Heatmap | Combined | Pipeline: quick match + heatmap | Pipeline: quick match + combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| left side | 311 | 26.3 | 22.5 | 82.0 | 50.2 | 67.2 | 58.5 | 70.1 |
| right side | 398 | 23.8 | 19.3 | 71.9 | 47.2 | 59.0 | 54.0 | 62.3 |

By number of candidates, top-1 %:

| group | n | Random | Quick match only | Last seen | Heatmap | Combined | Pipeline: quick match + heatmap | Pipeline: quick match + combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 26 | 100.0 | 26.9 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| 2 | 57 | 50.0 | 29.8 | 94.7 | 84.2 | 93.0 | 93.0 | 96.5 |
| 3 | 87 | 33.3 | 31.0 | 79.3 | 60.9 | 72.4 | 69.0 | 77.0 |
| 4 | 102 | 25.0 | 13.7 | 83.3 | 52.0 | 63.7 | 54.9 | 65.7 |
| 5 | 92 | 20.0 | 21.7 | 70.7 | 47.8 | 67.4 | 60.9 | 71.7 |
| 6 | 125 | 16.7 | 22.4 | 72.8 | 41.6 | 58.4 | 51.2 | 62.4 |
| 7 | 104 | 14.3 | 17.3 | 71.2 | 29.8 | 48.1 | 38.5 | 51.9 |
| 8 | 58 | 12.5 | 10.3 | 63.8 | 34.5 | 44.8 | 36.2 | 41.4 |
| 9 | 31 | 11.1 | 19.4 | 71.0 | 29.0 | 54.8 | 38.7 | 58.1 |
| 10 | 14 | 10.0 | 14.3 | 92.9 | 28.6 | 50.0 | 35.7 | 57.1 |
| 11 | 13 | 9.1 | 15.4 | 38.5 | 30.8 | 15.4 | 30.8 | 23.1 |

Edge cases:

```json
{
  "same_frame_events": 132,
  "same_frame_pipeline_top1": 37.1,
  "players_never_in_camera_during_test": [],
  "flicker_events_lt_0_5s": 65,
  "flicker_pipeline_top1": 69.2,
  "events_with_track_of_3_frames_or_less": 17,
  "camera_held_events": 81,
  "duplicate_burst_events": 1,
  "quick_match_wrong": 12,
  "last_seen_wrong_away_lt_2s": 5,
  "repeated_timestamp_frames_in_half": 480,
  "first_appearance_events": 0
}
```

## Setting (b) team unknown

Events 709, average candidates 10.28, hard events 595 (average candidates 10.4).

Quick match:

| T | decided | decided % | 0 fit | 2+ fit | correct when decided % | wrong when decided |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 s | 107 | 15.1 | 482 | 120 | 84.1 | 17 |
| 3 s | 114 | 16.1 | 407 | 188 | 81.6 | 21 |
| 5 s | 139 | 19.6 | 294 | 276 | 71.9 | 39 |

Sweep (top-1 %):

| T, cell | pipeline heatmap | pipeline combined | pipeline heatmap (restricted) | hard n | hard: heatmap | hard: heatmap top-3 | hard: combined | hard: last seen | hard: random |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| T=2,cell=3 | 39.1 | 47.8 | 41.6 | 602 | 31.1 | 62.0 | 41.4 | 62.0 | 12.2 |
| T=2,cell=5 | 41.0 | 49.9 | 42.7 | 602 | 33.4 | 64.8 | 43.9 | 62.0 | 12.2 |
| T=2,cell=10 | 42.7 | 52.2 | 45.1 | 602 | 35.4 | 66.6 | 46.5 | 62.0 | 12.2 |
| T=3,cell=3 | 39.1 | 47.0 | 42.3 | 595 | 30.9 | 61.8 | 40.3 | 62.2 | 12.1 |
| T=3,cell=5 | 41.3 | 49.6 | 44.3 | 595 | 33.6 | 64.4 | 43.5 | 62.2 | 12.1 |
| T=3,cell=10 | 42.9 | 52.0 | 45.6 | 595 | 35.5 | 65.7 | 46.4 | 62.2 | 12.1 |
| T=5,cell=3 | 39.1 | 47.2 | 42.7 | 570 | 31.1 | 62.8 | 41.2 | 63.7 | 12.0 |
| T=5,cell=5 | 41.2 | 50.2 | 45.4 | 570 | 33.7 | 65.3 | 44.9 | 63.7 | 12.0 |
| T=5,cell=10 | 42.3 | 51.1 | 46.3 | 570 | 35.1 | 65.4 | 46.0 | 63.7 | 12.0 |

By time away (all events), top-1 %:

| group | n | Random | Quick match only | Last seen | Heatmap | Combined | Pipeline: quick match + heatmap | Pipeline: quick match + combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| < 1 s | 108 | 11.5 | 38.9 | 99.1 | 36.1 | 56.5 | 55.6 | 67.6 |
| 1-5 s | 253 | 12.2 | 20.2 | 77.1 | 32.8 | 46.2 | 42.7 | 50.2 |
| 5-30 s | 280 | 12.4 | 0.0 | 47.5 | 35.0 | 42.5 | 34.3 | 42.1 |
| > 30 s | 68 | 14.3 | 0.0 | 41.2 | 42.6 | 50.0 | 42.6 | 50.0 |

By time away (hard events), top-1 %:

| group | n | Random | Quick match only | Last seen | Heatmap | Combined | Pipeline: quick match + heatmap | Pipeline: quick match + combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| < 1 s | 66 | 10.2 | 0.0 | 98.5 | 27.3 | 47.0 | 27.3 | 47.0 |
| 1-5 s | 192 | 11.6 | 0.0 | 75.0 | 29.7 | 39.6 | 29.7 | 39.6 |
| 5-30 s | 270 | 12.4 | 0.0 | 49.3 | 35.6 | 43.7 | 35.6 | 43.7 |
| > 30 s | 67 | 14.4 | 0.0 | 41.8 | 43.3 | 50.7 | 43.3 | 50.7 |

Camera held at entry (all events), top-1 %:

| group | n | Random | Quick match only | Last seen | Heatmap | Combined | Pipeline: quick match + heatmap | Pipeline: quick match + combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| camera held | 81 | 11.3 | 6.2 | 45.7 | 30.9 | 33.3 | 30.9 | 32.1 |
| camera moving | 628 | 12.5 | 14.0 | 67.8 | 35.7 | 48.4 | 42.7 | 51.9 |

Camera held at entry (hard events), top-1 %:

| group | n | Random | Quick match only | Last seen | Heatmap | Combined | Pipeline: quick match + heatmap | Pipeline: quick match + combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| camera held | 69 | 10.9 | 0.0 | 44.9 | 29.0 | 30.4 | 29.0 | 30.4 |
| camera moving | 526 | 12.3 | 0.0 | 64.4 | 34.2 | 45.2 | 34.2 | 45.2 |

By pitch zone of the entry point, top-1 %:

| group | n | Random | Quick match only | Last seen | Heatmap | Combined | Pipeline: quick match + heatmap | Pipeline: quick match + combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| centre | 449 | 12.8 | 13.4 | 60.6 | 30.3 | 43.4 | 37.6 | 46.5 |
| corner area | 3 | 40.0 | 33.3 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| penalty box | 131 | 12.5 | 9.9 | 80.2 | 47.3 | 56.5 | 48.9 | 56.5 |
| wing | 126 | 10.2 | 15.1 | 65.9 | 38.1 | 46.8 | 45.2 | 52.4 |

By the triangle edge he came in through, top-1 %:

| group | n | Random | Quick match only | Last seen | Heatmap | Combined | Pipeline: quick match + heatmap | Pipeline: quick match + combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| left side | 311 | 13.3 | 14.1 | 73.0 | 37.0 | 48.9 | 43.7 | 51.4 |
| right side | 398 | 11.7 | 12.3 | 59.3 | 33.7 | 45.0 | 39.4 | 48.2 |

By number of candidates, top-1 %:

| group | n | Random | Quick match only | Last seen | Heatmap | Combined | Pipeline: quick match + heatmap | Pipeline: quick match + combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 12 | 50.0 | 25.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| 3 | 21 | 33.3 | 14.3 | 85.7 | 66.7 | 76.2 | 76.2 | 81.0 |
| 4 | 30 | 25.0 | 16.7 | 80.0 | 66.7 | 76.7 | 73.3 | 76.7 |
| 5 | 50 | 20.0 | 16.0 | 74.0 | 52.0 | 64.0 | 54.0 | 64.0 |
| 6 | 42 | 16.7 | 26.2 | 71.4 | 50.0 | 57.1 | 59.5 | 64.3 |
| 7 | 49 | 14.3 | 20.4 | 69.4 | 34.7 | 46.9 | 46.9 | 53.1 |
| 8 | 45 | 12.5 | 13.3 | 60.0 | 48.9 | 60.0 | 53.3 | 60.0 |
| 9 | 45 | 11.1 | 8.9 | 66.7 | 42.2 | 51.1 | 44.4 | 48.9 |
| 10 | 54 | 10.0 | 7.4 | 55.6 | 37.0 | 51.9 | 38.9 | 53.7 |
| 11 | 78 | 9.1 | 11.5 | 61.5 | 21.8 | 34.6 | 32.1 | 39.7 |
| 12 | 67 | 8.3 | 11.9 | 61.2 | 25.4 | 40.3 | 34.3 | 43.3 |
| 13 | 55 | 7.7 | 9.1 | 63.6 | 27.3 | 40.0 | 29.1 | 41.8 |
| 14 | 44 | 7.1 | 13.6 | 63.6 | 11.4 | 29.5 | 20.5 | 36.4 |
| 15 | 51 | 6.7 | 9.8 | 52.9 | 17.6 | 27.5 | 27.5 | 33.3 |
| 16 | 17 | 6.2 | 11.8 | 76.5 | 11.8 | 29.4 | 17.6 | 35.3 |
| 17 | 11 | 5.9 | 0.0 | 81.8 | 27.3 | 27.3 | 27.3 | 27.3 |
| 18 | 19 | 5.6 | 15.8 | 47.4 | 31.6 | 36.8 | 31.6 | 31.6 |
| 19 | 11 | 5.3 | 9.1 | 63.6 | 18.2 | 27.3 | 18.2 | 36.4 |
| 20 | 4 | 5.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| 21 | 3 | 4.8 | 0.0 | 0.0 | 66.7 | 66.7 | 66.7 | 66.7 |
| 22 | 1 | 4.5 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

Edge cases:

```json
{
  "same_frame_events": 132,
  "same_frame_pipeline_top1": 22.7,
  "players_never_in_camera_during_test": [],
  "flicker_events_lt_0_5s": 65,
  "flicker_pipeline_top1": 52.3,
  "events_with_track_of_3_frames_or_less": 17,
  "camera_held_events": 81,
  "duplicate_burst_events": 1,
  "quick_match_wrong": 21,
  "last_seen_wrong_away_lt_2s": 12,
  "repeated_timestamp_frames_in_half": 480,
  "first_appearance_events": 0
}
```
