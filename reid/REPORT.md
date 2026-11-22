# Player re-identification v1: report

Match 3812 (Senegal vs Netherlands), first half only. To rerun everything, see
[README.md](README.md). All numbers below come from [results/tables.md](results/tables.md).

**The short version:** the simplest idea wins. "The player who left the camera closest to where
someone just came back in" (the *last seen* baseline) is right **76 %** of the time when we know the
team, and **65 %** when we don't. The heatmap model on its own reaches **49 % / 35 %**. It only beats
*last seen* when the player has been away for more than about 30 seconds. The quick-match rule is
very accurate when it decides (**92 %**), but it decides only **22 %** of events. As written, the
full pipeline (quick match, then heatmap) is **56 % / 41 %**, so it is worse than *last seen* alone,
because it hands most events to the weaker model.

---

## 1. What each part does

* **Export (input).** Omar's app plus our export give, for every frame and every player, the
  player's position and whether he is inside the synthetic camera triangle. I only read the files
  in `exports/3812/` and change nothing in `app/`.
* **Test view** (`data.py`). This is the data the way a real system would see it. On each frame it
  holds only the players inside the camera, as anonymous detections: a track number, x, y, and the
  team (setting a only). Players outside the camera are simply not there. A *track* is one
  continuous stay inside the camera; every new stay gets a new track number.
* **Answer key** (`data.py`). Maps track number to the true player. Only the scorer and the v1
  "we know who is who" rule may read it.
* **Training / test split.** The first 70 % of the half (frames 0–60,392, 33.4 min) is training.
  The last 30 % (frames 60,393–86,275, 14.3 min) is the test.
* **Re-entry event** (`replay.py`). A player's camera flag goes from 0 to 1 during the test. The
  entry point is his position on that first frame back in the camera. The candidates are all
  players not in the camera at that moment: his own team in setting (a), everyone in setting (b).
  Each candidate comes with where and when he last left the camera (his *exit point*).
* **Replay loop** (`replay.py`). Walks the whole half frame by frame and reads one frame at a time,
  never ahead. On every test re-entry it calls the predictors, stores their answers, and only then
  looks up the truth.
* **Quick match** (`model.py`, step 1). A candidate fits if he left at most T seconds ago and his
  exit point is within D = 3 m + 8 m/s × time away (capped at 25 m) of the entry point. If exactly
  one candidate fits, he is the answer. Otherwise the event goes to step 2.
* **Heatmap model** (`model.py`, `predict_reentry`, step 2). The pitch is cut into square cells.
  For each player we count how often the camera showed him in each cell during training. Every cell
  gets an extra 0.5 count, so no cell is ever zero. At a re-entry, each candidate's score is his
  heatmap value at the entry cell, and the scores are scaled to add up to 1. The function returns
  the full ranked list with these probabilities.
* **Baselines.**
  * *Random* picks any candidate. I report its exact expected score, 1 / candidates, rather than
    one random draw.
  * *Last seen* picks the candidate whose exit point is closest to the entry point.
  * *Combined* multiplies the heatmap probability by exp(−distance / D), where D is the same
    time-dependent radius as in the quick match.
* **Pipeline.** Quick match first. If it doesn't decide, the model decides. I report it with the
  heatmap model (as specified) and also with *combined* and *last seen* as step 2.
* **Scoring** (`evaluate.py`). Top-1 means the first guess is right. Top-3 means the truth is in
  the first three. When several candidates tie, each gets a fair share of the credit. "Quick match
  only" counts the events it does not decide as wrong.

Main settings: **T = 3 s, cell = 5 m**. I chose these in advance as the middle values. The other
values are in the sweep table, but I did not pick a "best" setting from the test results, because
that would be cheating.

## 2. Results

709 test re-entries. Average candidates: **5.3** in setting (a), team known; **10.3** in setting
(b), team unknown.

### All re-entries (top-1 / top-3 accuracy, %)

| Method | (a) top-1 | (a) top-3 | (b) top-1 | (b) top-3 |
| --- | ---: | ---: | ---: | ---: |
| Random | 24.9 | 63.3 | 12.4 | 36.3 |
| Quick match only | 20.7 | 20.7 | 13.1 | 13.1 |
| **Last seen** | **76.3** | **95.2** | **65.3** | **87.7** |
| Heatmap | 48.5 | 85.0 | 35.1 | 66.1 |
| Combined | 62.6 | 91.8 | 46.7 | 79.3 |
| Pipeline: quick match + heatmap | 56.0 | 87.2 | 41.3 | 68.7 |
| Pipeline: quick match + combined | 65.7 | 92.5 | 49.6 | 79.8 |
| Pipeline: quick match + last seen | 76.2 | 95.1 | 65.3 | 87.3 |

### Hard re-entries only (quick match did not decide)

550 events in (a) with 5.4 candidates on average, and 595 events in (b) with 10.4. This is the
table that shows whether the heatmap helps.

| Method | (a) top-1 | (a) top-3 | (b) top-1 | (b) top-3 |
| --- | ---: | ---: | ---: | ---: |
| Random | 24.2 | 62.1 | 12.1 | 35.6 |
| **Last seen** | **71.5** | **94.0** | **62.2** | **86.1** |
| Heatmap | 45.5 | 83.8 | 33.6 | 64.4 |
| Combined | 58.0 | 90.7 | 43.5 | 77.6 |

The heatmap is about twice as good as random on hard events (45 % vs 24 %), so it has learned
something real. But the exit point is a much stronger clue.

### Quick match

| T | decides (a) | right when it decides (a) | decides (b) | right when it decides (b) |
| --- | ---: | ---: | ---: | ---: |
| 2 s | 20.5 % | 92.4 % (11 wrong) | 15.1 % | 84.1 % (17 wrong) |
| 3 s | 22.4 % | 92.5 % (12 wrong) | 16.1 % | 81.6 % (21 wrong) |
| 5 s | 27.4 % | 86.6 % (26 wrong) | 19.6 % | 71.9 % (39 wrong) |

At T = 3 s in (a), the quick match leaves 550 events undecided:

* **422 have no candidate that fits.** Most players are away longer than T; the median time away
  is 4.8 s, see plot 8.
* **128 have two or more that fit.** Players often leave and come back as a group when the camera
  swings away and back.

### Sweep, setting (a), top-1 %

| T, cell | pipeline + heatmap | pipeline + combined | hard: heatmap | hard: combined |
| --- | ---: | ---: | ---: | ---: |
| 2 s, 3 m | 54.4 | 64.0 | 44.7 | 56.7 |
| 2 s, 5 m | 56.6 | 66.7 | 47.3 | 60.1 |
| 2 s, 10 m | 59.4 | 68.0 | 50.9 | 61.7 |
| 3 s, 3 m | 54.9 | 63.6 | 44.0 | 55.3 |
| 3 s, 5 m | 56.0 | 65.7 | 45.5 | 58.0 |
| 3 s, 10 m | 58.8 | 67.4 | 49.1 | 60.2 |
| 5 s, 3 m | 55.9 | 64.6 | 44.3 | 56.3 |
| 5 s, 5 m | 58.0 | 66.1 | 47.2 | 58.4 |
| 5 s, 10 m | 59.2 | 66.7 | 48.9 | 59.2 |

Bigger cells are better: with one half of training data, a 3 m grid is too detailed and noisy.
Setting (b) shows the same pattern; it is in `results/tables.md`.

### By time away, setting (a), all events, top-1 %

| Time away | n | Random | Last seen | Heatmap | Combined | Pipeline + heatmap | Pipeline + combined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| < 1 s | 108 | 23.7 | **100.0** | 47.2 | 67.6 | 70.4 | 78.7 |
| 1–5 s | 253 | 24.4 | **87.7** | 45.8 | 64.8 | 58.1 | 69.6 |
| 5–30 s | 280 | 24.3 | **62.9** | 49.3 | 58.2 | 48.2 | 57.5 |
| > 30 s | 68 | 31.0 | 51.5 | 57.4 | **64.7** | 57.4 | **64.7** |

Setting (b), same buckets: *last seen* 98.5 / 77.1 / 49.3 / 41.8 %, and *combined* 56.5 / 46.2 /
43.7 / **50.7** %.

### Camera held at the entry frame, setting (a), top-1 %

| | n | Last seen | Heatmap | Combined | Pipeline + heatmap |
| --- | ---: | ---: | ---: | ---: | ---: |
| camera held | 81 | 63.0 | 45.7 | 50.6 | 45.7 |
| camera moving | 628 | 78.0 | 48.9 | 64.2 | 57.3 |

Only 11 % of re-entries happen while the camera is held, although the camera is held on 42 % of
frames. A frozen camera rarely makes players come back in, so these entries are players walking
into a still triangle. Every method does worse on them. They are flagged in `results.json` and
plotted in plot 5.

## 3. Which method wins

* **Overall: *last seen*.** It wins in both settings: 76.3 % top-1 and 95.2 % top-3 in (a), 65.3 %
  and 87.7 % in (b). Putting the quick match in front of it changes almost nothing (76.2 %),
  because the quick match is itself a stricter form of "closest exit point".
* **On hard events: also *last seen*** (71.5 % / 62.2 %). Next comes *combined* (58.0 % / 43.5 %),
  then the heatmap alone (45.5 % / 33.6 %).
* **The heatmap only helps after long absences** of more than about 30 s. There, after 30+ s the
  exit point says little, and the player's usual area matters more. *Combined* is best (64.7 % vs
  51.5 % for *last seen* in (a), and 50.7 % vs 41.8 % in (b)).
* **Why *combined* loses to *last seen* overall:** its distance term is too forgiving. With 8 m/s
  the radius D reaches 25 m after only 2.75 s, so after a few seconds almost every candidate looks
  "close enough". The heatmap then decides, and it is the weaker clue. Example 4 in plot 6 shows
  this exactly: Aké left 1.2 m from the entry point 1.2 s earlier, but Gakpo also fits, and his
  heatmap is 295× higher there.
* **Knowing the team matters a lot.** It halves the candidate list (10.3 → 5.3) and adds 11–15
  points to every method.

## 4. Edge cases found

| Edge case | How often (test part) | What it does | Where to see it |
| --- | --- | --- | --- |
| **Two or more players entering on the same frame** | 132 events (19 %) | They are each other's candidates, often with nearby exits. The pipeline gets only 37 % right in (a), against 56 % overall. | `results.json` → `edge_cases`; plot 2, where clusters of points sit together |
| **Flicker at the triangle edge** (back within 0.5 s) | 65 events | Easy for *last seen* (100 %), but the quick match often sees 2+ fits, and then the heatmap gets it wrong. | Plot 8 (the spike on the left); plot 3a, first point |
| **Very short tracks** (in the camera ≤ 3 frames before leaving again) | 17 events | The player brushes the edge of the triangle. His exit point is almost his entry point. | `edge_cases.events_with_track_of_3_frames_or_less` |
| **Re-entry while the camera is held** | 81 events (11 %) | Worse for every method (*last seen* 63 % vs 78 %). | Plot 5, right panel; examples 5–6 in plot 6 |
| **Positional swaps between teammates** | 12 quick-match mistakes in (a) (21 in (b)); confusion pairs RB→RCB (Sabaly→Koulibaly 9×), the two Senegal CBs, LW↔LB (Sarr↔Diallo) | A teammate leaves near the same spot at about the same time. The rule or the heatmap picks the wrong one of the pair. | Plot 4; example 2 in plot 6 (Dia fits the 25 m radius, the truth was away 63 s) |
| **Duplicate-burst frames** (every player listed twice) | 1 event | No effect: the npz keeps only the first copy of each player, so nothing is counted twice. | `edge_cases.duplicate_burst_events` |
| **Repeated timestamps** | 480 frames in the half | Time away can be off by one frame (33 ms). Negligible. | `edge_cases` |
| **Players out for the whole test** | none | Everyone appears in the test part. | — |
| **First-ever appearance** (no exit point yet) | none in the test | All 22 players have been in the camera before the test starts. | — |
| **Goalkeepers have little training data** | 22k in-camera frames vs 36–47k for the others | Their heatmaps are still very sharp, so they are seldom confused. | Plot 7, plot 1 |
| **Only one candidate** | 26 events in (a) | Trivial: every method is right. | Plot 3b |

## 5. Improvement ideas, ranked by expected gain for the effort

1. **Make distance the main signal and use the heatmap as a tie-breaker** (big gain, small
   effort). For example, score = exp(−d / σ(t)) with a realistic speed (2–4 m/s, not 8) and a
   weaker heatmap weight that grows with time away. Fit σ and the weight on a *validation* slice
   of the training part, never on the test. Expected: at least *last seen* level (76 %) with a
   better tail beyond 30 s.
2. **When 2+ candidates fit the quick match, choose among them by distance, not by heatmap**
   (medium gain, tiny effort). I tried a simple version: the heatmap ranks the fitting candidates
   first. That alone adds about 2 points (56.0 → 58.0 % in (a), 41.3 → 44.3 % in (b)). Using
   distance there should add more.
3. **Assign same-frame entries jointly** (medium gain, medium effort). When 2+ players enter
   together, solve it as one matching problem (Hungarian algorithm), so two entries never get the
   same player. That is 19 % of events, at 37 % accuracy today.
4. **Movement direction at exit** (medium gain, medium effort). Predict where the player should be
   now (exit point + exit velocity × time, slowed down), not just where he left.
5. **Team-relative heatmaps / formation** (medium gain, medium effort). Store positions relative
   to the visible teammates (for example, their average position) rather than absolute pitch
   cells. A right-back is "right of the centre-backs" whether his team is attacking or defending.
   That would fix the CB↔CB and RB↔RCB confusions.
6. **Keep updating heatmaps during the test** (small gain, small effort). Add each identified
   player's frames to his heatmap as the match goes on. It mostly helps long absences.
7. **Time-of-match weighting** (small gain, small effort). Recent minutes count more than early
   minutes, to follow tactical changes.

## 6. Open questions and the choices I made

| Question | My choice |
| --- | --- |
| Which columns to hide in the test view? | Dropped `player_slot`, `jersey`, `player_name`, `team_name`, `starter`, `app_player_id`, `initial_app_player_id`, `pff_real_cam_visibility`, `pos_source`, `dup_rank`. Kept frame, time, x, y, `camera_held`, an anonymous track number, and `team` (setting a only). The track numbers are given in order of first frame, then x, so they say nothing about who the player is. A unit test swaps two players and checks that the view does not change. `app_player_id` doesn't name anyone, but its numbering comes from Omar's assigner, and the initial ID does reveal identity, so both go. |
| Who are the candidates? | The 22 roster players minus those in the camera on the previous frame (minus the other team in setting a). The list is fixed once per frame, before anyone is revealed, so two players entering together are candidates for each other. |
| Where do exit points come from? | The last in-camera position of the player's previous stay. It may lie in the training part; that is still the past. |
| Do the heatmaps use labels? | Yes, training is labelled (we know who is who), and only in-camera frames are counted. They are frozen during the test. |
| Kick-off | Players in the camera on frame 0 are identified at the start and are not events. |
| "Camera held" for an event | `camera_held` on the entry frame. |
| Random baseline | The exact expected score (top-k = k / candidates), so it doesn't change from run to run. |
| "Quick match only" score | Events it does not decide count as wrong, so its top-1 equals its top-3. |
| Ties | Each tied candidate gets an equal share of the credit. |
| Pitch zones (plot 5) | Penalty box (|x| > 36 m and |y| ≤ 20.16 m); corner area (|x| > 36 m, outside the box width); wing (|y| > 20.16 m); centre (the rest). The *triangle edge* is the side of the camera triangle closest to the entry point. |
| Extra variant | "Pipeline (restricted)" ranks the quick-match fits first when 2+ fit. It appears only in the sweep table. |
| Plots and result tables in git | I committed `reid/plots/` and `reid/results/`. They are summaries, not the data, but the example plots do show player positions. If that is not OK with the data licence, delete them and add the two folders to `.gitignore`. |
| Open: is 8 m/s right for D? | It is a sprint speed. The results suggest a typical speed (2–4 m/s) fits better; see idea 1. |
| Open: v1 oracle | Identity is assumed known while a player stays in the camera, and errors don't carry over. A real system would have to track through occlusions, and one wrong guess would carry on into the next event. Expect lower real-world numbers. |
| Open: one half of one match | 709 events is enough to rank the methods, but the numbers will move on other matches. The held-camera bug also changes how often players leave and re-enter. |

## Plots

All plots are in `reid/plots/`.

1. `1_heatmaps_4_players.png`: training heatmaps for a goalkeeper (Mendy), a centre-back
   (Koulibaly), a winger (Diatta) and a striker (Dia), with 3 m cells.
2. `2_entry_points_map.png`: every test entry point. Green means right, red means wrong. A circle
   means the quick match decided; a triangle means the heatmap did. Both settings are shown.
3. `3a_accuracy_vs_time_away.png` and `3b_accuracy_vs_candidates.png`.
4. `4_confusion.png`: who gets mistaken for whom.
5. `5_accuracy_by_zone.png`: accuracy by pitch zone, by triangle edge, and by camera held vs
   moving.
6. `6_example_events.png`: six example events, right and wrong, each with a one-line reason.
7. `7_training_frames_per_player.png`: in-camera training frames per player.
8. `8_time_away_histogram.png`: how long players stay out of the camera before they come back
   (shows the flicker).
