# Player re-identification V2: report (V1 vs V2)

Match 3812 (Senegal vs Netherlands), first half only. Same export, same test part (frames
60,393–86,275, the last 30 % of the half), same 709 re-entries, and the same hidden-identity test
view as V1. The default setting is (a) team known; setting (b) team unknown is in the appendix. All
numbers come from [results/v2_tables.md](results/v2_tables.md) and
[results/v2_summary.json](results/v2_summary.json). To rerun everything, see
[README.md](README.md).

**Headline (team known, top-1):**

| | V2 | Last seen | V1 |
| --- | ---: | ---: | ---: |
| All re-entries (709) | **81.2 %** | 76.3 % | 56.0 % |
| Hard re-entries (the same 550 for all three) | **77.8 %** | 71.5 % | 45.5 % |
| Away more than 30 s (68) | **61.8 %** | 51.5 % | 57.4 % |
| Chained mode (honest, errors carry over) | 21.0 % | 13.4 % | 23.4 % |

* **V2 beats *last seen* and V1.** It is 4.9 points above *last seen*: on the same events, V2 is
  right where *last seen* is wrong 74 times, and the reverse happens 39 times (p = 0.001, so it is
  not luck). It is 25 points above V1.
* **After more than 30 s away, V2 is better than V1, but only a little** (61.8 % vs 57.4 %). There
  are only 68 such events, and the difference is 6 events against 3, which could be chance.
* **In chained mode every method collapses** to 13–27 %. V2 is not better there. This is now the
  biggest open problem (section 4).

---

## 1. What changed from V1, and why

### Fix 1: distance first, heatmap as a helper

V1 asked the heatmap first ("who usually plays here?"), but the best clue is where each candidate
left the camera. V2 scores every candidate like this (one line each):

* **Reach radius:** r = a + speed × time away. This is how far he could have jogged.
* **Closeness:** c = exp(−½ (d / r)²), where d is the distance from his exit point to the entry
  point. It is 1 right at his exit point and close to 0 well beyond r.
* **Heatmap weight:** w = w_max × t / (t + t_half). It is 0 just after he left and grows towards
  w_max for long absences.
* **Score:** s = c × heat_prob ^ w.

*Tiny example (plot 8, top left):* Diatta comes back in 5 m from where he left 4 s earlier. V1's
heatmap preferred Cissé, whose exit point was 38 m away. V2 trusts the 5 m exit and names Diatta.

### Fix 2: a better quick match

V1's rule used 8 m/s (a sprint), so after 3 s almost anyone within 25 m "fitted". With two or more
fits, V1 handed the event to the heatmap. V2 uses the tuned realistic speed (2 m/s) and its own
tuned T (2 s). When two or more fit, the closest exit point wins, and the model is not asked.

*Tiny example (plot 8, middle left):* Aké left 1.2 m from the entry point 1.2 s ago, and Gakpo
also fits. V1 asked the heatmap, which said Gakpo. V2 takes the closest exit, Aké.

### Fix 3: group entries

When two or more teammates come back on the same frame, V1 named each one on its own and could give
two of them the same name. In V1, 17 of the 31 groups in the test had a repeated name. V2 builds a
table (newcomers × candidates) of V2 scores and solves it with the Hungarian algorithm
(`scipy.optimize.linear_sum_assignment` on −log score). That gives the best overall naming in which
no name is used twice.

*Tiny example (plot 8, middle right):* five Senegal players re-enter together. On its own, V2 would
call Diatta "Kouyaté", but that name fits another newcomer better, so the joint answer gives
Diatta his own name.

### New scoring mode: chained

*Independent* scoring (as in V1) tells the system the truth after every event. *Chained* scoring
doesn't: the system keeps its own names. If it names a player wrongly, that wrong name stays on him.
His next exit is stored under the wrong name, and the real owner of that name may be believed to
be "in camera", so he isn't even a candidate when he really comes back.

## 2. Chosen settings: tuned on validation only

* **Split:**
  * Frames 0–60 % of the half (0–51,764) build the heatmaps.
  * Re-entries in frames 60–70 % (51,765–60,392) are the **validation** ("practice") events.
    There are 170 of them.
  * The tuning code stops reading at 70 %. A unit test changes every test frame and checks that
    the tuning result does not change.
* **Grid search:** 4,320 settings, scored by V2's top-1 accuracy on validation. Ties are broken by
  how confident V2 is in the right answer (average log-probability). Then the heatmaps are rebuilt
  on frames 0–70 % (as in V1) and the test is run **once**.

| Setting | Tried | Chosen |
| --- | --- | ---: |
| speed (m/s) | 1.5, 2, 2.5, 3, 4, 5 | **2** |
| a, radius at zero time (m) | 1, 2, 3, 5 | **5** |
| w_max, heatmap weight | 0, 0.25, 0.5, 1, 2, 4 | **0.25** |
| t_half (s) | 2, 5, 15, 30, 60 | **15** |
| heatmap cell (m) | 5, 10 | **5** |
| T, quick-match time limit (s) | 2, 3, 5 | **2** |

**Validation top-1:** V2 76.5 %, *last seen* 67.1 %, V1 58.2 %, random 24.8 %.

**What the tuning plot (plot 4) shows:**

* **The heatmap matters, but only a little.** With w_max = 0 (distance only), V2 drops to 58 %.
  A small weight (0.25) gives the best result, and bigger weights slowly get worse.
* **The speed is a plateau.** The values from 1.5 to 5 m/s are within about 1 point of each
  other, as long as the other settings adjust. 2 m/s is a jog, not a sprint.
* **Caution:** 170 events is a small set, and one event is 0.6 points. Many settings are within 1–2
  points of the best, so the exact numbers are not precise. The pattern is the reliable part.

## 3. Results, V1 vs V2 (setting a, team known)

### Main table (top-1 / top-3 %, all 709 re-entries)

| Method | top-1 | top-3 | Hard (V1 set, 550) top-1 | Hard top-3 |
| --- | ---: | ---: | ---: | ---: |
| Random | 24.9 | 63.3 | 24.2 | 62.1 |
| Last seen | 76.3 | 95.2 | 71.5 | 94.0 |
| **V1 pipeline** | 56.0 | 87.2 | 45.5 | 83.8 |
| V1 + fix 1 only (distance first) | 79.5 | 95.8 | 75.8 | 94.7 |
| V1 + fix 2 only (better quick match) | 62.2 | 89.6 | 55.8 | 87.3 |
| V1 + fix 3 only (group entries) | 56.0 | 87.2 | 45.8 | 83.8 |
| **V2 full (fixes 1 + 2 + 3)** | **81.2** | **95.8** | **77.8** | **94.7** |

Extra ablation, V2 with one fix taken away:

| | top-1 | hard top-1 |
| --- | ---: | ---: |
| without fix 1 | 62.6 | 56.4 |
| without fix 2 | 81.2 | 78.0 |
| without fix 3 | 80.0 | 76.2 |

**Hard events** are V1's hard set: the 550 events V1's quick match did not decide. All methods are
scored on the same 550 events. V2's own quick match leaves 515 events undecided; on those, V2 gets
75.7 %, *last seen* 68.9 % and V1 51.8 %.

### By time away (top-1 %)

| Time away | n | Last seen | V1 | V2 |
| --- | ---: | ---: | ---: | ---: |
| < 1 s | 108 | 100.0 | 70.4 | 99.1 |
| 1–5 s | 253 | 87.7 | 58.1 | 90.5 |
| 5–30 s | 280 | 62.9 | 48.2 | **70.7** |
| > 30 s | 68 | 51.5 | 57.4 | **61.8** |

### Group entries, camera held, quick match (top-1 %)

| Events | n | Last seen | V1 | V1 + fix 3 | V2 without fix 3 | V2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Group entries (2+ teammates, same frame) | 80 | 61.3 | 35.0 | 35.0 | 62.5 | **73.8** |
| Single entries | 629 | 78.2 | 58.7 | 58.7 | 82.2 | 82.2 |
| Camera held at entry | 81 | 63.0 | 45.7 | 45.7 | 60.5 | 60.5 |
| Camera moving | 628 | 78.0 | 57.3 | 57.3 | 82.5 | 83.9 |

V1 counted 132 "same-frame" events, because it mixed the two teams. With the team known, only
same-team groups need joint naming: 80 events in 31 groups.

| Quick match | Rule | Decides | Right when it decides | Wrong |
| --- | --- | ---: | ---: | ---: |
| V1 | 8 m/s, T = 3 s, exactly one fit | 159 (22.4 %) | 92.5 % | 12 |
| V2 | 2 m/s, T = 2 s, closest fit | 194 (27.4 %) | **95.9 %** | 8 |

### Independent vs chained (top-1 / top-3 %)

| Method | Independent | Chained | Truth believed "in camera" | Longest wrong run | Right after a wrong | Misnamed on screen (mean) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 24.9 / 63.3 | 9.4 / 27.0 | 49 % | 41 | 11 % | 85 % |
| Last seen | 76.3 / 95.2 | 13.4 / 28.1 | 50 % | 71 | 13 % | 83 % |
| V1 | 56.0 / 87.2 | 23.4 / 46.1 | 42 % | 25 | 23 % | 71 % |
| V2 | 81.2 / 95.8 | 21.0 / 43.4 | 44 % | 45 | 19 % | 72 % |

The column headings mean:

* **Truth believed "in camera":** how often the true player wasn't even a candidate, because the
  system thought he was already on screen.
* **Longest wrong run:** the most wrong answers in a row.
* **Right after a wrong:** how often the event after a wrong one is right.
* **Misnamed on screen:** the average share of on-screen players carrying a wrong name.

### Takeaway in 3 bullets

* **Fix 1 is almost all of the gain.** Distance first, with a small heatmap helper: +23.5 points
  on its own. Fix 2 helps V1 (+6.2) but adds nothing once fix 1 is in. Fix 3 adds +1.2 overall,
  but +11 points on group entries (62.5 → 73.8 %), and it only works on top of good scores. On
  V1's weak scores it fixes 4 answers and breaks 4.
* **V2 is the best method in independent mode:** 81.2 % top-1 and 95.8 % top-3, beating
  *last seen* by 4.9 points (significant) and V1 by 25. It wins in every time-away bucket except
  the under-1-second one, where everything is near 100 %.
* **Honest (chained) scoring is a different story.** From an all-correct start, about 3 out of 4
  on-screen players carry a wrong name within a few minutes, and no method recovers on its own.
  V2's per-event accuracy does not fix that.

## 4. What V2 still gets wrong, and ideas for V3

| Problem | Evidence | Plot |
| --- | --- | --- |
| **Errors spread in chained mode.** One swap (A called B, B called A) is followed faithfully by the distance-first score, because the stored exit points are now under the wrong names. Methods that lean on the heatmap (V1) recover a bit more often (23 % vs 19 % "right after a wrong"), because the heatmap pulls a name back to the player's usual area. | Chained table above; the right panel of plot 7 climbs to 70–90 % misnamed. | 7 |
| **Long absences** (> 30 s): still only 62 %. After 20–30 s the exit point says little, and two players with similar roles look alike. | Time-away table | 2, 8 (bottom left) |
| **Camera held:** 60 % vs 84 % when moving. Players walk into a frozen triangle from wherever they are, often far from their exit point. | Group/camera table | 8 (bottom right) |
| **Neighbours in the formation:** Sabaly ↔ Koulibaly (RB/RCB), Kouyaté ↔ Mendy (the two CMs), Blind ↔ de Jong, Gakpo ↔ Dumfries. | Off-diagonal cells | 5 |

**Ideas for V3**, ranked by expected gain for the effort:

1. **Repair names, not just events** (large gain for chained mode, medium effort). Every few
   seconds, re-check all on-screen names together with the Hungarian algorithm. Use each track's
   whole history (all its positions so far, not just the entry point) against the heatmaps, and
   allow swaps. That is how a wrong name can be taken back.
2. **Teammate-relative heatmaps / formation** (medium gain, medium effort). Store positions
   relative to the visible teammates (left of the centre-backs, ahead of the midfield, and so on).
   That separates RB from RCB and the two CMs.
3. **Exit direction and speed** (medium gain, small effort). Move the reach circle along the
   direction he was running when he left, instead of keeping it centred on his exit point.
4. **Update heatmaps during the match** (small to medium gain, small effort). Add each identified
   player's frames to his heatmap as the match goes on, and count recent minutes more.
5. **Treat the held camera separately** (small gain, small effort). When the camera is frozen, use
   a wider radius and a larger heatmap weight.
6. **Tune on more data** (better reliability, small effort). Use more matches or both halves, so
   the validation set is bigger than 170 events.

## 5. Choices made and open questions

| Question | My choice |
| --- | --- |
| Quick-match radius in V2 | Kept V1's form, 3 m + speed × t capped at 25 m, with only the speed changed (to V2's tuned speed). The separate `a` is used only in the V2 score. |
| What tuning optimises | V2's top-1 on validation, one event at a time (no group step, which has no settings). Ties are broken by confidence in the right answer. |
| Settings used in "fix 1 only" / "fix 2 only" | The same tuned V2 settings; V1's parts keep V1's settings (8 m/s, T = 3 s, 5 m cells). |
| Groups | Same frame and same team in setting (a). Same frame, any team in (b), where the team is unknown. If there are more newcomers than candidates (possible in chained mode), the extra newcomers get no name and count as wrong. |
| Top-3 for group events | The assigned name first, then that newcomer's own ranking. |
| Chained mode start | Names are correct at the start of the test, because training and kick-off are labelled. From then on, the system only uses its own names. Duplicate names are possible for methods without fix 3. |
| Setting (b) | Uses the settings tuned in (a). It was not tuned separately. |
| "V1 numbers unchanged" | V1's code is untouched, and a test re-runs it and checks the saved V1 table. The V2 runner gives V1 the same ranking on every test event; this is checked on the real data in each run (`v1_identical_in_v2_runner: true`) and on synthetic data in a test. |
| Open: is the validation set big enough? | 170 events; see the caution in section 2. |
| Open: what should "chained" really allow? | Today a name is only decided when a player re-enters. A real system could also re-check names of players who stay in view (idea 1). That is probably the right next step, and it changes what "chained" measures. |

## Appendix: setting (b) team unknown (10.3 candidates on average)

| Method | top-1 | top-3 | hard (V1 set, 595) top-1 | chained top-1 |
| --- | ---: | ---: | ---: | ---: |
| Random | 12.4 | 36.3 | 12.1 | 4.7 |
| Last seen | 65.3 | 87.7 | 62.2 | 5.5 |
| V1 | 41.3 | 68.7 | 33.6 | 12.7 |
| V1 + fix 1 | 68.4 | 88.9 | 65.9 | 15.5 |
| V1 + fix 2 | 50.9 | 74.8 | 47.2 | 15.2 |
| V1 + fix 3 | 40.5 | 68.7 | 32.8 | 15.0 |
| **V2** | **70.8** | **89.3** | **68.2** | 11.0 |

## Plots (`reid/plots/v2/`)

1. `1_v1_vs_v2_top1.png`: V1, V2, *last seen* and random, top-1, on all events and on hard events.
2. `2_accuracy_vs_time_away.png`: V1, V2 and *last seen* on one chart, with the > 30 s zone shaded.
3. `3_ablation_fixes.png`: each fix added to V1 on its own, in points vs V1.
4. `4_validation_tuning.png`: validation score vs speed, heatmap weight, t_half and a.
5. `5_confusion_v1_vs_v2.png`: who is mistaken for whom, V1 and V2 side by side.
6. `6_entry_points_v1_vs_v2.png`: every entry point, right or wrong, decided by the quick match
   or by the model.
7. `7_chained_over_time.png`: rolling accuracy in chained vs independent mode, and the share of
   on-screen players with a wrong name.
8. `8_example_events.png`: six example events:
   * V1 wrong → V2 right, once for each fix: fix 1 (short absence), fix 1 (long absence), fix 2
     and fix 3;
   * V2 still wrong, twice: a long absence and a held camera.

   Each has a one-line reason.
