# reid V3: who is the player coming back into the camera?

Match 3812, first half. The test is the same as for V1 and V2: the same 709 re-entries in the
last 30 % of the half, with names hidden, and "team known" (setting a) as the main setting.
Scoring is **independent**: after each guess the system is told the truth, as in V1. Chained
mode is switched off for this version.

**Short answer: yes, V3 beats V2.** Top-1 rises from **81.2 % to 87.6 %** (+6.4 points). On the same
709 events, V3 is right where V2 is wrong 73 times, and the reverse happens 28 times. A gap that
large is very unlikely to be luck (p < 0.0001).

Rerun everything with `python -m reid.v3.evaluate`. The numbers are in
[results/v3_tables.md](results/v3_tables.md) and [results/v3_summary.json](results/v3_summary.json),
and the plots are in [plots/v3/](plots/v3/).

---

## 1. What changed from V2, and why

V3 is V2 with two changes. Everything else is the same:

- if only one candidate is left, it is him;
- otherwise the quick match runs (closest fit wins);
- otherwise the score is used: closeness × heatmap ^ w(time away);
- players entering together are named jointly (the Hungarian step).

### Fix A: carry on in the direction he was running

**Problem.** V2 draws the "where can he be now" circle around the point where the player left
the camera. Players often leave because they are running out of the picture, and they keep
running.

**Change.**

- When a player leaves, we measure his speed and direction from his last 0.5 s in the camera.
  If he was seen for less than half of that, his speed is set to zero.
- We then move the centre of his circle forward: **exit point + velocity × τ(t)**, kept inside
  the pitch. Here τ(t) = t_cap · (1 − e^(−t/t_cap)).
- For a short absence, τ is about the time away. For a long absence, it levels off at t_cap,
  because players slow down and turn.
- The circle's size stays as in V2 (a + speed · t). The quick match also measures from the new
  centre.

**Tiny example.** Gakpo leaves running at 3.4 m/s and comes back 3.4 s later, 6.6 m from where he
left. Dumfries left 3.7 s ago, 9.6 m from the entry. The two are close enough that V2's heatmap
tips it to Dumfries.

V3 moves Gakpo's centre 2 s of running forward. That point is about 5 m from the entry, so Gakpo
is now clearly the best fit. This is the top-left example in plot 7.

### Fix B: where a player stands *relative to his team*

**Problem.** Neighbours, such as a right-back and the right centre-back, share the same area of
the pitch. When the whole team moves up or back, both move together. So their maps of absolute
positions (V2's heatmaps) overlap a lot.

**Change.**

- At every moment we build a rough "team picture" from what the system knows. That is the
  teammates on screen now, plus the last point where each off-screen teammate left the camera.
  The goalkeeper is left out, and only past information is used.
- The **team centre** is the average of those points.
- Each player's heatmap is then built from **his position minus the team centre**, not from his
  position on the pitch.
- At a re-entry, we compute the newcomer's position relative to the current team centre and look
  it up in each candidate's relative heatmap.
- Training and test use the exact same code and the exact same moment in each frame, so the rule
  is the same in both. A unit test checks this.

**Tiny example.** Berghuis comes back after 17 s, 40 m from where he left. Six teammates are out,
and none of them left near the entry, so distance hardly helps and V2 picks Janssen. The entry is
3 m along and 23 m across from the team centre, which is exactly where Berghuis usually
stands *relative to his team*. V3 picks Berghuis. This is the top-right example in plot 7.

**How good is the rough team centre?** This is a diagnostic only, never used by the model. Compared
with the true centre of all 10 outfield players (from the answer key), the rough centre is off by
**1.9 m** typically. 90 % of the time it is off by less than 8.2 m. Along the pitch the typical
error is only 1.2 m. On average the picture has 10 points, about 6.6 of them on screen (plot 6).

## 2. Chosen settings, and how they were picked

The split is the same as in V2:

- frames 0–60 % build the heatmaps;
- the 170 re-entries in frames 60–70 % are the "practice" (validation) events;
- the test part (70–100 %) is never read during tuning.

V2's own settings stay as V2's tuning chose them: speed 2 m/s, a = 5 m, T = 2 s. Re-running V2's
tuning gives the same values. Then 5,504 combinations of the new settings were scored on the
practice events, and the best top-1 was kept (ties broken by how sure the model was about the right
answer). Plot 5 shows the curves.

| Method | heatmap | t_cap | velocity window | cell | w_max | t_half | practice top-1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V2 | absolute | 0 | – | 5 m | 0.25 | 15 s | 76.5 |
| V2 + fix A | absolute | 3 s | 0.5 s | 5 m | 0.25 | 15 s | 78.8 |
| V2 + fix B | relative x and y | 0 | – | 3 m | 1.0 | 60 s | 72.4 |
| **V3 (both)** | **relative x and y** | **3 s** | **0.5 s** | **5 m** | **0.25** | **60 s** | 77.1 |
| Extra: free pick | absolute | 5 s | 0.5 s | 10 m | 0.25 | 15 s | 79.4 |

**An important honest note about fix B.** On the 170 practice events, the plain absolute heatmap
scored **better** than both relative versions:

| Heatmap | practice top-1 |
| --- | ---: |
| absolute | 76.5 |
| relative in x and y | 72.4 |
| relative in x only | 71.8 |

The rule "keep the best variant" would therefore have switched fix B off. The task defines V3 as
"V2 + both fixes", so I did this:

- V3 uses the best *relative* variant (relative in x and y), and its other settings are tuned on
  practice events.
- The setting validation would have picked freely (absolute heatmap + fix A) is reported as an
  extra row, "free pick".

This was decided before the final test run. The 170 practice events are few (4 points ≈
7 events), so this practice result is weak evidence either way.

## 3. Results

### V2 vs V3 (team known, 709 test re-entries)

"Hard" means the 550 events V1's quick match did not decide. They are the same events for every
method.

| Method | top-1 | top-3 | hard top-1 | hard top-3 |
| --- | ---: | ---: | ---: | ---: |
| Random | 24.9 | 63.3 | 24.2 | 62.1 |
| Last seen | 76.3 | 95.2 | 71.5 | 94.0 |
| V1 | 56.0 | 87.2 | 45.5 | 83.8 |
| V2 | 81.2 | 95.8 | 77.8 | 94.7 |
| V2 + fix A (exit direction) | 84.2 | 96.3 | 80.7 | 95.5 |
| V2 + fix B (relative heatmaps) | 81.9 | 96.8 | 78.2 | 96.0 |
| **V3 (both fixes)** | **87.6** | **97.7** | **84.9** | **97.3** |
| Extra: free pick (fix A + absolute heatmap) | 85.2 | 97.3 | 81.6 | 96.7 |

**Is it more than chance?** Each row below counts, on the same events, how often only one of the
two methods is right. The p-value is the chance of a split this lopsided if both methods were
equally good.

| Comparison | only first right | only second right | p |
| --- | ---: | ---: | ---: |
| V3 vs V2 | 73 | 28 | < 0.0001 |
| V2 + A vs V2 | 27 | 6 | 0.0003 |
| V2 + B vs V2 | 59 | 54 | 0.71 (no real difference) |
| V3 vs V2 + A (does B add on top of A?) | 55 | 31 | 0.013 |
| V3 vs last seen | 94 | 14 | < 0.0001 |

### By time away (top-1 %)

| Time away | n | Last seen | V2 | V2 + A | V2 + B | V3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| < 1 s | 108 | 100.0 | 99.1 | 99.1 | 99.1 | 99.1 |
| 1–5 s | 253 | 87.7 | 90.5 | 97.2 | 91.3 | 96.8 |
| 5–30 s | 280 | 62.9 | 70.7 | 72.1 | 71.1 | **77.9** |
| > 30 s | 68 | 51.5 | 61.8 | 61.8 | 64.7 | **75.0** |

### Neighbour pairs (fix B's target)

Each count is a top-1 guess that swaps the two players, in either direction.

| Pair | events of either | V1 | V2 | V2 + A | V2 + B | V3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sabaly / Koulibaly | 61 | 10 | 5 | 4 | 1 | 1 |
| Koulibaly / Cissé | 60 | 10 | 5 | 4 | 1 | 1 |
| Kouyaté / N. Mendy (CM) | 67 | 5 | 5 | 3 | 2 | 1 |
| Blind / de Jong | 83 | 10 | 7 | 5 | 4 | 2 |
| Gakpo / Dumfries | 62 | 4 | 4 | 3 | 1 | 1 |
| **Total** | | 39 | **26** | 19 | 9 | **6** |

Plot 3 shows why. Sabaly's and Koulibaly's absolute maps overlap by 0.66 (1 = identical maps).
Their relative maps overlap by only 0.51: relative to the team, Sabaly is wide, while Koulibaly is
central and a bit higher.

For Blind / de Jong, the relative maps do *not* overlap less (0.69 vs 0.66). Their mix-ups still
dropped, partly through fix A.

### Other groups (top-1 %)

| Events | n | V2 | V3 |
| --- | ---: | ---: | ---: |
| group entries (2+ teammates on one frame) | 80 | 73.8 | 75.0 |
| camera held | 81 | 60.5 | **76.5** |
| camera moving | 628 | 83.9 | 89.0 |

The quick match:

- V2's decides 27.4 % of events and is right 95.9 % of the time.
- V3's decides 28.9 % and is right 97.6 % of the time.

The appendix (setting b, team unknown) shows the same pattern: V2 70.8 → V3 77.0 (90 vs 46
events, p = 0.0002). The full tables are in `results/v3_tables.md`.

### Main takeaways

- **V3 beats V2 clearly:** 87.6 % vs 81.2 % top-1, with p < 0.0001. On V1's hard events it rises
  from 77.8 to 84.9 %. It is now 11 points above "last seen".
- **Fix A pays off right away:** +3.0 points (27 vs 6 events). The gain is mostly at 1–5 s away
  (90.5 → 97.2 %). The quick match also gets more right.
- **Fix B does nothing on its own (+0.7, could be chance), but helps a lot on top of fix A:**
  +3.4 points (55 vs 31 events, p = 0.013). It is strongest where fix A cannot help: absences over
  30 s (61.8 → 75.0 %, only 68 events) and a held camera (60.5 → 76.5 %). It cuts neighbour
  mix-ups from 26 to 6.
  - My best explanation for this pattern: fix A fixes the short absences, so what is left is
    mostly long absences. There the heatmap matters more, and the relative heatmap is better at it.
  - On its own, fix B's settings (cell 3 m, w_max 1) let the heatmap push too hard on short
    absences, which costs about as many events as it wins. This is a guess, not proven.

## 4. What V3 still gets wrong, and ideas for V4

Plot 4 shows who is mistaken for whom. Plot 7 (bottom row) shows two typical misses.

- **Long absences with several players in reach.** After 20 s or more, two players' circles both
  cover the entry. The heatmap can tip it the wrong way. In the bottom-left example V3 is wrong and
  V2 is right: V3 also has new mistakes, 28 of them.
- **Held camera.** When the camera is held, players "enter" at the frame edge, not where they
  really are. This is 76.5 % now, up from 60.5 %, but still the weakest group.
- **Over 60 s away** (14 events): every method is at about 57 %.
- **Group entries** improve only a little (73.8 → 75.0). The free pick does better there (81.2).
- **Fix B depends on the team picture.** When few teammates have been seen recently, the centre
  is stale. The error peaks at 10–20 m for short spells (plot 6).

**How V3's results affect the planned V4 items:**

- **Partner / group model** ("who is usually seen next to whom"). Fix B shows that "where you are
  relative to teammates" carries real information. A partner model is the next step of the same
  idea: instead of one team centre, use the specific teammate standing near the entry. Neighbour
  mix-ups are already down to 6, so the gain may come more from long absences than from pairs.
  Groups of 3, 4, … can reuse the Hungarian step.
- **Re-checking names (chained mode).** V3 is 6 points better per event. That will not stop wrong
  names from spreading in chained mode (V2 dropped to 21 % there). Re-checking is still needed.
  Fix B also needs care there: in chained mode the team picture is built from the system's own,
  possibly wrong, names.
- **Fixing the frozen camera.** The held-camera group is still the weakest (76.5 %). The fix
  should treat "entering at the frame edge" as uncertain about position.
- **Cut-aways.** Not handled yet; they will look like long absences, where V3 is now best but
  still at about 75 %.
- **More data.** This is still one half of one match with 170 practice events. The practice set
  disagreed with the test about fix B. More matches would make tuning trustworthy, and would let
  us check whether the order "fix A first, then fix B" holds.

## 5. Choices made, and open questions

1. **V3 = both fixes, even though validation preferred the absolute heatmap.** See section 2.
   Validation's free pick (85.2 %) is reported as an extra row. On the test, V3 with both fixes
   did better (87.6 %), but that cannot be used to choose: it is reported, not tuned on.
2. **Disclosure.** While checking the code (that V3 at t_cap = 0 equals V2), I printed two untuned
   test numbers: a relative heatmap at V2's settings, and t_cap = 2. The rule for choosing settings
   was then fixed and run on validation only. Those numbers were not used to pick anything.
3. **Velocity:** from the last 0.5 s or 1 s (validation chose 0.5 s).
   - It is zero if the player was seen for less than half the window.
   - It is capped at 10 m/s against noisy positions.
4. **τ(t) = t_cap · (1 − e^(−t/t_cap))**, as suggested. t_cap was tried at 0, 0.5, 1, 2, 3, 5 and
   8 s. A shifted centre is kept inside the pitch; an exit point that is already outside is left
   as is when there is no shift, so that t_cap = 0 is exactly V2.
5. **Team picture timing.** On each frame:
   1. close the tracks that ended;
   2. move the tracks that continue;
   3. build the picture.

   Newcomers on that frame are not in it, but their last exit points are, since they count as
   off-screen. Training and test use this same order.
6. **No team centre known** (e.g. at kick-off): the centre is taken as (0, 0), so relative =
   absolute. This is the same in training and test, and it is rare.
7. **Team unknown (setting b):** each candidate's heatmap is looked up with **his own team's**
   centre. In independent mode, the names of on-screen players are known, so both team pictures
   can be built.
8. **The relative heatmap grid** is the same size as the pitch, centred on the team centre.
   Positions further out go into the edge cells, as in V1.
9. **Kept from V2:** speed, a and T. Only the new settings and the heatmap settings (cell, w_max,
   t_half) were re-tuned.
10. **Open question:** why fix B only helps together with fix A. Testing it on more matches would
    tell whether this is real or a quirk of this half.

## Plots (`reid/plots/v3/`)

1. `1_v2_vs_v3_top1.png`: V1, V2, V2 + A, V2 + B, V3, last seen and random; all events and hard events.
2. `2_accuracy_vs_time_away.png`: V2, V2 + A, V3 and last seen against time away.
3. `3_absolute_vs_relative_heatmaps.png`: Sabaly, Koulibaly, Blind and de Jong, on the pitch vs
   relative to the team.
4. `4_confusion_v2_vs_v3.png`: who is mistaken for whom, with the neighbour pairs boxed in red.
5. `5_validation_tuning.png`: t_cap, heatmap type and w_max on the practice events.
6. `6_team_centre_diagnostic.png`: rough vs true team centre, over time and as a histogram.
7. `7_example_events.png`: one fix-A win, with the running arrow and the shifted circle; one
   fix-B win, with the team centre and the relative heatmap; and two events V3 still gets wrong.
