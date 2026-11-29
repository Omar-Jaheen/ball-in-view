# reid V4: camera fix, V1–V3 again, and the partner model

Match 3812 (Senegal vs Netherlands), first half. The split is the same as before:

- frames 0–60 % build the heatmaps;
- frames 60–70 % are practice (validation);
- frames 70–100 % are the test.

Setting (a), team known. Every number comes from [results/v4_tables.md](results/v4_tables.md) and
[results/v4_summary.json](results/v4_summary.json). To rerun it all:
`python -m reid.v4.evaluate` (about 1.5 minutes).

**Short answers**

- **The camera fix works.** The camera is frozen on 27 % of frames instead of 42 %. Long freezes
  (over 30 s) went from 13 to 4.
- **V1–V3 all improve a little on the fixed camera, with the same settings.** V3: 87.6 % → 88.8 %.
- **V4 (the partner model) does not beat V3.** It scores 87.7 % vs 88.8 %. On the same events, V4 is
  right where V3 is wrong 25 times, and the reverse happens 34 times. A split that close can happen
  by chance, so the two are tied (p = 0.3). V4 helps after long absences and when several players
  come in together, but hurts after short absences.
- **V4 in chained mode (keeping its own names) gets only 25.6 % right.** Re-checking names is still
  the biggest open problem.

---

## 1. The camera fix

**What was wrong.** The pretend TV camera aims at the ball. PFF gives two balls:

- a **smoothed** ball (`ballsSmoothed`);
- a **raw** ball (`balls`).

When the smoothed ball was missing, the code tried the raw ball. But the raw ball is a **list** of
points, and the code read it as a single point. That always failed, so the camera kept its last
direction: it was "held" (frozen).

**What changed.** This is one small change in Omar's file `app/data_source.py`. A new helper,
`_raw_ball`, takes the **first valid point in the list**. If there is no ball at all, the camera is
still held, exactly as before.

The change is in its own commit (`a7c0b69`), so Omar can review or cherry-pick it. Its test is
`tests/test_raw_ball_list.py`. Results:

- Omar's 22 tests and the 5 new ones pass.
- The re-export agrees with the running app: **PASS, 0 mismatches**
  (`python -m app.export_check --match 3812 --samples 250`).

**What I found in the data:**

- The smoothed ball is missing on 36,194 of 86,276 frames (42 %).
- 12,938 of those have a usable raw ball.
- The other 23,256 (27 %) have **no ball at all**. On those the camera is still held, because there
  is nothing to aim at.

| | Before (frozen) | After (fixed) |
| --- | ---: | ---: |
| Frames with the camera held | 42.0 % | **27.0 %** |
| … in the test part | 44.0 % | 27.6 % |
| Held stretches | 72 | 102 |
| … longer than 5 s | 46 | 39 |
| … longer than 30 s | 13 | **4** |
| Longest held stretch | 77.5 s | 55.3 s |
| Typical (median) held stretch | 14.3 s | **3.1 s** |
| Total held time | 20.1 min | 12.9 min |
| Re-entries in the test part | 709 | **831** |
| … while the camera is held | 81 | 31 |

There are more held stretches after the fix, but they are much shorter: one long freeze is often
now broken into a few short gaps where the ball is truly missing. Because the camera moves more,
players come in and out more often, so the test part now has 831 re-entries instead of 709.

**Visual check** (plot `0_camera_fix.png`). It shows a stretch of 18 s that used to be frozen:

- **Before:** the camera stays at one angle the whole time (red, flat line).
- **After:** it follows the ball (green line). It lies exactly on the ball's direction (dotted), so
  the dotted line is hidden under it.

The old export is kept in `exports/3812_frozen/`. The new one is in `exports/3812/`, the default.
The V1–V3 results files in `reid/results/` (results.json, v2_summary.json, v3_summary.json) are
**unchanged**: they are the frozen-camera numbers. A unit test checks that V1, V2 and V3 still give
those numbers on the frozen export.

## 2. V1–V3 before vs after the fix

Same code, **same settings** (no re-tuning), so any change comes from the camera. The figure is
top-1, the share of re-entries where the first guess is right. The numbers of events differ
(709 → 831), so these are not the same events.

| Method | All | Top 3 | Hard cases | Camera held | Camera moving |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random | 24.9 → 23.9 | 63.3 → 61.2 | 24.2 → 23.5 | 24.4 → 25.1 | 24.9 → 23.8 |
| Last seen | 76.3 → **79.7** | 95.2 → 95.5 | 71.5 → 74.6 | 63.0 → 71.0 | 78.0 → 80.0 |
| V1 | 56.0 → 57.6 | 87.2 → 85.9 | 45.5 → 45.7 | 45.7 → 41.9 | 57.3 → 58.2 |
| V2 | 81.2 → **83.8** | 95.8 → 96.1 | 77.8 → 79.7 | 60.5 → 64.5 | 83.9 → 84.5 |
| V3 | 87.6 → **88.8** | 97.7 → 97.2 | 84.9 → 85.7 | 76.5 → 83.9 | 89.0 → 89.0 |
| (number of events) | 709 → 831 | | 550 → 615 | 81 → 31 | 628 → 800 |

By time away (top-1 %, before → after):

| Time away | Last seen | V1 | V2 | V3 |
| --- | ---: | ---: | ---: | ---: |
| < 1 s (108 → 146) | 100.0 → 100.0 | 70.4 → 74.0 | 99.1 → 99.3 | 99.1 → 99.3 |
| 1–5 s (253 → 326) | 87.7 → 89.3 | 58.1 → 58.9 | 90.5 → 91.4 | 96.8 → 96.6 |
| 5–30 s (280 → 296) | 62.9 → 63.5 | 48.2 → 49.0 | 70.7 → 72.6 | 77.9 → 79.1 |
| > 30 s (68 → 63) | 51.5 → 58.7 | 57.4 → 54.0 | 61.8 → 60.3 | 75.0 → 69.8 |

What this means:

- Everything moves up by 1–3 points. The order stays the same: V3 is best and well above last seen.
- The extra re-entries are mostly short absences, which are easy (< 1 s: 108 → 146).
- **V3 re-tuned on the new practice part** scores 88.6 %, against 88.8 % with the old settings. The
  old settings still work: the camera fix did not make them wrong. The re-tuned settings were
  a = 3, w_max 0.5, t_half 30 s and t_cap 8 s.

Plot: `8_before_after_camera_fix.png`.

## 3. V4: the partner model

**The idea.** Players have **usual partners**:

- a left-back is usually about 15 m behind his left winger;
- a striker is usually next to the defender marking him.

So if a player's partners are on screen, where they stand tells us where he probably is.

**What it learns** (from the first 60–70 % of the half, only frames where both players are on
camera, only the past):

- for every pair of players (P, X), teammates or opponents: **how often they are on camera
  together**;
- **where X usually stands relative to P**: a map of "X's position minus P's position", counted in
  5 m squares and lightly smoothed. Plot `3_partner_maps.png` shows three of these maps.

**Tiny example.**

- Diallo is Senegal's left-back and Sarr is his left winger. Sarr is usually 10–20 m further
  forward, on the same side.
- Someone in a Senegal shirt comes back in 15 m ahead of Diallo.
- Sarr's map says "that's my usual spot next to Diallo". Another Senegal player's map says "I am
  rarely there". So the partner clue favours Sarr.

**How it is used at a re-entry.** For each candidate X, every player on screen right now (with the
names the system gave them) is a possible partner P.

- Each partner says how much more likely than chance X is to be standing at the entry point, given
  where P is.
- These "votes" are averaged (a weighted geometric mean). A partner counts more when the two are
  often seen together, and when he is close to the entry point (weight halves roughly every 14 m;
  the distance scale is 20 m).
- Pairs seen together less than 5 s in training are ignored.
- No useful partner on screen → the clue is neutral (1), and V4 = V3 for that candidate.

**V4 score = V3 score × partner clue ^ u(time away).** The weight u grows with time away, like the
heatmap weight w:

- u(t) = u_max × t / (t + u_half);
- with u = 0, V4 is exactly V3 (checked by a unit test, and on all 831 test events).

Everything else is V3's pipeline: only one candidate → him; quick match; several newcomers named
together.

**Chosen settings** (practice part only: 229 re-entries, 541 settings tried; V3's own settings
unchanged):

| | partners | squares | distance scale | u_max | u_half | practice top-1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| V3 (u = 0) | – | – | – | 0 | – | 79.5 % |
| **V4** (defined in advance: both teams) | both | 5 m | 20 m | 0.25 | 2 s | **82.5 %** |
| Extra: teammates only | team | 10 m | no drop | 0.25 | 2 s | 82.1 % |
| Extra: opponents only | opp | 5 m | 20 m | 0.25 | 2 s | 82.5 % |
| Extra: free pick | = V4 | | | | | 82.5 % |

On the practice part the partner clue helped by 3 points (7 events). Plot `5_validation_tuning.png`
shows that a small weight is best (0.25); larger weights hurt.

## 4. Results on the fixed camera

831 test re-entries. "Hard" = the 615 that V1's quick match does not decide (the same for every
method). "Group" = 113 re-entries where 2+ teammates come in on the same frame.

| Method | All | Top 3 | Hard | Group | Held (31) | Moving (800) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 23.9 | 61.2 | 23.5 | 15.5 | 25.1 | 23.8 |
| Last seen | 79.7 | 95.5 | 74.6 | 60.2 | 71.0 | 80.0 |
| V1 | 57.6 | 85.9 | 45.7 | 39.8 | 41.9 | 58.2 |
| V2 | 83.8 | 96.1 | 79.7 | 75.2 | 64.5 | 84.5 |
| **V3** | **88.8** | 97.2 | **85.7** | 76.1 | 83.9 | 89.0 |
| **V4** | 87.7 | **98.0** | 84.9 | **80.5** | 74.2 | 88.2 |
| Extra: teammates only | 87.0 | 97.1 | 83.9 | 77.0 | 83.9 | 87.1 |
| Extra: opponents only | 88.3 | 97.5 | 85.7 | 76.1 | 77.4 | 88.8 |
| Extra: V3 re-tuned | 88.6 | 97.4 | 85.5 | 78.8 | 77.4 | 89.0 |

By time away (top-1 %):

| Time away | n | Last seen | V2 | V3 | V4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| < 1 s | 146 | 100.0 | 99.3 | 99.3 | 99.3 |
| 1–5 s | 326 | 89.3 | 91.4 | **96.6** | 92.6 |
| 5–30 s | 296 | 63.5 | 72.6 | 79.1 | **79.4** |
| > 30 s | 63 | 58.7 | 60.3 | 69.8 | **74.6** |

**Is the difference real?** Each row counts the events where only one of the two methods is right.

| Comparison | only the first right | only the second right | p | Verdict |
| --- | ---: | ---: | ---: | --- |
| V4 vs V3 | 25 | 34 | 0.3 | no real difference |
| V4 vs last seen | 104 | 37 | < 0.0001 | V4 clearly better |
| Teammates only vs V3 | 18 | 33 | 0.049 | slightly worse, probably real |
| Opponents only vs V3 | 22 | 26 | 0.67 | no real difference |

Neighbour pairs (top-1 mix-ups, V3 → V4):

| Pair | V3 → V4 |
| --- | --- |
| Sabaly/Koulibaly | 1 → 1 |
| Koulibaly/Cissé | 2 → 2 |
| Kouyaté/N. Mendy | 1 → 2 |
| Blind/de Jong | 3 → 2 |
| Gakpo/Dumfries | 2 → 1 |

They were already rare with V3.

The quick match decides 32.5 % of re-entries for V3 and V4, and is right 98.1 % of the time.

**Main takeaways**

- **V4 does not beat V3** (87.7 vs 88.8 %, 25 vs 34 events, could be chance). The 3-point gain on
  the practice part (229 events) did not carry over to the test.
- **Partners help where the exit point says little:**
  - long absences: over 30 s, 69.8 → 74.6 %;
  - players coming in together: 76.1 → 80.5 %;
  - top 3: 97.2 → 98.0 %.
- **Partners hurt after short absences** (1–5 s: 96.6 → 92.6 %). Validation picked u_half = 2 s, so
  the partner clue reaches almost its full weight after a few seconds. At that point the exit point
  and running direction are still much better clues, and a partner's "usual place" can outvote
  them. Plot `6_example_events.png`, bottom left, shows exactly this: Diallo, away 3 s, is pulled
  to Diatta.

Plots: `1_v1_to_v4_top1.png`, `2_accuracy_vs_time_away.png`, `4_confusion_v3_vs_v4.png`,
`6_example_events.png`.

## 5. V4 in chained mode: the baseline for re-checking names

In chained mode the system keeps **its own** names. Exit points, the team picture and the partners
all use those possibly wrong names. V1–V3 were not run in chained mode this time, as asked.

| Measure | V4 chained |
| --- | ---: |
| Top-1 | **25.6 %** (top 3: 43.9 %) |
| Re-entries where the true player is not even a candidate (the system thinks he is on screen) | 42.0 % |
| On-screen players with a wrong name (average) | 68.3 % |
| … in the last 5 minutes | 79.3 % |
| Runs of wrong answers | 127, on average 4.9 long |
| Longest run of wrong answers | 36 re-entries |
| Right just after a wrong answer (recovery) | 20.4 % |

What this means for re-checking (plot `7_chained_v4.png`):

- Case by case V4 is right 88 % of the time, but when it lives with its own names it is right only
  26 % of the time. Within about three minutes most on-screen players carry a wrong name, and the
  rate never comes back down for long.
- **The main failure is "the true player is believed to be on screen"** (42 %): after a swap, the
  real player is never a candidate again until the wrong name leaves the picture. A re-check
  function must be able to **take a name back** from a player on screen, not only name newcomers.
- The partner clue makes this a little riskier: it uses the names of the players on screen, so
  one wrong name can mislead the next guess too. A re-check should come before partners are
  trusted in chained mode.
- For comparison only: V2 chained was 21.0 % on the frozen camera. The events and the camera
  differ, so this is not a fair comparison.

## 6. What V4 still gets wrong, and ideas for groups of 3+

- **Short absences** (1–5 s), see above. Simple fix to try: let the partner weight start later
  (a large u_half, or u = 0 until about 5 s away). That has to be chosen on a practice set, not
  this test.
- **Partners say where a player usually is, not where he is today.** During a counter-attack or a
  set piece, the usual offsets break down (plot 6, bottom right: Janssen vs Gakpo after 20 s).
- **Few practice events:** 229 again. Choosing settings on so few events moved V4 the wrong way.
  More matches are needed.
- **Groups of 3+ partners.** Today every partner votes on his own and the votes are averaged. A
  next step:
  1. learn small **units** (back four, midfield three, front three) and where each member stands
     relative to the unit's centre;
  2. when most of a unit is on screen, the missing members' spots are well defined;
  3. a newcomer close to a missing member's spot is probably him.

  This is the partner idea and fix B (relative to the team) combined, at the level of the unit.
  Combined with group matching it could also help when several players come in together, where
  V4 already gains 4 points.

## 7. Choices made and open questions

1. **Branches.** `zeyad/reid-v4` was made from `zeyad/reid-v3`, as asked. The presentation site is
   on `zeyad/reid-site` and is not on this branch. The tag `reid-v3-done` marks V3.
2. **Camera fix:** the first valid point in the raw list is used. In this match the list never
   held two valid points at once (each frame had 0 or 1), so "first" never had to choose. When
   there is no ball at all the camera still holds, as before.
3. **Old vs new files.** The frozen export is in `exports/3812_frozen/`; the fixed one is the
   default `exports/3812/`. The old results files stay where they were. The V2/V3 tests that check
   "numbers unchanged" now read the frozen export (only the path in those tests changed; no V1–V3
   code changed).
4. **Partner counting** uses every third frame (10 per second) to save time. Pairs together less
   than 50 of those frames (5 s) are ignored. The offset map covers ±60 m along and ±45 m across
   the pitch, in 5 or 10 m squares, with light smoothing.
5. **Robustness option.** I added a "mix" option: blending a partner's vote with "no information",
   so one unlikely partner cannot veto a candidate. It was tried on validation. V4 did not choose
   it; opponents-only did.
6. **Disclosure.** While checking the code (that u = 0 gives V3), I printed V4 test scores for a few
   untuned settings (all lower than V3). Nothing was chosen from them: all settings come from the
   practice part, and the test was run once with those settings.
7. **Group entries are 113 now** (31 groups before the fix had 80 events). More camera movement
   means more players enter on the same frame.
8. **Open question:** would V4 beat V3 if the partner weight started later? That needs a fresh
   practice set or more matches to answer fairly.

## Plots (`reid/plots/v4/`)

0. `0_camera_fix.png`: the camera direction over a stretch that used to be frozen, before vs after.
1. `1_v1_to_v4_top1.png`: V1–V4, last seen and random, on all and hard events (fixed camera).
2. `2_accuracy_vs_time_away.png`: last seen, V2, V3 and V4 against time away.
3. `3_partner_maps.png`:
   - Sarr relative to Diallo;
   - Bergwijn relative to Koulibaly (opponents);
   - Dumfries relative to Gakpo.
4. `4_confusion_v3_vs_v4.png`: who is mistaken for whom, with the neighbour pairs boxed.
5. `5_validation_tuning.png`: the partner weight, the distance scale and u_half on practice events.
6. `6_example_events.png`: two events where the partner clue fixed V3, and two still wrong, each
   with a one-line reason.
7. `7_chained_v4.png`: V4 in chained mode, rolling accuracy and the share of misnamed players.
8. `8_before_after_camera_fix.png`: V1–V3, last seen and random, before vs after the camera fix.
