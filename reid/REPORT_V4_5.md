# V4.5: four quick re-entry additions on top of V4.4, and chained baselines (Run A)

Match 3812, first half, fixed camera. Same split as V4.4:

- **Validation:** maps from 0–60 %, re-entries in 60–70 % (229).
- **Test:** maps from 0–70 %, re-entries in 70–100 % (831).

Settings were chosen on validation only, and the test was run once. All numbers come from
`reid/results/v4_5_summary.json` and `v4_5_tables.md`.

## In short

- **None of the four additions beats V4.4 on the test.**
  - V4.4: 89.0 % (95 % CI 86.9–91.0).
  - V4.5, with all four additions: 88.6 % (86.3–90.6).
  - The best single addition, the goalkeeper rule, reaches 89.2 % (86.9–91.2).
  - Every difference to V4.4 is within ±1.6 points and far from significant: p from 0.22 to 1.
- **On validation, two additions looked good.**
  - "Left together" took validation from 84.3 % to 85.6 %. On the test it fell from 89.0 % to
    88.6 %, and its target, group entries, went from 78.8 % to 75.2 %.
  - With only about 65 group entries in validation, its weight was chosen from a handful of cases.
- **The tighter empty slot was switched off by validation** (weight 0 was best). It changed
  nothing.
- **The goalkeeper rule fixes the E. Mendy vs Cissé case** (worked example 4).
  - It is the only addition that helps "long absence, many in reach": 66.1 % → 69.7 %, with 5
    fixed and 1 broken.
  - But it overrules 3 good exit points (V4.4: 1).
- **Chained mode is the real weak point for both versions.**
  - Chained top-1 is 18.3 % for V4.4 and 27.8 % for V4.5. V4's chained run on the same test part
    gave 25.6 %.
  - About 2 in 3 on-screen players carry a wrong name.
  - These are the starting numbers for Run B.
- **Recommendation for Run B: use V4.4 as the base.** The details are in section 6.

## 1. The four additions

All four follow V4.4's rules:

- **Compare candidates:** every clue is centred, so only differences between candidates count.
- **One gate for the whole event:** if V3's favourite left less than 5 s ago, no extra clue is
  used at all.
- **Small weight:** each clue's weight grows with time away, up to its tuned value c (the same
  curve as V4.4: 0 below 5 s).
- **Crowd rule:** this is unchanged inside V4.4's partner clue.

With weight 0, each addition gives exactly V4.4. The unit test checks this.

The formula:

    V4.5(X) = V4.4(X) + sum over additions k of  c_k · g(t_X) · centred clue_k(X)
    g(t) = 0 if t < 5 s, else (t − 5) / (t − 5 + 2)

### 1.1 Left together, come back together (target: group entries, 78.8 %)

- **Idea:** players who leave the camera together usually come back together. When 2 or more
  teammates enter on the same frame, prefer a set of names whose players left together.
- **Coach's view:** a full-back and a winger make an overlap and run out of the picture together.
  If two players come back on that wing, it is probably the same two.
- **How it works:**
  - Two candidates "left together" if they are on the same team, left within dt seconds of each
    other, and their exit points are within D m of each other.
  - In the joint naming (Hungarian matching), each possible set of names gets a bonus:

        c_group · B
        B = (pairs in the set that left together) / (newcomers − 1)
            + 1 if the set is exactly one whole departure group (the matching group size)

  - Newcomers settled by the quick match, or whose favourite left less than 5 s ago, keep their
    own name.
- **Settings chosen on validation:** c_group 0.5, dt 1 s, D 20 m.
- **Simplification (noted):** "entering together" means the same frame, as in V4.4's group
  naming. Entries 0.5 s apart are not grouped.

### 1.2 Memory of departures (target: neighbour pairs and "same spot")

- **Idea:** when a player leaves, remember who was next to him. If those same players are near the
  entry now, the newcomer is probably him.
- **Coach's view:** players leave the picture in little clusters: a duel, a pressing pair. The
  cluster tells you who is coming back.
- **How it works:**
  - At each exit, store the named players within 10 m (both teams), using their positions on the
    previous frame, so only the past is used.
  - At a re-entry:

        clue(X) = sum over X's remembered players who are on screen now of  k · exp(−½ (d / σ)²)

    where d is their distance to the entry, and k = 2 for X's structural partners, 1 for others.
- **Settings chosen on validation:** σ 5 m, partner boost 2, c 0.1, at every gap (no near-tie
  limit).

### 1.3 Tighter empty slot (target: long absences)

- **Idea:** after a long absence, a player returns to his place in the shape, if that place is
  still empty.
- **Coach's view:** the left-back comes back to the left-back position, unless someone is
  covering it.
- **How it works:** only candidates away longer than min_away seconds, and whose role slot (team
  centre + learned offset) has no on-screen teammate within 8 m, get a clue:

        clue(X) = −½ (distance(entry, slot) / spread)²

- **Settings:** validation preferred **weight 0** for every spread (3–8 m), threshold (15 / 20 /
  30 s) and gap. So the addition is off, and its row equals V4.4.

### 1.4 Goalkeeper rule

- **Idea:** a goalkeeper only comes back near his own goal.
- **Coach's view:** the keeper doesn't reappear at the halfway line.
- **How it works:**
  - From the training frames (on camera only), each learned goalkeeper's area is the box holding
    96 % of his positions.
  - clue(GK) = +1 if the entry is inside that box widened by the margin, otherwise −1. Outfield
    candidates get 0, and the clue is centred over all candidates.
- **Settings chosen on validation:** margin 5 m, c 1.0, at every gap.

## 2. Results

### Test (831 re-entries)

| method | top-1 | 95 % CI | top-3 | hard | group | held | moving | crowded | not crowded |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 23.9 | 22.7–25.1 | 61.2 | 23.5 | 15.5 | 25.1 | 23.8 | 26.5 | 22.9 |
| Last seen | 79.7 | 76.9–82.4 | 95.5 | 74.6 | 60.2 | 71.0 | 80.0 | 83.7 | 78.1 |
| V3 | 88.8 | 86.6–90.7 | 97.2 | 85.7 | 76.1 | 83.9 | 89.0 | 85.0 | 90.2 |
| **V4.4** | **89.0** | 86.9–91.0 | 97.1 | 86.0 | 78.8 | 83.9 | 89.2 | 85.5 | 90.4 |
| V4.4 + left together | 88.6 | 86.3–90.6 | 97.1 | 85.4 | 75.2 | 83.9 | 88.8 | 84.6 | 90.1 |
| V4.4 + departure memory | 89.0 | 86.9–91.0 | 97.0 | 86.0 | 76.1 | 83.9 | 89.2 | 85.0 | 90.6 |
| V4.4 + tighter empty slot | 89.0 | 86.9–91.0 | 97.1 | 86.0 | 78.8 | 83.9 | 89.2 | 85.5 | 90.4 |
| V4.4 + goalkeeper rule | 89.2 | 86.9–91.2 | 96.9 | 86.0 | 77.9 | 83.9 | 89.4 | 86.3 | 90.2 |
| **V4.5 (all four)** | **88.6** | 86.3–90.6 | 96.8 | 85.4 | 70.8 | 83.9 | 88.8 | 85.0 | 89.9 |

### Validation (229 re-entries)

| method | top-1 | 95 % CI | group |
| --- | ---: | --- | ---: |
| V3 | 83.4 | 78.6–88.2 | 72.3 |
| V4.4 | 84.3 | 79.0–88.6 | 72.3 |
| V4.4 + left together | 85.6 | 80.8–90.0 | 76.9 |
| V4.4 + departure memory | 84.7 | 79.9–89.1 | 73.8 |
| V4.4 + tighter empty slot | 84.3 | 79.0–88.6 | 72.3 |
| V4.4 + goalkeeper rule | 84.3 | 79.0–88.6 | 72.3 |
| V4.5 (all four) | 85.6 | 80.8–90.0 | 78.5 |

### Significance on the test

The test uses McNemar on the same 831 events; the last column is the bootstrap 95 % CI of the
paired difference.

| comparison | only first right | only second right | p | 95 % CI of the difference (points) |
| --- | ---: | ---: | ---: | --- |
| + left together vs V4.4 | 1 | 5 | 0.22 | −1.1 to 0.1 |
| + departure memory vs V4.4 | 3 | 3 | 1 | −0.6 to 0.6 |
| + tighter empty slot vs V4.4 | 0 | 0 | 1 | 0.0 to 0.0 |
| + goalkeeper rule vs V4.4 | 9 | 8 | 1 | −0.8 to 1.1 |
| V4.5 vs V4.4 | 11 | 15 | 0.56 | −1.6 to 0.7 |
| V4.4 vs V3 | 5 | 3 | 0.73 | −0.4 to 1.0 |
| V4.5 vs V3 | 13 | 15 | 0.85 | −1.4 to 1.1 |

What this means:

- Every CI of a difference contains 0, so no addition is shown to help or hurt.
- One event is 0.12 points. V4.5 is 4 events behind V4.4 on the test (11 fixed, 15 broken).
- Accuracy by time away (`v4_5_tables.md`): V4.5 differs from V4.4 only after 5 s.
  - The goalkeeper rule does best at 20–30 s (75.4 % vs 70.8 %) and > 30 s (73.0 % vs 71.4 %).
  - Left together loses at 20–30 s (66.2 %).

### Overruling a close exit point (213 test re-entries where V3 was right 203 times)

| version | broke | fixed |
| --- | ---: | ---: |
| V4.4 | 1 | 1 |
| + left together | 1 | 1 |
| + departure memory | 2 | 1 |
| + tighter empty slot | 1 | 1 |
| + goalkeeper rule | 3 | 1 |
| V4.5 | 4 | 1 |

## 3. Failure scenarios (V4.4's table, re-run)

Each cell gives the accuracy, then the re-entries fixed and broken compared with V4.4.

| scenario | n | V3 | V4.4 | + left together | + memory | + tight slot | + goalkeeper | V4.5 |
| --- | ---: | ---: | ---: | --- | --- | --- | --- | --- |
| neighbour pair | 443 | 83.5 | 84.2 | 83.3 (+1/−5) | 83.5 (+0/−3) | 84.2 (+0/−0) | 83.5 (+3/−6) | 81.9 (+3/−13) |
| build-up / settled play | 340 | 89.1 | 89.1 | 88.5 (+0/−2) | 89.1 (+0/−0) | 89.1 (+0/−0) | 88.5 (+2/−4) | 87.9 (+2/−6) |
| long absence, many in reach | 109 | 65.1 | 66.1 | 62.4 (+0/−4) | 67.0 (+3/−2) | 66.1 (+0/−0) | **69.7 (+5/−1)** | 64.2 (+6/−8) |
| crowded box | 227 | 85.0 | 85.5 | 84.6 (+0/−2) | 85.0 (+2/−3) | 85.5 (+0/−0) | **86.3 (+3/−1)** | 85.0 (+5/−6) |
| set-piece-like (players still) | 235 | 87.2 | 87.7 | 87.2 (+0/−1) | 87.2 (+2/−3) | 87.7 (+0/−0) | 88.1 (+2/−1) | 87.2 (+4/−5) |
| group entry | 113 | 76.1 | 78.8 | 75.2 (+1/−5) | 76.1 (+0/−3) | 78.8 (+0/−0) | 77.9 (+1/−2) | 70.8 (+1/−10) |
| switch of play | 188 | 89.9 | 90.4 | 89.9 (+1/−2) | 90.4 (+0/−0) | 90.4 (+0/−0) | 90.4 (+2/−2) | 89.9 (+2/−3) |
| same spot | 68 | 76.5 | 76.5 | 75.0 (+0/−1) | 76.5 (+0/−0) | 76.5 (+0/−0) | 76.5 (+0/−0) | 75.0 (+0/−1) |
| counter-attack / transition | 68 | 89.7 | 89.7 | 89.7 (+0/−0) | 91.2 (+1/−0) | 89.7 (+0/−0) | **92.6 (+3/−1)** | 92.6 (+3/−1) |
| thin data | 70 | 88.6 | 90.0 | 90.0 (+0/−0) | 88.6 (+0/−1) | 90.0 (+0/−0) | 90.0 (+0/−0) | 88.6 (+0/−1) |
| camera held | 31 | 83.9 | 83.9 | 83.9 (+0/−0) | 83.9 (+0/−0) | 83.9 (+0/−0) | 83.9 (+0/−0) | 83.9 (+0/−0) |

Which scenarios each addition improved:

- **Left together:** none. It was meant for group entries and broke 5 of them while fixing 1.
- **Departure memory:** long absence (+3/−2) and counter-attacks (+1). It did not help its
  targets: neighbour pair −3, same spot 0.
- **Tighter empty slot:** nothing, because it is off.
- **Goalkeeper rule:**
  - It improved long absence (+5/−1), crowded box (+3/−1) and counter-attacks (+3/−1).
  - It hurt neighbour pairs (+3/−6).
- **V4.5:** the additions interfere with each other. Its group-entry result (70.8 %) is worse
  than any single addition's: once the scores change, the joint naming with the bonus makes other
  choices.

## 4. Chained mode (test; the system keeps its own names)

In chained mode, the partners, the departure memory and the joint naming all use the system's own
names, which may be wrong.

| measure | V4.4 | V4.5 |
| --- | ---: | ---: |
| chained top-1 | 18.3 % (CI 15.8–20.9) | 27.8 % (CI 24.9–30.9) |
| chained top-3 | 40.4 % | 44.5 % |
| true player not among the candidates | 43.2 % | 40.9 % |
| on-screen players misnamed (mean) | 77.6 % | 67.0 % |
| on-screen players misnamed (last 5 min) | 87.2 % | 75.4 % |
| runs of wrong answers | 79 | 135 |
| mean wrong run | 8.6 | 4.4 |
| longest wrong run | 63 | 39 |
| recovers right after a mistake | 11.5 % | 22.4 % |

What this means (plot `4_chained.png`):

- **Once a few names are wrong, everything built on names goes wrong too.** In 4 re-entries out
  of 10, the real player is not even a candidate, because the system thinks he is already on
  screen.
- **V4.5 is less bad in chained mode** (27.8 % vs 18.3 %; the CIs do not overlap), even though it
  is not better in independent mode.
  - It recovers twice as often after a mistake, and its wrong runs are half as long.
  - Both are still far from usable.
  - For reference, V4's chained run on the same test part gave 25.6 %.
- **Chained mode is chaotic:** one early mistake changes every later decision. A 9-point gap
  between two versions that are equal in independent mode tells us mostly about luck in how errors
  spread, not about which clue is better.

This is the starting point for Run B: re-checking names over a few seconds.

## 5. Worked examples

All five are in plot `6_worked_examples.png`; the exact numbers for each are in
`v4_5_summary.json` → `worked_examples`.

1. **Left together (36.4 min).** 4 Netherlands players enter on the same frame: Aké, de Jong,
   Blind and Berghuis.
   - V4.4 named the 4th newcomer Gakpo ✗.
   - Berghuis and de Jong left together (within 1 s and 20 m), so the name set {…, de Jong,
     Berghuis} gets B = 0.33, while V4.4's set gets 0.
   - With weight 0.5 that is +0.17 in log score, enough to swap Gakpo for Berghuis ✓.
2. **Departure memory (37.9 min).** Truth Diallo; V4.4 said Diatta ✗.
   - V3: Diallo −0.38, Diatta −0.25. V4.4's partners add almost nothing.
   - The players Diallo left with are around the entry now, so memory adds +0.17 to Diallo and
     −0.16 to Diatta.
   - Totals: Diallo −0.22, Diatta −0.40. Diallo is named ✓.
3. **Tighter empty slot (36.4 min).** It was switched off by validation (weight 0).
   - The panel shows a long absence V4.4 gets wrong: truth Sabaly, guess Koulibaly, both away
     55 s.
   - With a 3 m spread, Sabaly's slot is 10 m from the entry, so his clue is −5.4. Koulibaly gets
     no clue (his slot is taken).
   - So even switched on, this clue would have pushed against the right player here.
4. **Goalkeeper rule: the E. Mendy vs Cissé case (41.5 min).**
   - V4.4 named the goalkeeper E. Mendy (away 68 s) for Cissé's re-entry (Cissé away 29 s),
     outside Mendy's area widened by 5 m.
   - V3 scores: Cissé −1.04, Mendy −0.39; V4.4's partners add nothing (+0.00).
   - The rule gives Mendy −1 and Cissé 0. After centring and the weight (g(t) close to 1):
     Cissé +0.15 → −0.88, Mendy −0.81 → −1.20. Cissé is named ✓.
   - The case quoted in REPORT_V4_4 (minute 36.7: Cissé away 38 s, Mendy away 118 s) was a V4.2
     mistake. V3, V4.4 and V4.5 already name Cissé there. All 12 test re-entries of Cissé with
     Mendy away for more than a minute are now right except one (44.0 min), which every version
     gets wrong.
5. **Still wrong in V4.5: a set piece in the box.** Truth Dia (away 24 s); V4.5 says the
   goalkeeper E. Mendy (away 27 s).
   - Both could have reached the entry. It is inside Mendy's own area, so the goalkeeper rule
     does not object.
   - Nothing in one frame separates them. Reason in one line: a crowded box at a set piece looks
     the same for a keeper and a striker until they move.

## 6. Recommendation for Run B

**Use V4.4 as the base.**

- V4.5 is not better in independent mode (88.6 % vs 89.0 %, 15 broken vs 11 fixed). Its
  additions interfere, especially in group naming.
- V4.5 is better in chained mode, but chained mode is what Run B will change. A base whose
  independent decisions are simpler and slightly better is the safer start.

Two pieces are worth carrying into Run B as evidence for the re-check, not as single-frame scores:

- **The goalkeeper rule.** It fixed the Mendy case and long absences (+5/−1). Use it as a hard
  "impossible" check: a goalkeeper cannot be named far from his area.
- **The departure memory.** It costs almost nothing and is natural evidence for a re-check: "the
  players he left with are around him now".

Left together should be dropped, or redone over several seconds. On validation it looked like the
best addition; on the test it broke group entries.

## 7. Choices made (simplest option, noted)

- **New clues:** they use V4.4's per-candidate gate shape g(t) (0 below 5 s), and each may also
  be limited to V3's near-ties (margin tuned: 0.5 or none).
- **Entering together:** means the same frame (as V4.4). Entries 0.5 s apart are not grouped.
- **Joint naming with the bonus:** for each newcomer, his top 5 names plus V4.4's Hungarian
  choice are tried; V4.4's choice wins ties.
- **Departure memory radius:** 10 m, fixed (as asked). Positions are from the frame before the
  exit.
- **Empty slot:** "empty" means no on-screen teammate within 8 m of the slot, fixed.
- **Goalkeepers:** the learned ones (V4.3's roles), not the roster. The area is the 2nd–98th
  percentile box of on-camera training positions.
- **V4.5:** each addition's own validation-chosen settings, combined without re-tuning them
  together.
- **Tuning ties:** broken by the mean log-probability of the truth; for "left together", by the
  smaller weight.
- **Export location:** the run reads the export from `D:\ball-in-view\exports` (the worktree has
  none); nothing there was changed.

## 8. Honesty note

- **Where the ideas came from:** all four additions were designed after studying V4.4's failures
  on this same test part (REPORT_V4_4.md: group entries, neighbour pairs, long absences, the
  Mendy case).
- **How the test was used:** the settings were chosen on validation only. Validation is small (229
  re-entries, 65 in group entries).
- **Test runs:** the settings were fixed before the first test run. The script was then run
  several times: a smoke run, a run that stopped at a typo in the plotting code, plot re-runs, and
  one check that looked up the Mendy events. All of them used the same decision code and settings,
  and gave identical tables. Only the plotting code changed after seeing the test.
- **What we can conclude:** none of the differences is significant. On this half, the four
  additions cannot be told apart from V4.4. They need another match.

## Plots (`reid/plots/v4_5/`)

1. `1_bars_with_ci.png`: top-1 with 95 % CIs for V3, V4.4, each addition and V4.5 (test and
   validation).
2. `2_accuracy_vs_time_away.png`: accuracy vs time away.
3. `3_failure_scenarios.png`: accuracy per scenario for V4.4, each addition and V4.5.
4. `4_chained.png`: chained mode, rolling accuracy and the share of misnamed players, V4.4 vs
   V4.5.
5. `5_validation_tuning.png`: validation tuning for each addition.
6. `6_worked_examples.png`: the five worked examples.
