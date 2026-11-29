# Why didn't V4's partner clue help? Diagnostics

This is for understanding only. Nothing was re-tuned and no model was changed, and the V1–V4
results are untouched.

To rerun: `python -m reid.v4.diagnose` (about 1 minute). It writes:
- [results/v4_diag_tables.md](results/v4_diag_tables.md): all the tables;
- [results/v4_diag_events.md](results/v4_diag_events.md): every event, step by step;
- `results/v4_diag.json`;
- the plots in `plots/v4_diag/`.

Everything is measured on two parts of the half, kept separate and labelled:

| Part | Maps learnt from | Re-entries | Same as |
| --- | --- | --- | --- |
| **Validation** | frames 0–60 % | 60–70 %: 229 re-entries (222 with 2+ candidates) | V4's tuning |
| **Test** | frames 0–70 % | 70–100 %: 831 re-entries (803 with 2+ candidates) | V4's results |

As a check, the script reproduces V4's reported test numbers exactly: V3 88.8 %, V4 87.7 %.

**In one paragraph.** The partner clue is calculated as intended, and no bugs were found. Its
problems are in the design:
- **It is used too early.** Before about 5 s away, where the player left is a much better clue.
- **It listens to everyone.** About 9 on-screen players vote on every re-entry. "Partnership
  strength" is almost the same for every pair, so it does not pick out real partners.
- **It never asks whether the partners agree.** When the 3 nearest voters agree, the clue alone is
  right 82–88 % of the time; when they disagree, only 53–56 %.

V4 lost most where V3 had a near-tie between two players who had both just left close to the
entry. There a small partner term tipped the decision the wrong way.

---

## 1. The calculation, exactly as the code does it

### 1a. Learning the partner maps (`reid/v4/partner.py`)

- **Which frames.**
  - `train_partners` (line 88) walks frames 0 up to the end of the learning part (60 % or 70 %).
  - It takes every 3rd frame, i.e. 10 per second (`SAMPLE_STEP = 3`, line 32).
  - It only sees the camera view, so **only players inside the camera** count.
- **Which pairs.**
  - On each frame, every ordered pair (P, X) of two different on-camera players, teammates or
    opponents, goalkeepers included.
  - `together[P, X]` counts the frames where both are on camera (line 111).
  - `seen[X]` counts the frames where X is on camera (line 104).
- **Offset direction.**
  - What is counted is **X's position minus P's position** (line 112): "where X stands, seen from
    P".
  - The map covers ±60 m along the pitch and ±45 m across (lines 30–31), in 5 m squares (V4's
    setting), so 24 × 18 = 432 squares.
  - An offset further out goes into the edge square (lines 56–59).
- **Smoothing.** After counting, each map is blurred once with a [1 2 1] × [1 2 1] / 16 filter
  (lines 75–85, applied at line 114). Each square shares a quarter of its count with its
  neighbours.
- **Normalisation and floor.**
  - Map value = (smoothed count + 0.5) / (total count + 0.5 × 432) (line 68, `ALPHA = 0.5` at
    line 34).
  - So every pair's map adds up to 1, and no square is ever exactly 0. That is the floor.
  - The code then uses **ratio = map value × 432** (line 69): "how many times more likely than
    chance". 1 means no information.
- **Partnership strength** (lines 71–72) is `together[P, X] / seen[X]`: the share of X's
  on-camera time that P was on camera too.
- **Minimum.** A pair must have been on camera together at least 50 sampled frames, which is 5 s
  (`MIN_TOGETHER`, line 33, used at line 130). Only 2 of the 462 pairs fail this.

### 1b. At a re-entry (`reid/v4/replay.py` and `reid/v4/partner.py`)

- **Who votes.**
  - `partners` (replay.py line 107) = every player on screen at that moment who already has a
    name, from **both teams, goalkeepers included**.
  - Newcomers entering on the same frame are **not** in it: they only get their name later, at
    line 135.
  - Candidates are by definition outside the camera, so they never vote for themselves (and line
    125 skips a partner who is the candidate, just in case).
  - V4 uses both teams (`who = "both"`, so the filter at lines 127–129 lets everyone through).
- **One vote per on-screen player P, for candidate X** (lines 124–137):
  1. distance `d` = from P to the entry point;
  2. distance weight `dw = exp(−d / 20)` (line 133). It is 1 at 0 m, 0.61 at 10 m, 0.37 at 20 m
     and 0.08 at 50 m;
  3. weight `w = strength(P, X) × dw` (line 133);
  4. look-up: the square of **entry − P** in the (P, X) map. That is the same direction as in
     training, "X seen from P" (line 136);
  5. vote = `log(ratio)` (line 69). It is positive if X is often there relative to P, and negative
     if rarely.
- **Combining the votes** (line 138): the log clue for X is the weighted mean of the votes,
  Σ (w × vote) / Σ w. If nobody votes, it is 0, which means a neutral clue of 1.
- **No normalisation across candidates.** Each candidate's clue is worked out on its own, and they
  are only compared at the very end.

### 1c. Into the final score (`reid/v4/replay.py`)

- **u(t) = 0.25 × t / (t + 2)** (lines 43–50), where t is the candidate's time away in seconds.
  It is 0.08 after 1 s, 0.13 after 2 s, 0.18 after 5 s, 0.21 after 10 s and 0.23 after 30 s, and
  0.25 if he was never seen.
- **V4 log score = V3 log score + u × log clue** (lines 53–58).
- The scores are turned into probabilities and the highest wins (line 61). The quick match still
  goes first and is not changed (line 63). Several newcomers are named together exactly as in V3.

### 1d. A worked example (test part, Diallo vs Sarr, one of plot v4/6's examples)

A Senegal player comes back in. The two leading candidates are:
- **Diallo** (left-back): away 24 s; his expected spot is 16 m from the entry;
- **Sarr** (left winger): away 10 s; only 3.8 m.

Seven players are on screen. Take the nearest one, **Dumfries**, 5 m from the entry:
- distance weight = exp(−5/20) = **0.79**;
- strength for Diallo = 0.77, so w = 0.77 × 0.79 = **0.61**;
- the entry is (+5 m, +1 m) from Dumfries. In the "Diallo seen from Dumfries" map that square has
  ratio **23.6**: Diallo is 23.6 times more often there than chance;
- vote = log 23.6 = **+3.16**.

For Sarr, the same square has ratio 15.8, so his vote is +2.76.

Doing this for all 7 players and taking the weighted means gives:

| | V3 log score | Log clue (as a ratio) | u | Partner term (u × log clue) | V4 log score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Diallo | −0.22 | +2.28 (9.7×) | 0.231 | +0.53 | **+0.30** |
| Sarr | −0.17 | +0.67 (2.0×) | 0.208 | +0.14 | −0.04 |

Sarr's clue is low because several players (de Ligt, Noppert, Gueye) say "Sarr is rarely there
relative to me". For example, de Ligt's vote for Sarr is −4.0.

V3 had Sarr ahead by only 0.05. The partner term moved it by +0.39 towards Diallo, so **V4 is right
and V3 wrong**.

---

## 2. Real events, step by step

The full tables, with every on-screen player's strength, distance weight, look-up and vote, are in
[results/v4_diag_events.md](results/v4_diag_events.md). The pictures:
- `3_breakdown_plot6_examples.png`;
- `4_breakdown_short_absence.png`;
- `5_breakdown_long_absence.png`.

On the pictures:
- each line joins an on-screen player to the entry, and its thickness is his weight;
- green means his vote favours the truth, red means it favours the other candidate.

"Which term decided" compares the two candidates: the margin in V3's score, and how far the partner
term moved it.

| Group | Event | V3 margin | Partner term | What happened |
| --- | --- | ---: | ---: | --- |
| plot v4/6, fixed | Diallo vs Sarr, away 24 s | Sarr by 0.05 | +0.39 to truth | partner term flipped it, right |
| plot v4/6, fixed | Gakpo vs Blind, away 4 s | Blind by 0.07 | +0.22 to truth | partner term flipped it, right |
| plot v4/6, still wrong | Diallo vs Diatta, away 3 s | truth by 0.33 | −0.69 | partner term flipped it, **wrong** |
| plot v4/6, still wrong | Gakpo vs Janssen, away 20 s | Janssen by 0.22 | −0.05 | both wrong, nothing flipped |
| V3 right, V4 wrong, 1–5 s | Bergwijn vs de Jong | truth by **0.01** | −0.01 | tiny tie flipped |
| V3 right, V4 wrong, 1–5 s | Cissé vs Kouyaté, both away 3 s | truth by **0.02** | −0.07 | tie flipped |
| V3 right, V4 wrong, 1–5 s | Diallo vs Kouyaté, both away 4 s | truth by **0.01** | −0.07 | tie flipped |
| V4 right, V3 wrong, > 30 s | Sabaly vs Koulibaly | Koulibaly by 0.04 | +0.06 | tie flipped, right |
| V4 right, V3 wrong, > 30 s | Dia vs Sarr | Sarr by 0.02 | +0.08 | tie flipped, right |
| V4 right, V3 wrong, > 30 s | Kouyaté | truth by 0.10 | +0.27 | V3 lost it in the group step |

What this means:
- **Almost every flip happens when V3 is nearly tied.** The partner term is small: usually under 0.1,
  and rarely above 0.5. So it only decides when V3 has two players at almost the same score.
- **After 1–5 s, the near-tie is two players who left the camera at almost the same spot a few
  seconds ago.** For example, Cissé and Kouyaté both left 3 s earlier, right next to the entry.
  Here the partners voted the wrong way. They describe where a player usually stands, but a
  tangle of players in one corner is not a usual position.
- **After > 30 s, the near-tie is two players whose exit points are both old.** Here the partners
  tipped it the right way.

---

## 3. Bug checks

| Check | Result | How |
| --- | --- | --- |
| Offset direction is the same in training and at a re-entry | **PASS** | Training stores X − P (partner.py:112); the look-up uses entry − P for candidate X (line 136). Test with a made-up pair where X is always 10 m right of P: the vote for an entry 10 m right of P is +3.96, for 10 m left −0.66. |
| Team sides / pitch orientation are the same in training and test | **PASS** | Only period 1 is in the export. The maps, validation and test all come from the same half, so nobody changes ends, and positions are used as stored (no flipping). Note: this must be handled once the second half is added. |
| Players entering on the same frame are not each other's partners | **PASS** | 0 of 1,060 re-entries (validation + test) had a same-frame newcomer among the partners. |
| Only past frames are used for the maps | **PASS** | Validation maps use frames before 51,765, and validation re-entries start at 51,765. Test maps use frames before 60,393, and test re-entries start at 60,393. The unit test that changes future frames gives identical maps. |
| With u = 0, V4 = V3 exactly | **PASS** | 831 test re-entries, identical rankings. |
| Normalisation: no player gets large values just for having more data | **PASS, with a bias** | Every pair's map adds up to 1, so more data does not mean bigger values. But **central midfielders get higher clues on average**: their maps are wide and fit most entry points. See below. |

The range of log clues over all candidates:

| | Min | 5 % | Median | 95 % | Max | Candidates with clue exactly 0 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | −3.95 | −2.77 | +0.65 | +2.54 | +3.19 | 19.8 % (see note) |
| Test | −4.09 | −2.77 | +1.24 | +2.48 | +3.29 | 0.5 % |

The average log clue per player, as a candidate on the test part:
- highest: Kouyaté +1.42, de Jong +1.30, N. Mendy +1.29 (all central midfielders);
- lowest: the two goalkeepers (−0.19, −0.41) and Sarr (+0.29).

So no single player always gets a huge clue. But midfielders start with an advantage of about one
log point over wide players. At u ≈ 0.2 that is worth about 0.2 in the score, which is enough to tip
near-ties.

Note on validation: 26 validation re-entries (12 %) had **nobody on screen**. All of them came at
minutes 31.0, 32.4 and 32.7, when the picture was empty and several players then came in together.
With no partner to ask, the clue is neutral there. This is not a bug.

---

## 4. Measurements to guide a redesign

All tables cover re-entries with 2 or more candidates. "Clue alone" means picking the candidate with
the highest partner clue and nothing else. A tie counts as a fair share: right 1/2 of the time
between two, and so on.

### 4.1 Partner clue alone vs exit point alone, by time away (top-1 %)

"Exit alone" = V3's closeness only (distance from the expected spot, with the circle); no heatmap,
no partners. V3 and V4 = the real decisions.

| Time away | Validation n | Exit alone | Clue alone | V3 | V4 | Test n | Exit alone | Clue alone | V3 | V4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| < 1 s | 18 | **100.0** | 66.7 | 100.0 | 100.0 | 143 | **97.9** | 56.6 | 99.3 | 99.3 |
| 1–2 s | 36 | **97.2** | 72.2 | 100.0 | 100.0 | 117 | **90.6** | 63.2 | 99.1 | 99.1 |
| 2–5 s | 45 | **75.6** | 62.6 | 97.8 | 97.8 | 200 | **79.0** | 61.5 | **95.0** | 88.5 |
| 5–10 s | 27 | 48.1 | **70.7** | 96.3 | 92.6 | 121 | 53.7 | **62.0** | 79.3 | 78.5 |
| 10–20 s | 53 | 37.7 | **69.8** | 60.4 | **69.8** | 101 | 58.4 | **67.3** | 82.2 | 81.2 |
| 20–30 s | 32 | **46.9** | 28.1 | 65.6 | 62.5 | 64 | 48.4 | **56.5** | 70.3 | **75.0** |
| > 30 s | 11 | **54.5** | 46.3 | 63.6 | 54.5 | 57 | 52.6 | **77.2** | 66.7 | **71.9** |

What this means:
- **Below 5 s the exit point is much better** (76–100 % against 57–72 %).
- **From 5–10 s on, the clue alone beats the exit alone** in both parts. The exceptions are 20–30 s
  and > 30 s on validation, where there are only 32 and 11 events.
- **V4's whole loss on the test is at 2–5 s:** 95.0 → 88.5 %.

Plot: `1_clue_vs_exit_by_time_away.png`.

### 4.2 Nearest k on-screen players, same team vs both teams (clue alone, top-1 %, all time-aways)

| Partners used | k = 1 | 2 | 3 | 5 | all (V4) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation, same team only | 52.9 | 55.7 | 57.5 | 56.6 | 57.9 |
| Validation, both teams | 56.0 | 61.9 | 61.9 | **62.3** | 61.4 |
| Test, same team only | 51.5 | 57.6 | 58.3 | 58.8 | 58.7 |
| Test, both teams | 58.6 | 57.8 | 61.5 | **63.2** | 62.4 |

What this means:
- **Both teams is better than same team only**, by about 4–5 points in both parts. Opponents are
  useful partners: a striker and the defender marking him.
- **The 5 nearest are about as good as everyone**, slightly better: the far players add little,
  because the 20 m distance weight already shrinks them.

The full table by time away is in `results/v4_diag_tables.md`. Plot: `2_nearest_k.png`.

### 4.3 Confidence groups (clue alone, top-1 %)

**Agreement of the 3 nearest voters.** Each on-screen player "points" at the candidate he votes for
most. Do the 3 nearest point at the same one?

| | Validation n | Clue alone | V3 | V4 | Test n | Clue alone | V3 | V4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nearest voters agree | 75 | **88.0** | 93.3 | 94.7 | 266 | **82.0** | 91.4 | 92.1 |
| Nearest voters disagree | 121 | 56.2 | 76.0 | 76.9 | 531 | 53.1 | **86.8** | 84.7 |
| Nobody on screen / 1 voter | 26 | 9.1 | 84.6 | 84.6 | 6 | – | – | – |

**Strong partners near the entry.** "Strong" = partnership strength in the top quarter of all pairs
(≥ 0.83).
- The **true player's** strong partners: this uses the truth, so it is for diagnosis only.
- **V3's top candidate's** strong partners: the system could use this.

| Strong partners within 20 m | Validation, truth's | Validation, V3's top (usable) | Test, truth's | Test, V3's top (usable) |
| --- | ---: | ---: | ---: | ---: |
| 0 | 34.5 (n 62) | 38.4 (n 66) | 54.1 (n 139) | 56.0 (n 145) |
| 1 | 65.9 (n 41) | 65.0 (n 40) | 53.0 (n 198) | 53.6 (n 196) |
| 2 | 55.3 (n 38) | 56.4 (n 39) | 65.3 (n 202) | 63.6 (n 198) |
| 3+ | **82.7** (n 81) | **81.8** (n 77) | **71.6** (n 264) | **71.6** (n 264) |

(The same within 10 m is in `results/v4_diag_tables.md`. It shows the same pattern with smaller
groups.)

What this means:
- **Agreement is the clearest confidence signal.** The clue alone is right 82–88 % of the time when
  the 3 nearest agree, and 53–56 % when they disagree, on both parts.
- **More strong partners nearby also helps** (3+ → 72–82 %), but less sharply and less steadily
  (on the test, 1 is no better than 0).
- The system can use both signals: the "V3 top" column is almost the same as the "truth" column.

### 4.4 How strong the clue is, and how often it overrules a close exit point

The ratio between the best and the second-best candidate's clue, by time away (test; validation is
in the tables file):

| Time away | < 1 s | 1–2 s | 2–5 s | 5–10 s | 10–20 s | 20–30 s | > 30 s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Median clue ratio | 1.37 | 1.55 | 1.55 | 1.79 | 1.52 | 1.42 | 1.82 |
| 90th percentile | 3.6 | 12.2 | 7.2 | 12.8 | 6.4 | 6.2 | 28.6 |
| Median after u | 1.06 | 1.07 | 1.08 | 1.11 | 1.10 | 1.07 | 1.19 |

So after the weight u, the partner term usually changes a candidate's odds by only 6–19 %. It
decides only when V3 is nearly tied, as in section 2.

**Overruling a close exit point.** These are re-entries not decided by the quick match where the
true player's expected spot is within 5 m of the entry:

| | Validation | Test |
| --- | ---: | ---: |
| Such re-entries | 60 | 204 |
| V3 right | 53 | 194 |
| V4 right | 53 | 181 |
| V3 right but V4 wrong (clue overruled a good exit point) | 1 | **16** |
| V3 wrong but V4 right | 1 | 3 |
| The clue alone points away from the truth | 14 | 78 |

Over all 342 test re-entries where the exit point alone is right (not the quick match), V4 is wrong
28 times and V3 14 times.

### 4.5 How many players vote

| | Validation | Test |
| --- | ---: | ---: |
| Players on screen (mean) | 9.6 | 10.9 |
| Players who vote for the true player (mean) | 9.6 | 10.9 |
| Effective number of voters, (Σw)² / Σw² (median) | 7.6 | 8.7 |
| Strength of the votes used (10 % / 50 % / 90 %) | 0.59 / 0.77 / 0.91 | 0.57 / 0.77 / 0.90 |

So **everyone on screen votes**, and the votes count almost equally. Strength runs only from about
0.6 to 0.9, because most players are on camera together most of the time. It hardly separates real
partners from bystanders. The clue is an average of about 9 mostly unrelated opinions.

---

## 5. What this suggests

**(a) When to start using the partner clue: a time gate at about 5 s.** Below 5 s the exit point
wins clearly in both parts (4.1), and all of V4's loss is at 2–5 s. From 5–10 s the clue alone wins
in both parts.

**(b) How many partners: the nearest 5, both teams.** Both teams beats same team only by 4–5
points in both parts. The nearest 5 are as good as everyone or slightly better, and they remove the
far "bystander" votes. The gain from k alone is small (about 1 point), so (a) and (c) matter more.

**(c) Weight from confidence: agreement first, then strong partners nearby.** When the 3 nearest
voters agree, trust the clue; when they disagree, mostly ignore it (53–56 % right is worse than V3
alone). Strong partners within 20 m are a weaker second signal.

### Proposal for V4.1 (NOT implemented)

V4.1 = V3 + a partner term that is **switched off for short absences, uses the 5 nearest players of
both teams, and is weighted by how much they agree**:

1. **Time gate:** u(t) = 0 for t < 5 s. After that, u(t) = u_max × (t − 5) / (t − 5 + u_half).
2. **Voters:** only the 5 on-screen players nearest to the entry, both teams, with the same 20 m
   distance weight.
3. **Confidence:** look at what the 3 nearest voters each point at.
   - All 3 point at the same candidate → factor 1.
   - 2 of 3 agree → factor 0.5.
   - No agreement, or fewer than 2 voters → factor 0 (V4.1 = V3 for that re-entry).

   Optional extra: multiply by min(1, number of strong partners of the candidate within 20 m / 3).
4. **Score:** V4.1 log score = V3 log score + u(t) × confidence × log clue.
5. **Replace or sharpen "strength"** in a later step. Today it is almost flat (0.6–0.9). A sharper
   choice would be how peaked the pair's offset map is: a pair that always keeps the same distance,
   like a full-back and winger, should count more than two players who just happen to be on screen
   together.

**How to build it fairly.**
- The structure above was suggested by these diagnostics, which looked at the test part.
- So the settings (u_max, u_half, the agreement factors) must be chosen on the validation part
  only.
- The final check should ideally use **new data** (the second half or another match), because this
  test part has now been studied in detail.
- If only this half is available, say so clearly when reporting V4.1.

## 6. Choices made

1. **"Strong partner"** = partnership strength ≥ 0.83, the top quarter of all pairs. My first
   choice (0.30) counted almost every pair as strong, because strengths are all 0.5–0.9.
2. **"Points at"** = the candidate a player's vote is highest for, counting only players who vote
   for at least 2 candidates.
3. **Clue alone ties.** When every candidate has the same clue (nobody on screen), "clue alone"
   is a fair share of a tie, which is why it shows 9 % there.
4. **Event choice.**
   - The 4 events from plot v4/6 are picked by the same rule as the plot.
   - The 3 + 3 extra events are the first in time order that match their condition (and are not
     already used).
5. **"Exit alone"** = V3's closeness only, which includes fix A's predicted point but not the
   heatmap.
6. **Validation vs test.** Every measurement is given for both. Where they disagree, the test part
   has 3–4 times more events, but the validation part is the one that may be used to choose
   settings.

## Plots (`reid/plots/v4_diag/`)

1. `1_clue_vs_exit_by_time_away.png`: clue alone vs exit alone (plus V3, V4) by time away, both
   parts.
2. `2_nearest_k.png`: clue alone with the nearest k players, same team vs both teams, both parts.
3. `3_breakdown_plot6_examples.png`: the 4 events of plot v4/6, with every voter's weight and
   direction.
4. `4_breakdown_short_absence.png`: 3 events where V3 was right and V4 wrong, away 1–5 s.
5. `5_breakdown_long_absence.png`: 3 events where V4 was right and V3 wrong, away > 30 s.
