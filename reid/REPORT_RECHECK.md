# Run B: re-checking names over time, injected errors, and which evidence works best

Match 3812 (Senegal vs Netherlands), period 1, fixed camera. Same split as V4.4/V5:
- training: 0–60 % of the half;
- validation: 60–70 %;
- test: 70–100 %.

The model sees in-camera positions only, and only up to the current frame: a re-check at time t
uses frames after the entry, never frames after t. Everything a player "usually" does is learned
from the training part. Every setting was tuned on validation, and the test part was run once for
every table here.

The numbers are in `reid/results/`:
- `recheck_summary.json`
- `recheck_injection.json`
- `recheck_evidence.json`
- `recheck_tuning_rows.json` (every validation setting tried)

## In one minute

- **No re-check helped on the test part. All of them made things worse.**
  - BASE (V4.4 + the goalkeeper filter, 89.4 % independent top-1) keeps the right name on screen
    **65.2 %** of the time in the chained test.
  - The best method on validation, R2, gets **53.9 %** (−11.3 points, CI −14.8 to −8.0). It is
    worse than BASE in 25 of 27 segments.
  - R1, R3 and R4 are also 10–12 points worse.
- **Validation said the opposite** (R1 +4.3, R2 +6.8 points), because validation is small:
  - R1's 10 settings (9 evidence weights and a margin) were chosen on only 86 re-check decisions;
  - its identity accuracy rests on 2 segments per start offset.
  - The tuning set the strongest entry evidence, the exit point (E1), to weight 0. R1 then
    overrides BASE's names with weaker evidence: on the test part, 53 of its 66 changes per run
    are wrong.
- **Paper test (injected errors).**
  - A mid-play swap of two nearby teammates is almost never caught quickly. BASE catches 0 % within
    10 s; the tuned R2 catches 2.4 % (CI 0.5–4.9).
  - A wrong off-screen name given to a nearby player is caught within 10 s 11.5 % of the time by R2,
    against 1.6 % for BASE.
  - Every re-check also makes false alarms: 3.9–5.8 wrong name changes per minute, against 0 for
    BASE.
  - Lowering R2's margin catches more (A nearby 23 %, B nearby 34 % within 10 s) but makes
    17 false alarms per minute.
- **Which evidence works best:**
  - **E2, the role over time**, is the only strong one. With every name correct, it picks the
    right teammate 55.6 % of the time against 9.1 % chance. Removing it from R2 costs 6.4 points of
    identity and 9.4 points of catches.
  - **E7, the goalkeeper filter**, is the safest: used alone it makes 0.15 false alarms per minute.
  - **E9 zone partners** (−5.1 points when kept) and **E3 structural partners** (−1.4) make R2
    worse.
  - **E8, the movement fingerprint**, cannot tell players apart from TV-camera positions:
    Dumfries and de Jong look almost the same.
- **What this means:** naming at the entry (BASE) is already better than what a few seconds of
  this evidence can add. A re-check must be much more cautious, built on E2 and E7 only, and tuned
  on far more data than one validation slice of one half.

## What was built (exactly as asked)

**BASE** = V4.4 + the goalkeeper hard filter (V5's filter, margin 10 m). At the entry it works
exactly as before. Zone partners are not a one-frame vote here; they are used only as evidence
over time (E9). No shirt numbers are used anywhere.

**Check:** BASE gives **89.4 %** independent top-1 on the test part, as required.

**Evidence.** It is collected every 5 frames (6 times a second), from in-camera positions only.

| | evidence | what it measures over the window |
| --- | --- | --- |
| E1 | exit point + running direction | V3's distance part at the entry (log closeness) |
| E2 | role over time | mean log team-relative heatmap of the candidate at the player's positions |
| E3 | structural partners | V4.4's company clue (structural voters within 20 m, crowd factor), averaged |
| E4 | departure memory | the players near the candidate when he left are around this player now |
| E5 | left together | another newcomer who entered within 3 s carries a name that left together with the candidate (exit times within 1 s, exit points within 20 m: Run A's choice) |
| E6 | empty slot | the candidate's role slot has no other teammate within 8 m, and this player is near it |
| E7 | goalkeeper filter | a keeper more than 10 m outside his area is not a candidate |
| E8 | movement fingerprint | mean speed, time sprinting (> 7 m/s), hard accelerations (> 3 m/s²), sideways share, vs his training fingerprint (Gaussian) |
| E9 | zone partners over time | his zone partners (9×4 zones, V5) near this player: circle 8 or 10 m, or nearest 1–2; zone where he is, where the candidate left, or both |

**How the evidence is combined.** Each candidate's score is a simple sum: Σ weight × evidence,
where each evidence is centred over the candidates that have a value. A candidate without a value
gets 0, so an absent partner is not evidence against him.

**Methods**, each built on top of the one before:
- **R0** = BASE, no re-check.
- **R1 "watch him":** a provisional name at the entry. After W s, confirm it or change it if
  another candidate is better by m1.
- **R2 "re-check all names together":** every K s, re-score all of a team's on-screen names
  together with the Hungarian method, over the last L s, using E2, E3, E4, E7, E8 and E9.
  Off-screen teammates' names are allowed, so it can fix error type B too. Each player's current
  name gets a "stay" bonus m2, so a swap happens only when it gains more than m2 for every player
  it changes.
- **R3 "keep two guesses":** when BASE's top two are within `tie` (log) at the entry, keep both and
  decide as soon as the evidence separates them by m3, or after W3 s.
- **R4** = R3 + E6 (empty slot) with its own weight.

Because R3 and R4 are built on R2, they also contain R2's periodic re-check.

**R1 and R3 only act at a re-entry.** A mid-play error can be caught only by R2's periodic re-check
(in R2, R3 and R4), or when the affected player leaves and comes back and is named again at his
entry. In the tables, a "catch" by R1 happens when the injected error hit a player who had entered
less than 6 s earlier, so his R1 decision was still pending.

## Tuning (validation only)

**Stage 1: R1 and the evidence weights.**
- R1's decisions were recorded on validation without acting on them.
- The window W (2–10 s), the E8 minimum (3–5 s), the E9 option (circle 8 or 10 m, or nearest 1–2;
  zone here, at exit, or both), one weight per evidence (0–4) and the margin m1 were chosen by the
  number of decisions that end on the right name.
- Result: W = 6 s, E8 minimum 3 s, **E9 = circle 8 m in the zone where he is now**, m1 = 0.5.
- Weights: E1 0, E2 1, E3 2, E4 0, E5 1, E7 on, E8 1, E9 1.
- On validation: 53 of 86 decisions right, against 40 for BASE.

**Stage 2: R2.**
- R1's weights made R2 swap far too often: at best 45 % identity, with most swaps wrong. That is
  because they lean on E3, which can barely tell teammates apart (16 %, below).
- So **R2 got its own weights**, tuned on validation windows where every name is true, by how many
  players the joint (Hungarian) naming gets right: E2 2, E4 4, E8 1, E9 0.25, E3 0, E7 on. Even
  with these, only 66 % of players are named right when every name starts correct.
- Then K, L and m2 were chosen by validation identity: K = 5 s, L = 3 s, m2 = 32 (a large margin,
  so few swaps).

**Stages 3 and 4:**
- R3: tie 0.25, W3 5 s, m3 0.25.
- R4: E6 weight 2.

**Validation identity accuracy:**

| method | identity |
| --- | ---: |
| R0 | 53.7 % |
| R1 | 58.0 % |
| **R2** | **60.5 %** |
| R3 | 57.1 % |
| R4 | 56.4 % |

**R3 and R4 were worse than R2 on validation, so they were kept out of "the best method".** R2
was chosen as the best method on validation.

**Evidence power** (validation, every name true, 5 s windows). How often each evidence alone puts
a player's true name first among his ~11 team names:

| E2 role | E6 empty slot | E9 zone partners | E4 memory | E3 partners | E8 fingerprint | chance |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **55.6 %** | 44.2 % | 29.6 % | 27.7 % | 16.2 % | 12.4 % | 9.1 % |

## Main table (test part, chained)

Every 2 minutes all names are reset to the truth. Inside a segment the system keeps its own names.
There are 4 start offsets (0, 30, 60, 90 s), giving 27 segments. Identity accuracy = share of
on-screen player-time where the name shown is right (sampled every 5 frames). CIs are 95 %
bootstrap over segments.

| method | identity | 95 % CI | vs R0 (CI) | better / worse segments | name changes per test run: right / wrong |
| --- | ---: | --- | --- | --- | --- |
| **R0 BASE** | **65.2 %** | 57.0–73.1 | – | – | 0 / 0 |
| R1 watch him | 55.5 % | 47.4–63.8 | −9.7 (−13.1 to −6.6) | 3 / 24 | 12.8 / 53.2 |
| R2 re-check all (best on validation) | 53.9 % | 46.7–61.3 | −11.3 (−14.8 to −8.0) | 2 / 25 | 13.5 / 57.0 |
| R3 keep two | 53.1 % | 46.3–60.3 | −12.1 (−17.0 to −7.5) | 6 / 21 | 15.5 / 74.2 |
| R4 + empty slot | 55.3 % | 49.7–61.2 | −9.8 (−14.8 to −4.9) | 7 / 20 | 30.0 / 78.5 |

**Name right at the entry, and 5 s and 10 s later** (newcomers still on screen):

| | at entry | +5 s | +10 s |
| --- | ---: | ---: | ---: |
| R0 | 55.5 % | 62.4 % | 62.6 % |
| R1 | 46.7 % | 53.4 % | 52.2 % |
| R2 | 45.1 % | 49.7 % | 49.9 % |
| R3 | 44.9 % | 47.9 % | 48.5 % |
| R4 | 45.1 % | 51.1 % | 51.4 % |

Even "at entry" is lower for R1–R4 than for R0. Their earlier wrong changes inside the segment
leave the wrong players out of the camera, so later newcomers get worse candidate lists: the
errors chain. In the chained test BASE's own entry accuracy is 55.5 %, far below its 89.4 %
independent score, for the same reason. Plot: `2_after_entry.png`.

**Failure scenarios (chained, test):** % named right at the entry / 10 s later.

| scenario (entries per run) | R0 | R1 | R2 | R3 | R4 |
| --- | --- | --- | --- | --- | --- |
| neighbour pair (~451) | 44.4 / 51.8 | 36.6 / 42.7 | 34.3 / 40.0 | 33.7 / 39.8 | 32.8 / 41.8 |
| crowded box (~215) | 44.6 / 65.6 | 39.3 / 52.4 | 37.8 / 48.0 | 38.1 / 44.8 | 36.2 / 52.0 |
| long absence, many in reach (~84) | 46.7 / 55.9 | 40.5 / 49.4 | 38.3 / 48.2 | 36.1 / 44.9 | 40.4 / **58.6** |
| group entry (~104) | 47.4 / 63.0 | 42.8 / 55.5 | 40.0 / 48.7 | 42.8 / 52.9 | 45.2 / 52.1 |
| same spot (~60) | 29.6 / 49.0 | 26.1 / 37.2 | 24.8 / 37.2 | 25.2 / 37.2 | 29.5 / **56.1** |

The only places a re-check beats BASE are R4 (empty slot) at 10 s in "same spot" (+7 points) and
"long absence" (+3). These groups are small.

## Paper test: injected errors

**Setup.**
- Every 15 s of the test part a trial starts from the **correct names**: a copy of the truth-fed
  state 10 s earlier, with the method running those 10 s as a warm-up. That gives 53 starts.
- One error is injected, then the system runs chained for 60 s. 5 random seeds choose the pair.
- Error types:
  - **A** = swap the names of two on-screen teammates;
  - **B** = give one on-screen player the name of an off-screen teammate.
- Each type has **nearby** pairs (within 10 m; for B the teammate's true position, used only to
  choose the error) and **random** pairs.
- **Caught** = every affected player on screen has his right name again, held for 3 s.
- **Control** = the same windows without an error: false alarms = changes to a wrong name per
  minute.
- CIs are 95 % bootstrap over trials. n = number of trials; a trial is skipped when no pair fits.

**Remember:** R1 and R3 act only at a re-entry. Mid-play errors can be caught only by R2's periodic
re-check (in R2, R3, R4), or when the affected player leaves and comes back.

**A, nearby (two nearby teammates swapped)**

| method | n | ≤ 2 s | ≤ 5 s | ≤ 10 s (CI) | ≤ 30 s | ≤ 60 s (CI) | median s | never |
| --- | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: |
| R0 | 205 | 0.0 | 0.0 | 0.0 (0.0–0.0) | 3.4 | 11.2 (7.3–15.6) | 42.3 | 88.8 % |
| R1 | 205 | 0.0 | 0.0 | 0.0 (0.0–0.0) | 4.9 | 18.5 (13.2–23.9) | 45.1 | 81.5 % |
| **R2** | 205 | 0.0 | 0.0 | **2.4** (0.5–4.9) | 8.3 | 19.0 (13.7–24.4) | 38.7 | 81.0 % |
| R3 | 195 | 0.0 | 0.0 | 2.6 (0.5–5.1) | 11.3 | 16.4 (11.3–21.5) | 19.4 | 83.6 % |
| R4 | 190 | 0.0 | 0.0 | 2.6 (0.5–5.3) | 10.5 | 26.3 (20.5–32.6) | 33.5 | 73.7 % |

**A, random**

| method | n | ≤ 2 s | ≤ 5 s | ≤ 10 s (CI) | ≤ 30 s | ≤ 60 s (CI) | median s | never |
| --- | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: |
| R0 | 250 | 0.0 | 0.0 | 0.0 (0.0–0.0) | 2.8 | 10.0 (6.4–13.6) | 35.6 | 90.0 % |
| R1 | 250 | 2.8 | 4.4 | 5.2 (2.8–8.0) | 13.2 | 26.8 (21.2–32.4) | 31.5 | 73.2 % |
| R2 | 250 | 3.6 | 4.8 | 7.6 (4.4–11.2) | 14.0 | 28.4 (22.8–34.0) | 31.5 | 71.6 % |
| R3 | 245 | 2.9 | 3.7 | 6.9 (4.1–10.6) | 12.7 | 22.4 (17.6–27.8) | 28.3 | 77.6 % |
| R4 | 240 | 10.8 | 12.1 | 19.2 (14.2–23.8) | 31.7 | 47.5 (40.8–53.8) | 20.1 | 52.5 % |

**B, nearby (a nearby off-screen teammate's name given)**

| method | n | ≤ 2 s | ≤ 5 s | ≤ 10 s (CI) | ≤ 30 s | ≤ 60 s (CI) | median s | never |
| --- | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: |
| R0 | 125 | 0.0 | 0.0 | 1.6 (0.0–4.0) | 1.6 | 15.2 (8.8–21.6) | 41.5 | 84.8 % |
| R1 | 125 | 2.4 | 2.4 | 12.0 (7.2–17.6) | 12.8 | 22.4 (15.2–29.6) | 7.7 | 77.6 % |
| **R2** | 130 | 2.3 | 2.3 | **11.5** (6.2–17.7) | 12.3 | 21.5 (14.6–28.5) | 7.7 | 78.5 % |
| R3 | 135 | 0.0 | 0.0 | 5.2 (1.5–9.6) | 5.9 | 16.3 (10.4–23.0) | 37.4 | 83.7 % |
| R4 | 125 | 6.4 | 6.4 | 12.0 (6.4–18.4) | 15.2 | 36.0 (28.0–44.8) | 36.4 | 64.0 % |

**B, random**

| method | n | ≤ 2 s | ≤ 5 s | ≤ 10 s (CI) | ≤ 30 s | ≤ 60 s (CI) | median s | never |
| --- | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: |
| R0 | 265 | 0.0 | 0.0 | 0.4 (0.0–1.1) | 7.2 | 18.1 (13.6–22.7) | 33.7 | 81.9 % |
| R1 | 265 | 7.9 | 12.5 | 17.0 (12.5–21.5) | 27.2 | 40.8 (35.1–46.8) | 14.3 | 59.2 % |
| R2 | 265 | 19.6 | 23.8 | 29.4 (24.2–35.1) | 37.0 | 46.4 (40.8–52.8) | 4.7 | 53.6 % |
| R3 | 265 | 20.0 | 24.9 | 29.4 (24.2–35.1) | 37.4 | 46.4 (40.8–52.8) | 4.1 | 53.6 % |
| R4 | 265 | 34.7 | 40.4 | 44.9 (38.9–50.9) | 57.4 | 69.1 (63.4–74.3) | 1.9 | 30.9 % |

**Control: false alarms (53 windows of 60 s, no error injected)**

| method | wrong name changes per minute (CI) | all changes per minute |
| --- | --- | ---: |
| R0 | 0.00 (0.00–0.00) | 0.00 |
| R1 | 3.87 (3.17–4.68) | 4.64 |
| R2 | 4.09 (3.42–4.85) | 4.91 |
| R3 | 5.26 (4.38–6.19) | 6.23 |
| R4 | 5.79 (4.92–6.79) | 7.66 |

**R2's margin m2: catches against false alarms** (not tuned; for the paper's trade-off curve):

| m2 | identity (chained) | A nearby ≤ 10 s | B nearby ≤ 10 s | false alarms per minute |
| ---: | ---: | --- | --- | ---: |
| 4 | 57.5 % | 23.2 % (17.3–29.7) | 34.3 % (25.7–43.8) | 17.2 |
| 8 | 56.5 % | 7.7 % (4.1–11.8) | 18.3 % (11.7–25.8) | 9.0 |
| 16 | 53.8 % | 2.4 % (0.5–4.9) | 17.7 % (11.5–24.6) | 4.4 |
| 32 (tuned) | 53.9 % | 2.4 % (0.5–4.9) | 11.5 % (6.2–17.7) | 4.1 |

What the paper test says:
- **A nearby swap is the hard case.** Two teammates within 10 m usually share the same zone,
  partners and role picture, and no method catches more than 2.6 % within 10 s.
- **B (a wrong off-screen name) is easier**, especially for random pairs: a far-away teammate's
  role (E2) does not fit where this player is.
- **R4 catches the most but swaps the most.** Every catch rate above must be read next to its false
  alarms: BASE never changes a name, and every re-check changes about 4–6 names a minute to wrong
  ones.
- At a false-alarm cost the system can afford (≤ 1 a minute), **none of the methods catches a
  meaningful share of errors quickly.**

Plot: `3_caught_vs_time.png` (% caught against time, nearby pairs, one line per method).

## Which evidence works best

This study runs inside the best method on validation, **R2**:
- **each alone:** only that evidence decides the re-checks, with its tuned weight (weight 1 if it
  was tuned to 0);
- **all minus one:** everything except that evidence.

Settings are as tuned on validation, with no re-tuning per row. CIs are 95 % bootstrap.
**E6 is not in R2** (weight 0), so it has no row.

| evidence | weight R1 / R2 | identity alone | identity minus one | A nearby ≤ 10 s, alone | A nearby ≤ 10 s, minus | B nearby ≤ 10 s, alone | B nearby ≤ 10 s, minus | false alarms/min, alone | false alarms/min, minus |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| (all of R2) | | | 53.9 (46.7–61.3) | | 2.4 (0.5–4.9) | | 11.5 (6.2–17.7) | | 4.09 |
| E1 exit point | 0 / – | 65.2 (57.0–73.1)* | 53.9 (46.7–61.3) | not applicable | 2.4 | not applicable | 11.5 | 0.00 | 4.09 |
| **E2 role over time** | 1 / 2 | 60.2 (51.2–69.6) | **47.5** (41.4–54.3) | 0.0 | 2.5 | **12.5** (6.7–18.3) | **2.1** (0.0–5.0) | 2.43 | 5.98 |
| E3 structural partners | 2 / 0 | 56.8 (48.5–65.7) | 55.3 (48.4–62.4) | 0.0 | 2.5 | 1.6 | 11.5 | 2.96 | 4.09 |
| E4 departure memory | 0 / 4 | 62.2 (54.0–70.4) | 53.9 (46.7–61.3) | 0.5 | 2.4 | 5.4 | 11.5 | 1.09 | 4.09 |
| E5 left together | 1 / – | 58.2 (51.2–65.8) | 53.7 (46.9–60.7) | not applicable | 2.4 | not applicable | 11.1 | 2.40 | 4.45 |
| **E7 goalkeeper filter** | on / on | **64.1** (56.8–71.3) | 55.5 (47.4–63.8) | 2.4 | 0.0 | 1.5 | 12.0 | **0.15** | 3.87 |
| E8 movement fingerprint | 1 / 1 | 53.3 (45.9–60.9) | 54.2 (47.2–61.5) | 0.0 | 2.4 | 0.0 | 11.5 | 2.77 | 3.87 |
| E9 zone partners | 1 / 0.25 | 54.3 (46.9–61.9) | **59.0** (51.3–67.1) | 0.0 | 2.4 | 3.1 | 12.0 | 4.00 | 3.36 |

\* E1 alone never disagrees with BASE (BASE already uses the exit point), so it reproduces R0
exactly.

E1 and E5 are "not applicable" to mid-play errors: they only act at a re-entry.

**What each evidence adds** (the drop when it is removed; plot `4_what_each_evidence_adds.png`):

| evidence | identity | B nearby ≤ 10 s |
| --- | ---: | ---: |
| E2 | **+6.4** | **+9.4** |
| E5 | +0.2 | – |
| E4 | 0.0 | 0.0 |
| E8 | −0.3 | 0.0 |
| E3 | −1.4 | 0.0 |
| E7 | −1.6 | −0.5 (but +2.4 for A nearby) |
| E9 | **−5.1** | −0.5 |

Negative = the method is better without it.

**One sentence per evidence, with a Netherlands example:**
- **E1 exit point:** the best clue at the entry and already inside BASE. The re-check gained
  nothing from a second look: Gakpo coming back where he left, running, is already named by BASE.
  *Coach's view: where he went off is where he comes back.*
- **E2 role over time:** the one evidence that works. A player who stays wide on the left for a few
  seconds is Blind, not De Ligt. It finds the right teammate 56 % of the time against 9 % chance,
  and removing it costs 6.4 points. *Coach's view: watch where he plays, not where he is for one
  frame.*
- **E3 structural partners:** near chance mid-play (16 %). A centre-back's usual partners (Aké,
  De Ligt, van Dijk) are around every Dutch defender, so they don't single anyone out.
  *Coach's view: everyone's partners are in the same crowd.*
- **E4 departure memory:** decent alone (62.2 %, 1.1 false alarms per minute), but adds nothing
  inside R2. If Dumfries comes back next to the players he left with, that is real evidence, but on
  this half it is rare. *Coach's view: who he walked off with.*
- **E5 left together:** acts only at a re-entry and rarely fires. A small help: +0.2.
- **E6 empty slot:** strong when every name is true (44 %), but in the chained runs it mostly
  moves names around (R4: 30 right and 78 wrong changes per run). It helps only in "same spot"
  and "long absence". *Coach's view: the hole in the back four is a strong hint only if you know
  who is already there.*
- **E7 goalkeeper filter:** the safest. Alone it makes 0.15 false alarms per minute and keeps
  64.1 % identity, nearly BASE. Noppert can never be named more than 10 m outside his area.
  *Coach's view: a keeper doesn't play on the halfway line.*
- **E8 movement fingerprint:** cannot separate players from TV-camera positions sampled 6 times a
  second. Dumfries and de Jong have almost the same fingerprint: speed 1.7 vs 1.9 m/s, sprinting
  0.4 % vs 0.4 % of the time, sideways share 0.42 vs 0.46 (`5_fingerprint_dumfries_vs_dejong.png`).
  *Coach's view: everyone jogs most of the time on camera.*
- **E9 zone partners over time:** the winning option on validation was a **circle of 8 m in the
  zone where he is now**, rather than 10 m, nearest 1–2, or the zone he left. Still, it makes R2
  worse by 5.1 points on the test part. Inside a zone many players are near many others, so the
  lifts are small (Blind's zone lists in REPORT_V5 are all 1.0–1.3×). In the Aké ↔ van Dijk
  example it pushed a third name, Berghuis. *Coach's view: close to him now is not the same as his
  usual partner.*

## Worked examples (Netherlands; test part)

Plot: `6_worked_examples.png`.

1. **Blind vs De Ligt (41:36, truth Blind).**
   - BASE named him **Blind ✓** at the entry. In R2's chained run, earlier wrong changes in the
     segment had changed the candidate list, so R2's entry said **De Ligt ✗**.
   - He left the picture after about 1 s, before R1's 6-second check, so no re-check could act.
   - *Coach's view: in a chain, one early wrong swap can make the next decision worse.*
2. **Aké and van Dijk swapped mid-play (33:33).**
   - Neither BASE nor R2 caught it within 60 s. R2's periodic re-check never found a swap worth more
     than its margin.
   - The R1 check on Aké's player (now shown as "van Dijk"), 10.9 s later, preferred a third name,
     **Berghuis**. E9 zone partners gave Berghuis +9.0, far more than E2's +2.2. So this check could
     not restore "Aké": its best answer was another wrong name.
   - The check on van Dijk's player (shown as "Aké") at 16.6 s kept "Aké": E2 favoured it, +1.4.
   - Both play centre-back side by side, the "A nearby" case where every method catches ≤ 2.6 %
     within 10 s. Here E9 pointed the wrong way.
   - *Coach's view: two centre-backs side by side look the same from the stand too.*
3. **Blind shown as "Bergwijn" (34:18).**
   - R2 fixed it after **2.4 s**. The fix came from R1's pending check, because Blind had just
     entered: Blind +1.03 against Bergwijn −1.03.
   - Almost all of it was **E2** (role over time, +1.38 each way). E8 added a little (+0.12); E5
     pointed the other way (−0.5).
   - BASE never caught it.
   - *Coach's view: a winger's name on a player who keeps defending is soon visibly wrong.*

## Choices I made (where the spec left room; the simplest option each time)

- **R2's own weights.** With R1's weights R2 was far worse on validation (it leaned on E3), so R2
  got one weight per evidence of its own, tuned on validation windows with true names. This is
  still "a simple sum with one weight per evidence, tuned on validation".
- **R2's stay bonus.** "Swap only when clearly better" is implemented as a stay bonus per player
  (m2). A single total margin let many small noisy gains add up across a team.
- **E3 over time** averages V4.4's clue with its crowd factor. The entry-time switches (time gate,
  near-tie) do not apply over a window, and the averaging replaces the agreement switch.
- **E4** uses Gaussian weights with σ = 5 m (Run A's choice). **E5** uses Run A's 1 s / 20 m, plus
  3 s for "entering together".
- **E6:** spread 5 m, slot "empty" when no other teammate is within 8 m.
- **E8:** the fingerprint is trained on 5 s windows. Speeds come from positions sampled 6 times a
  second.
- **E9's "entry zone"** = the zone where the player is at each sample (at the entry, the entry
  zone). "Exit zone" = the candidate's last exit zone.
- **Trials:** a 10 s warm-up from the truth before each injection; a 3 s hold for "caught".
  "Nearby" for type B uses the off-screen player's true position, only to choose the error.
- **Segments:** 2 minutes. A final piece shorter than 60 s is dropped. After a reset the system
  copies the truth state; pending re-checks are dropped.
- **R3 and R4** contain R2 (each method on top of the previous one).
- **The worked-example figure** was redrawn twice after the run (a label and the plot titles) from
  the saved raw results. The test part was not run again.

## Honesty note

- **What was tuned where:** every setting (W, m1, evidence weights, the E8/E9 options, R2's
  weights, K, L, m2, R3's and R4's settings) was tuned on the validation part (60–70 %). The test
  part (70–100 %) was run **once** with them for every table. The R2 margin sweep is labelled "not
  tuned".
- **The tuning overfitted.** Validation has 86 R1 decisions and 2 segments per offset; R1's 10
  settings were chosen on those. Validation gains of +4 to +7 points became losses of 10–12 points
  on the test part. That is the main lesson: any re-check must be tuned on much more data (other
  matches), with fewer free settings.
- The ideas came from studying earlier test failures of this same half. Everything here must be
  confirmed on another match and on the second half (mirrored).
- One half, one camera: all CIs are wide.

## Plots (`reid/plots/recheck/`)

1. `1_identity_bars_with_ci.png`: identity accuracy per method, with CIs and better/worse segments.
2. `2_after_entry.png`: % named right in the 10 s after an entry, R0 vs R2.
3. `3_caught_vs_time.png`: % caught against time (0–60 s), nearby pairs, types A and B, one line
   per method.
4. `4_what_each_evidence_adds.png`: the all-minus-one drop for identity, A nearby and B nearby.
5. `5_fingerprint_dumfries_vs_dejong.png`: the E8 fingerprint example.
6. `6_worked_examples.png`: the three Netherlands examples.

## Run it

```powershell
python -m reid.recheck.evaluate
```

```powershell
python -m pytest reid/tests/test_reid_recheck.py -q
```

Set `REID_SLOW=1` to also check that BASE is 89.4 % and that the V1–V5 files are unchanged.
