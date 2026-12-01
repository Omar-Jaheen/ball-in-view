# V4.4: V4.3 with the scoring fixed, plus our biggest failures by scenario

Fixed-camera export (`exports/3812`, period 1). The split is the same as before:

| | Learning from | Re-entries |
| --- | --- | --- |
| **Validation** | frames 0–60 % | 60–70 %: 229 re-entries |
| **Test** | frames 0–70 % | 70–100 %: 831 re-entries |

Scoring is case by case (the system is told the truth after each re-entry). Settings were chosen on
validation only, and the test was run once. Every top-1 has a 95 % bootstrap confidence interval
(2,000 resamples of the re-entries).

Every number comes from [results/v4_4_tables.md](results/v4_4_tables.md) and
[results/v4_4_summary.json](results/v4_4_summary.json). Rerun with `python -m reid.v44.evaluate`
(about 1.5 minutes).

> **Honesty note.** These fixes, and the scenario tags, came from **studying the test part**
> (DIAG_PARTNER, V4.1/V4.2, V4.3). The settings were tuned on validation only, but the test part is
> no longer unseen for these ideas. The real confirmation needs **new data** (another match).

**Short answers**

- **The fixes removed V4.3's damage, but did not add anything on top of V3.**
  - V4.4: **89.0 %** (CI 86.9–91.0); V3: 88.8 % (86.6–90.7); V4.2: 89.3 % (87.1–91.3).
  - On the same events: V4.4 vs V3 is 5 vs 3 (p = 0.73), and V4.4 vs V4.2 is 11 vs 13 (p = 0.84).
  - In short, V3, V4.2 and V4.4 are tied.
- **The fixes only work together.** Fix 1 alone (compare) makes things worse; fix 2 alone (one gate)
  helps partly. For fix 3 alone (small weight) and fix 4 alone (better order), validation chose a
  weight of 0, so they are exactly V3.
- **Our biggest failures are not about the partner clue.** They are:
  - long absences with several players in reach;
  - crowded boxes;
  - neighbours who left the camera near each other.

  In these cases position, even with structure, cannot tell the players apart. The next gain has to
  come from **time** (re-checking names) or from **more data**, not from another tweak of the score.

---

## 1. What changed from V4.3, and why

V4.4 keeps everything V4.3 learned: the roles, the structural partners, the company and order
tables, and the crowd rule. Only the way the clue enters the score changes.

V4.4 score = V3 score + u(t) × [agreement × **centred** clue], and only when
**V3's favourite left at least 5 s ago** and V3's top two are within a **margin** m.

| Fix | What | Why |
| --- | --- | --- |
| 1. Compare, don't reward | The clue is centred over the candidates that have one: clue − their average. Candidates with no voters get 0. | In V4.3 structural votes were almost always positive, so "has partners on screen" was a bonus. |
| 2. One gate for everyone | If V3's favourite left less than 5 s ago, nobody gets a partner term: V3 decides. | In V4.3 the gate was per candidate, so a long-gone rival got a boost against a player who had just left. |
| 3. Small weight, near-ties only | u_max ∈ {0, 0.05, 0.1, 0.2, 0.3, 0.5}; optionally only if V3's top two are within m (0.1, 0.25, 0.5 or always). | V4.3's u_max of 2 swamped V3. |
| 4. Better order check | Ahead/behind only between different lines; both axes only against the direct opponent; no left/right between same-line teammates. | Left/right between line neighbours on the same side confused Blind and de Jong. |

With u_max = 0 the answers are exactly V3's (unit test). Adding the same number to every
candidate's clue changes nothing (unit test).

**The Aké example** (plot `6_worked_example_ake.png`). Truth: Aké. V3 is right; V4.3 said de Jong.

| | Aké (truth) | de Jong |
| --- | ---: | ---: |
| Time away | 3.2 s | 15.6 s |
| V3 score | −0.07 | −0.45 |
| V4.3: clue | +0.90 | +0.60 |
| V4.3: u | **0** (his gate closed) | **1.36** |
| V4.3: added (× agreement 0.5) | 0 | **+0.41** |
| V4.3: final | −0.07 | **−0.04** → de Jong ✘ |
| V4.4: raw clue | 0 (no voter) | +0.07 |
| V4.4: centred clue | 0 | 0 (he is the only one with a clue) |
| V4.4: one gate | V3's favourite is Aké, away 3.2 s < 5 s → **closed for everyone** | |
| V4.4: final | **−0.07** → Aké ✔ | −0.45 |

## 2. Chosen settings (validation only)

| Version | Voters within | a (company) | b (order) | Crowd | u_max | u_half | Near-tie margin | Slot weight | Validation top-1 |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| V3 | | | | | 0 | | | | 79.5 % |
| **V4.4** | 20 m | 1 | **0** | × 0.5 if ≥ 4 within 15 m or in the box | 0.5 | 2 s | 0.5 | – | 80.3 % |
| V4.4 + empty slot | 20 m | 1 | 0 | same | 0.2 | 2 s | always | 0.5 | 80.3 % |
| V4.3 + fix 1 only | (V4.3's) | 1 | 1 | × 0 if ≥ 4 | 2.0 | 2 s | | | 79.5 % |
| V4.3 + fix 2 only | (V4.3's) | 1 | 1 | × 0 if ≥ 4 | 2.0 | 5 s | | | 80.3 % |
| V4.3 + fix 3 only | (V4.3's) | 1 | 1 | × 0 if ≥ 4 | **0** | | | | 79.5 % |
| V4.3 + fix 4 only | (V4.3's) | 1 | 1 | × 0 if ≥ 4 | **0** | | | | 79.5 % |

(Tuning scores each re-entry on its own, without the group step. That is why these numbers are lower
than the validation table below.)

- **Validation chose b = 0 for V4.4:** the company table only. Even the better order check did not
  earn a weight, so **fix 4 is not used in V4.4.**
- For "fix 3 only" and "fix 4 only", validation chose u_max = 0: on their own those fixes are not
  worth using.
- All the winners differ from V3 by only 2 practice events. Plot: `5_validation_tuning.png`.

## 3. Results, with confidence intervals

**How big must a difference be?**

| | Test | Validation |
| --- | --- | --- |
| One event is worth | 0.12 points | 0.44 points |
| A single top-1 is known to about | **±2.1 points** | **±4.8 points** |
| A paired difference V4.4 − V3 must exceed about | ±0.7 points (**6 events**) | ±1.1 points (3 events) |
| A paired difference V4.4 − V4.2 must exceed about | ±1.2 points (**10 events**) | ±3.5 points (8 events) |

"Paired" means comparing two versions on the same re-entries, which is much sharper than comparing
two separate intervals. A whole-validation difference of 2 events, which is what chose every V4.x
setting, is well inside the noise.

### Main table (top-1 %)

| Method | **Test** | 95 % CI | Top 3 | Hard | Group | Held | Crowded | Not crowded | **Validation** | 95 % CI |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Random | 23.9 | 22.7–25.1 | 61.2 | 23.5 | 15.5 | 25.1 | 26.5 | 22.9 | 22.4 | 20.1–24.8 |
| Last seen | 79.7 | 76.9–82.4 | 95.5 | 74.6 | 60.2 | 71.0 | 83.7 | 78.1 | 68.6 | 62.4–74.7 |
| V3 | 88.8 | 86.6–90.7 | 97.2 | 85.7 | 76.1 | 83.9 | 85.0 | 90.2 | 83.4 | 78.6–88.2 |
| V4.2 | **89.3** | 87.1–91.3 | 97.0 | **86.2** | 75.2 | **87.1** | 84.1 | **91.2** | **85.2** | 80.3–89.5 |
| V4.3 | 84.2 | 81.7–86.6 | **97.4** | 80.5 | 71.7 | 80.6 | 85.0 | 83.9 | 83.8 | 79.0–88.6 |
| **V4.4** | **89.0** | 86.9–91.0 | 97.1 | 86.0 | **78.8** | 83.9 | **85.5** | 90.4 | 84.3 | 79.0–88.6 |
| V4.4 + empty slot | 88.0 | 85.6–90.0 | 96.1 | 84.4 | 77.9 | 80.6 | 84.1 | 89.4 | 84.3 | 79.5–88.6 |
| V4.3 + fix 1 | 83.6 | 81.2–86.0 | 97.0 | 80.3 | 69.0 | 80.6 | 85.0 | 83.1 | 83.0 | 77.7–87.8 |
| V4.3 + fix 2 | 86.3 | 83.9–88.4 | 97.4 | 82.1 | 72.6 | 80.6 | 85.0 | 86.8 | 83.8 | 79.0–88.6 |
| V4.3 + fix 3 | 88.8 | 86.6–90.7 | 97.2 | 85.7 | 76.1 | 83.9 | 85.0 | 90.2 | 83.4 | 78.6–88.2 |
| V4.3 + fix 4 | 88.8 | 86.6–90.7 | 97.2 | 85.7 | 76.1 | 83.9 | 85.0 | 90.2 | 83.4 | 78.6–88.2 |

Test: 831 re-entries (hard 615, group 113, held 31, crowded 227). Plot: `1_bars_with_ci.png`.

### By time away (test top-1 %)

| Time away | n | V3 | V4.2 | V4.3 | V4.4 | V4.4 + slot |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| < 1 s | 146 | 99.3 | 99.3 | 99.3 | 99.3 | 99.3 |
| 1–2 s | 120 | 99.2 | 99.2 | 99.2 | 99.2 | 99.2 |
| 2–5 s | 206 | **95.1** | **95.1** | 86.9 | **95.1** | **95.1** |
| 5–10 s | 127 | 80.3 | **81.1** | 72.4 | 80.3 | 71.7 |
| 10–20 s | 104 | 82.7 | 81.7 | 75.0 | 83.7 | **85.6** |
| 20–30 s | 65 | 70.8 | **73.8** | 64.6 | 70.8 | 69.2 |
| > 30 s | 63 | 69.8 | **73.0** | 71.4 | 71.4 | **73.0** |

The one gate fixed the 2–5 s loss completely (86.9 → 95.1). Plot: `2_accuracy_vs_time_away.png`.

### Is any difference real? (test)

Each row counts, on the same events, how often only one of the two methods is right.

| Comparison | Only first right | Only second right | p | 95 % CI of the difference |
| --- | ---: | ---: | ---: | --- |
| V4.4 vs V3 | 5 | 3 | 0.73 | −0.4 to +1.0 points |
| V4.4 vs V4.2 | 11 | 13 | 0.84 | −1.4 to +1.0 |
| V4.4 + slot vs V3 | 12 | 19 | 0.28 | −2.2 to +0.5 |
| V4.3 vs V3 | 6 | 44 | < 0.0001 | −6.3 to −3.0 |
| V4.3 + fix 1 vs V3 | 6 | 49 | < 0.0001 | −7.0 to −3.5 |
| V4.3 + fix 2 vs V3 | 6 | 27 | 0.0003 | −4.0 to −1.2 |
| V4.2 vs V3 | 16 | 12 | 0.57 | −0.7 to +1.8 |

On validation every comparison with V3 or V4.2 has p ≥ 0.45.

**Overruled a close exit point.** These are test re-entries where the true player's predicted spot
was within 5 m and the quick match did not decide: 213 of them, and V3 gets 203 right.

| Version | Broke (V3 right, version wrong) | Fixed |
| --- | ---: | ---: |
| V4.2 | 1 | 2 |
| V4.3 | 17 | 1 |
| **V4.4** | **1** | 1 |
| V4.4 + empty slot | 10 | 2 |
| V4.3 + fix 1 | 23 | 1 |
| V4.3 + fix 2 | 3 | 1 |

**Neighbour pairs (test mix-ups):**

| Pair | V3 | V4.2 | V4.3 | V4.4 | V4.4 + slot |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sabaly / Koulibaly | 1 | 0 | 3 | 1 | 1 |
| Koulibaly / Cissé | 2 | 2 | 3 | 2 | 2 |
| Kouyaté / N. Mendy | 1 | 3 | 4 | 1 | 1 |
| Blind / de Jong | 3 | 5 | 3 | 3 | 2 |
| Gakpo / Dumfries | 2 | 2 | 3 | 3 | 2 |

**What this means:**
- **Fix 1 on its own makes things worse** (83.6 %). Centring alone keeps the big per-candidate bonus
  for long-gone players: a centred clue still rewards whoever's voters are most positive.
- **Fix 2 is the most useful single fix** (84.2 → 86.3 %), because it stops the clue acting when V3's
  favourite has just left.
- **All four together, with the small weight validation chose, bring V4.3 back to V3 level** (89.0 %),
  with no extra damage: 1 close exit point broken.
- **The empty-slot clue is slightly worse.** It breaks 10 close exit points. A role slot is a wide
  area, and at 5–10 s it overrules distance (71.7 vs 80.3 %).

## 4. Failure report: our biggest failures by scenario (test part)

**Best version = V4.2** (89.3 %, 89 errors). V3 has 93 errors.

Each re-entry is tagged with situations that can be detected from tracking only (no ball, no
events). A re-entry can have several tags.

- **Mechanical tags:** same spot, long absence with many in reach, group entry, crowded box, camera
  held, neighbour pair, thin data.
- **Football situation**, exactly one per re-entry, from the last 3 s:
  - set-piece-like: players nearly still, mean speed < 1.2 m/s;
  - counter / transition: the team centre moves ≥ 2.5 m/s along the pitch;
  - switch of play: the camera turns ≥ 30° in 3 s;
  - otherwise build-up / settled play.

"Winnable" = V4.2 was wrong but another version or last seen was right.

| Scenario | n | V4.2's errors | Share of its errors | Winnable | V3 | V4.2 | V4.3 | V4.4 |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| **Neighbour pair** (a structural partner of the truth is also in reach) | 443 | **71** | 80 % | 28 | 83.5 % (370) | 84.0 % (372) | 77.9 % (345) | 84.2 % (373) |
| Build-up / settled play | 340 | 39 | 44 % | 13 | 89.1 % (303) | 88.5 % (301) | 82.9 % (282) | 89.1 % (303) |
| **Crowded box** | 227 | **36** | 40 % | 17 | 85.0 % (193) | 84.1 % (191) | 85.0 % (193) | 85.5 % (194) |
| **Long absence, many in reach** | 109 | **34** | 38 % | 19 | 65.1 % (71) | 68.8 % (75) | 62.4 % (68) | 66.1 % (72) |
| Group entry | 113 | 28 | 31 % | 16 | 76.1 % (86) | 75.2 % (85) | 71.7 % (81) | 78.8 % (89) |
| Set-piece-like (players still) | 235 | 26 | 29 % | 11 | 87.2 % (205) | 88.9 % (209) | 83.0 % (195) | 87.7 % (206) |
| Switch of play | 188 | 17 | 19 % | 9 | 89.9 % (169) | 91.0 % (171) | 86.7 % (163) | 90.4 % (170) |
| Same spot | 68 | 16 | 18 % | 4 | 76.5 % (52) | 76.5 % (52) | 76.5 % (52) | 76.5 % (52) |
| Thin data | 70 | 8 | 9 % | 1 | 88.6 % (62) | 88.6 % (62) | 84.3 % (59) | 90.0 % (63) |
| Counter-attack / transition | 68 | 7 | 8 % | 3 | 89.7 % (61) | 89.7 % (61) | 88.2 % (60) | 89.7 % (61) |
| Camera held | 31 | 4 | 4 % | 0 | 83.9 % (26) | 87.1 % (27) | 80.6 % (25) | 83.9 % (26) |

The table is sorted by V4.2's errors. Plot: `3_failure_scenarios.png`.

What stands out:
- **Long absence, many in reach is the worst scenario:** only 62–69 % right, with 109 re-entries.
- **"Same spot"** (two players left the same place within 5 s) is equally hard for every version:
  76.5 %. The one gate leaves it to V3, and no position clue can separate two players who left from
  the same place at the same time.
- **"Neighbour pair" is a broad tag**: half of all re-entries have a partner of the truth in reach.
  It collects most errors simply because it is common. Its error rate (16 %) is about twice the
  overall rate (11 %).
- **Counter-attacks and camera held are rare and not especially hard.**

### Top 3 failure scenarios, with real events (`4_top3_scenario_examples.png`)

**1. Neighbour pair** (71 errors)
- *Blind (truth, away 10 s, exit 12 m from the entry) vs Bergwijn (away 43 s, exit 44 m).*
  - 13 players on screen; V4.2 said Bergwijn.
  - Reason: in this crowded box every voter looked like Bergwijn's usual company.
- *Kouyaté (truth, away 25 s, exit 21 m) vs Sabaly (away 55 s, exit 19 m).*
  - 4 players on screen.
  - Reason: both exit points are about 20 m from the entry, and Kouyaté and Sabaly are structural
    partners (line neighbours on Senegal's right side), so the clues are almost the same.
- **What would fix it:** remember who was next to whom when they left (the partner on screen when
  X left is a strong clue now), and re-check names a few seconds later, once the newcomer moves
  into his own lane.

**2. Crowded box** (36 errors)
- *Dia (truth, away 24 s, exit 20 m) vs Cissé (away 27 s, exit 5 m).*
  - Only 2 players on screen, but the entry is inside a penalty area.
  - Reason: Cissé left right there; nothing on screen says Dia came back instead.
- *Sabaly (truth, away 27 s, exit 17 m) vs Cissé (away 28 s, exit 5 m).*
  - The same pattern: Cissé left near the box moments before, and a different player came back
    (in the first case a striker, here the right-back).
- **What would fix it:** in the box, use roles more than distance. A centre-back and a full-back who
  both left near the box separate by lane. Also look at the next few seconds, because box entries
  are short.

**3. Long absence, many in reach** (34 errors)
- *Cissé (truth, away 38 s, exit 37 m) vs E. Mendy, the goalkeeper (away 118 s, exit 12 m).*
  - 16 players on screen.
  - Reason: after 2 minutes the keeper's circle covers half the pitch, and his old exit point is
    closer.
- *E. Mendy (GK, truth, away 28 s, exit 6 m) vs N. Mendy (away 28 s, exit 10 m).*
  - Two players who left at the same moment, close together.
- **What would fix it:**
  - goalkeepers almost never come back in midfield, so treat the keeper as a special role;
  - for long absences, trust the learned role or empty slot more than the old exit point.
  - Re-checking names over time helps most here.

### What V4.4 fixed and what it still loses

| Scenario | vs V3: V4.4 fixed / broke | vs V4.3: V4.4 fixed / broke |
| --- | --- | --- |
| Neighbour pair | 5 / 2 | 31 / 3 |
| Build-up / settled | 2 / 2 | 24 / 3 |
| Group entry | 4 / 1 | 11 / 3 |
| Set-piece-like | 2 / 1 | 11 / 0 |
| Switch of play | 1 / 0 | 11 / 4 |
| Long absence, many in reach | 2 / 1 | 6 / 2 |
| Crowded box | 2 / 1 | 2 / 1 |
| Same spot | 0 / 0 | 0 / 0 |

- **Against V4.3,** V4.4 won back most of what V4.3 had broken, in every scenario.
- **Against V3,** it gains a few events in neighbour pairs and group entries, but still loses on
  long absences (66 %), crowded boxes (85 %) and the same spot (77 %), like every version.

### Coach's view

- **Neighbour pair.** Partners on the same flank move together. A full-back and his winger, or the
  two centre-midfielders, are often both out of shot and come back close to each other. A football
  analyst tells them apart by **what they do next**: the full-back drops into his lane, the winger
  stays high. From one frame, at the moment of entry, they look the same.
- **Crowded box.** At corners, crosses and goal-mouth scrambles, players leave their positions:
  centre-backs go up, full-backs tuck in, everyone is within a few metres. Shape and lanes disappear
  for a few seconds, and the camera only shows a corner of the box. Analysts wait for the ball to
  clear and the shape to reform before naming players.
- **Long absence, many in reach.** After 20–60 s off screen, a player has run 50–150 m: a full press,
  a recovery run, a long switch of play. His last seen spot is history. A coach would ask "who is
  missing from the shape right now?", which is the empty-slot idea, but it needs a better
  team picture than one frame gives. It is also the scenario where re-checking names over time pays
  off most.

## 5. What to try next

- **Stop tuning the single-frame score.** V3, V4.2 and V4.4 are tied (within about 6–10 events of
  each other), and every validation decision has been made on 2–4 events. More tweaks will mostly
  fit noise.
- **Re-check names over time (chained mode).** The failure scenarios (neighbour pair, long absence)
  are exactly the ones where the next 2–5 s tell the answer: the newcomer moves into his own lane,
  or next to his partner. The learned roles and partners are a natural "is this name still
  consistent?" check.
- **Special roles.** The goalkeeper (and perhaps the centre-backs at set pieces) should get their own
  rules.
- **Memory of departures.** Who was next to whom when they left the picture is likely a sharper
  partner clue than long-term averages.
- **More data.**
  - Another match, and the second half with the teams' ends mirrored. This is needed both to confirm
    anything and to get a validation set big enough to choose settings: about 900 re-entries would
    give ±2 points instead of ±5.

## 6. Choices made

1. **Centring** is done over the candidates that have at least one voter. With only one such
   candidate, his centred clue is 0, so there is nothing to compare.
2. **The one gate uses V3's favourite by V3 score.** The quick match still goes first.
3. **"Near-tie"** = the gap between V3's top two log scores ≤ m. V4.4 chose m = 0.5; the slot variant
   chose "always".
4. **Better order:** both axes only against a candidate's direct opponents, ahead/behind only across
   lines, nothing between same-line teammates. Validation then chose b = 0, so order is not used
   by V4.4.
5. **Empty slot** = the log density of the entry under X's learned role slot, a median position
   relative to the team centre with a robust spread of at least 3 m. It is centred over all
   candidates, and its weight is tuned (0.25, 0.5 or 1). It uses only learned roles and past frames.
6. **Ablations "V4.3 + fix k"** keep V4.3's clue settings and tune only u_max and u_half (and the
   margin for fix 3).
7. **Bootstrap:** 2,000 resamples of re-entries, seed 0. Random is scored as its expected value
   there too. Paired differences resample the same events for both versions.
8. **Scenario tags:** the thresholds (5 s, 5 m, 20 s, 15 m, 1.2 m/s, 2.5 m/s, 30°) were chosen once,
   before looking at the error table.
   - The football tags use true tracking positions, for diagnosis only, never in a model.
   - The outfield players are taken from the roster for these tags only.
   - "Neighbour pair" is defined without the guess (a partner of the truth is in reach), so every
     version is measured on the same events.
9. **V4.3's row reproduces V4.3 exactly** (84.2 %; checked by the script and a unit test). No V1–V4.3
   file changed.

## Plots (`reid/plots/v4_4/`)

1. `1_bars_with_ci.png`: top-1 with 95 % confidence intervals, test and validation.
2. `2_accuracy_vs_time_away.png`: V3, V4.2, V4.3, V4.4 and V4.4 + slot by time away.
3. `3_failure_scenarios.png`: errors and accuracy per scenario, by version.
4. `4_top3_scenario_examples.png`: two real events for each of the top 3 failure scenarios (entry,
   exit points, predicted spots and circles, on-screen players, structural partners).
5. `5_validation_tuning.png`: V4.4's small weight, the near-tie margin and company vs order.
6. `6_worked_example_ake.png`: the Aké vs de Jong case under V4.3 and V4.4.
