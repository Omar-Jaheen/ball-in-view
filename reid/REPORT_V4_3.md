# V4.3: V4.2 plus football structure (roles, structural partners, order, crowd)

Fixed-camera export (`exports/3812`, period 1). The split is the same as before:

| | Learning from | Re-entries |
| --- | --- | --- |
| **Validation** | frames 0–60 % | 60–70 %: 229 re-entries |
| **Test** | frames 0–70 % | 70–100 %: 831 re-entries |

Scoring is case by case (the system is told the truth after each re-entry). Settings were chosen on
validation only, and the test was run once.

Every number comes from [results/v4_3_tables.md](results/v4_3_tables.md),
[results/v4_3_summary.json](results/v4_3_summary.json) and
[results/v4_3_examples.md](results/v4_3_examples.md). Rerun with `python -m reid.v43.evaluate`
(about 2 minutes).

> **Honesty note.** This design came **after studying the test part**
> ([DIAG_PARTNER.md](DIAG_PARTNER.md), [REPORT_V4_1_2.md](REPORT_V4_1_2.md)). The settings were chosen
> on validation, but the real confirmation must come from **new data** (the second half, or another
> match).

**Short answers**

- **V4.3 is clearly worse than V3 on the test:** 84.2 % vs 88.8 %. On the same events it is right
  where V3 is wrong only 6 times, and wrong where V3 is right 44 times (p < 0.0001, so this is not
  chance). It is also worse than V4.2 (14 vs 56).
  - On validation it looked slightly better than V3 (80.3 % vs 79.5 %), so the 229 practice events
    did not catch the problem.
- **The learned structure itself works and makes football sense.** Roles and partners match the
  real line-ups without using them. The problem is how the clue is added to the score (section 5).
- **Of the three ideas on their own, built on V4.2:**
  - structural voters: no change (10 vs 14);
  - the order check: hurts (6 vs 24, p = 0.001);
  - the crowd factor: no change (5 vs 5).

---

## 1. The football idea

A coach sees partners through the team's structure:
- every player has a **home lane** (left wing … right wing) and a **line** (defence, midfield,
  attack);
- his real partners are his **flank triangle**, his **line neighbours** and his **direct opponent**;
- the **order** inside a team (who is left of whom, who is ahead of whom) is very stable;
- in a **crowded box** the structure breaks.

V4.3 learns all of this from tracking (in-camera frames, past frames only) and uses it to choose who
may vote and how.

## 2. How it is learned

### Step 1: roles (`reid/v43/structure.py`)

- **Team-relative position:** each player's position minus his team centre, as in V3. It is turned
  so that "forward" points at the goal his team attacks, and "left" is the team's left.
- **Goalkeeper:** the player of each team whose median position on the pitch is furthest from the
  centre line. His side tells which way the team attacks: Senegal attacks −x, the Netherlands +x.
- **Lines:** the 10 outfield players are split into 3 groups (defence, midfield, attack) by their
  median forward position, with a tiny 1-D clustering.
- **Lanes:** the 10 outfield players are ranked from left to right and given 2 per lane.
- **The roster position is not used.** It is shown next to the result only as a check.

| Player | Roster (check only) | Learned role | Ahead (m) | Left (m) |
| --- | --- | --- | ---: | ---: |
| E. Mendy (16) | GK | goalkeeper | −23.2 | −0.8 |
| Koulibaly (3) | RCB | defence, right inside | −11.7 | −4.8 |
| Cissé (4) | LCB | defence, left inside | −11.8 | +4.5 |
| Diallo (22) | LB | midfield, left wing | −6.2 | +16.8 |
| Sabaly (21) | RB | midfield, right wing | −5.1 | −15.1 |
| N. Mendy (6) | CM | midfield, left inside | −2.6 | +3.7 |
| Kouyaté (8) | CM | midfield, right inside | −0.7 | −6.5 |
| Sarr (18) | LW | attack, left wing | +7.3 | +14.3 |
| Diatta (15) | RW | attack, right wing | +7.9 | −13.8 |
| Gueye (5) | AM | attack, centre | +8.5 | +2.1 |
| Dia (9) | CF | attack, centre | +13.4 | +1.4 |
| Noppert (23) | GK | goalkeeper | −22.2 | −0.5 |
| van Dijk (4) | MCB | defence, centre | −10.7 | −2.4 |
| Aké (5) | LCB | defence, left wing | −10.8 | +9.7 |
| de Ligt (3) | RCB | defence, right wing | −6.4 | −10.9 |
| Blind (17) | LWB | midfield, left wing | −2.8 | +16.8 |
| de Jong (21) | CM | midfield, left inside | −2.2 | +7.2 |
| Berghuis (11) | CM | midfield, right inside | −1.4 | −4.0 |
| Dumfries (22) | RWB | midfield, right wing | +1.9 | −15.8 |
| Bergwijn (7) | CF | attack, left inside | +13.3 | +7.6 |
| Gakpo (8) | AM | attack, right inside | +7.4 | −4.2 |
| Janssen (18) | CF | attack, centre | +14.1 | −3.5 |

**Check against the roster:**
- Both goalkeepers are right.
- Senegal's two centre-backs are right.
- The Netherlands' back three (de Ligt, van Dijk, Aké) all land in the defence line.
- Every winger and wing-back is on the correct side.
- Two expected differences:
  - Senegal's full-backs (Diallo, Sabaly) land in the **midfield** line, because they push up a lot.
  - With "2 per lane", the Dutch outside centre-backs are labelled "wing" lanes.

Plot: `1_learned_formation.png`.

### Step 2: structural partners

For every pair, on the frames where both are on camera, the code keeps:
- how often they are together;
- the average and spread of their offset;
- how often X is left of P, and how often X is ahead of P.

**Stability** = how often P is with X ÷ (1 + spread / 10 m).

Each player then gets:
- **Flank triangle:** the 2 teammates in his own or a neighbouring lane, in the neighbouring line,
  with the highest stability.
- **Line neighbours:** the nearest teammate to his left and to his right in his own line.
- **Direct opponents:** the 2 opponents with the highest stability × e^(−distance/10 m).

| Player | Flank triangle | Line neighbours | Direct opponents |
| --- | --- | --- | --- |
| Diallo (LB) | Cissé, Sarr | N. Mendy | Janssen, Dumfries |
| Sarr (LW) | N. Mendy, Diallo | Gueye | de Ligt, Dumfries |
| Sabaly (RB) | Diatta, Koulibaly | Kouyaté | Bergwijn, Blind |
| Diatta (RW) | Kouyaté, Sabaly | Dia | Blind, de Jong |
| Koulibaly (RCB) | Kouyaté, Sabaly | Cissé | Bergwijn, Janssen |
| Cissé (LCB) | N. Mendy, Diallo | Koulibaly | Janssen, Gakpo |
| Kouyaté (CM) | Diatta, Dia | N. Mendy, Sabaly | Bergwijn, de Jong |
| N. Mendy (CM) | Gueye, Sarr | Diallo, Kouyaté | Gakpo, Janssen |
| Gueye (AM) | N. Mendy, Kouyaté | Sarr, Dia | Berghuis, de Jong |
| Dia (CF) | Kouyaté, N. Mendy | Gueye, Diatta | van Dijk, Berghuis |
| E. Mendy (GK) | Cissé, Koulibaly | – | Janssen, Bergwijn |
| Blind (LWB) | Aké, Bergwijn | de Jong | Diatta, Kouyaté |
| Dumfries (RWB) | de Ligt, Gakpo | Berghuis | Sarr, Diallo |
| de Jong (CM) | Aké, van Dijk | Blind, Berghuis | Diatta, Gueye |
| Berghuis (CM) | Gakpo, van Dijk | de Jong, Dumfries | Gueye, Dia |
| Aké (LCB) | de Jong, Blind | van Dijk | Dia, Diatta |
| van Dijk (MCB) | Berghuis, de Jong | Aké, de Ligt | Dia, Gueye |
| de Ligt (RCB) | Berghuis, Dumfries | van Dijk | Sarr, Dia |
| Bergwijn (CF) | de Jong, Blind | Janssen | Kouyaté, Koulibaly |
| Gakpo (AM) | Berghuis, Dumfries | Janssen | N. Mendy, Gueye |
| Janssen (CF) | Berghuis, de Jong | Bergwijn, Gakpo | Cissé, N. Mendy |
| Noppert (GK) | van Dijk | – | Dia, Gueye |

**Does it make football sense? Yes:**
- full-back ↔ winger on the same flank: Diallo–Sarr, Sabaly–Diatta;
- centre-back ↔ centre-back: Koulibaly–Cissé, van Dijk–Aké/de Ligt;
- winger ↔ opposing full-back: Dumfries ↔ Sarr and Diallo, Blind ↔ Diatta;
- striker ↔ opposing centre-backs: Bergwijn ↔ Koulibaly, Janssen ↔ Cissé, Dia ↔ van Dijk.

Plot: `2_partner_network.png`.

## 3. How V4.3 uses it at a re-entry

The pipeline is unchanged:
1. only one candidate → him;
2. quick match;
3. otherwise score;
4. same-frame newcomers named together.

Newcomers never vote. For each candidate X:

1. **Voters:** only X's own structural partners who are on screen within D m of the entry. If there
   are none, the clue is neutral and X is scored as in V3.
2. **Each voter P gives two pieces of evidence:**
   - **(a) company:** V4.2's zone-company lift of P around X in the entry's zone (same table, same
     shrinkage, same minimum data), in logs;
   - **(b) order:** from training, how often X is to the left / right of P and ahead / behind P.
     - At the re-entry, take the newcomer's actual side of P.
     - vote = log(how often X is on that side of P ÷ how often anybody is).
     - An axis is skipped if the entry is within 2 m of P on it.
   - vote = a × company + b × order. The weight is e^(−distance/20 m).
3. **Clue(X)** = the weighted average vote.
4. **Crowd:** the entry is crowded if it is inside a penalty area, or at least N on-screen players
   are within 15 m. Crowded → the clue is multiplied by the crowd factor.
5. **Time gate** (u = 0 if X left less than 5 s ago) and **agreement** (the 3 nearest structural
   voters → 1, 0.5 or 0), both as in V4.1 and V4.2.
6. **V4.3 score = V3 score + u(t) × agreement × crowd factor × clue(X).**

With u_max = 0 the answers are exactly V3's. With the "nearest" voters, a = 1, b = 0 and crowd
factor 1, the clue is exactly V4.2's: this was checked on every test re-entry, with 0 differences.

## 4. Chosen settings (validation only)

Tuning scores each re-entry on its own (no group step).

| Version | Voters | D | a | b | Crowd factor (if ≥ N within 15 m, or in the box) | u_max | u_half | Validation top-1 |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| V3 | – | | | | | 0 | | 79.5 % |
| V4.2 | nearest 5 | | 1 | 0 | – | 2 | 15 s | 81.2 % |
| **V4.3** | structural | 40 m | 1 | 1 | **0 if ≥ 4** | 2 | 5 s | 80.3 % |
| V4.2 + structural voters | structural | 20 m | 1 | 0 | – | 2 | 30 s | 79.9 % |
| V4.2 + order check | nearest 5 | | 1 | 0.25 | – | 4 | 30 s | 80.3 % |
| V4.2 + crowd factor | nearest 5 | | 1 | 0 | 0.25 if ≥ 8 | 1 | 2 s | 81.7 % |

Validation chose to switch the clue **completely off** in crowded entries (factor 0, from 4 players
within 15 m), and to weight company and order equally. Plot: `6_validation_tuning.png`.

## 5. Results

### Main table (top-1 %)

| Method | **Test** | Top 3 | Hard | Group | Held | Moving | Crowded | Not crowded | **Validation** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 23.9 | 61.2 | 23.5 | 15.5 | 25.1 | 23.8 | 26.5 | 22.9 | 22.4 |
| Last seen | 79.7 | 95.5 | 74.6 | 60.2 | 71.0 | 80.0 | 83.7 | 78.1 | 68.6 |
| V3 | 88.8 | 97.2 | 85.7 | 76.1 | 83.9 | 89.0 | 85.0 | 90.2 | 83.4 |
| V4.2 | **89.3** | 97.0 | **86.2** | 75.2 | **87.1** | **89.4** | 84.1 | **91.2** | 85.2 |
| **V4.3** | 84.2 | **97.4** | 80.5 | 71.7 | 80.6 | 84.4 | **85.0** | 83.9 | 83.8 |
| V4.2 + structural voters | 88.8 | 97.0 | 85.9 | **77.9** | 83.9 | 89.0 | 85.0 | 90.2 | 83.8 |
| V4.2 + order check | 87.1 | 96.9 | 83.6 | 75.2 | 77.4 | 87.5 | 81.9 | 89.1 | 83.0 |
| V4.2 + crowd factor | **89.3** | **97.4** | **86.2** | 76.1 | **87.1** | **89.4** | 84.1 | **91.2** | **86.0** |

Test: 831 re-entries (hard 615, group 113, held 31, crowded 227). For this table, "crowded" means
inside a penalty area or 6+ players within 15 m.

### By time away (test; validation in the tables file)

| Time away | n | V3 | V4.2 | V4.3 |
| --- | ---: | ---: | ---: | ---: |
| < 1 s | 146 | 99.3 | 99.3 | 99.3 |
| 1–2 s | 120 | 99.2 | 99.2 | 99.2 |
| 2–5 s | 206 | **95.1** | **95.1** | 86.9 |
| 5–10 s | 127 | 80.3 | **81.1** | 72.4 |
| 10–20 s | 104 | **82.7** | 81.7 | 75.0 |
| 20–30 s | 65 | 70.8 | **73.8** | 64.6 |
| > 30 s | 63 | 69.8 | **73.0** | 71.4 |

### Is any difference real?

Each row counts, on the same events, how often only one of the two methods is right.

| Comparison | Test: only first right | only second right | p | Validation | p |
| --- | ---: | ---: | ---: | --- | ---: |
| **V4.3 vs V3** | 6 | **44** | **< 0.0001** | 8 vs 7 | 1 |
| **V4.3 vs V4.2** | 14 | **56** | **< 0.0001** | 9 vs 12 | 0.66 |
| Structural voters vs V4.2 | 10 | 14 | 0.54 | 6 vs 9 | 0.61 |
| Order check vs V4.2 | 6 | 24 | **0.001** | 1 vs 6 | 0.12 |
| Crowd factor vs V4.2 | 5 | 5 | 1 | 3 vs 1 | 0.62 |
| V4.2 vs V3 | 16 | 12 | 0.57 | 10 vs 6 | 0.45 |

### Overruled a close exit point

These are test re-entries where the true player's predicted spot was within 5 m of the entry and the
quick match did not decide. There are 213, and V3 gets 203 right.

| Version | V3 right, version wrong | V3 wrong, version right |
| --- | ---: | ---: |
| V4.2 | 1 | 2 |
| **V4.3** | **17** | 1 |
| Structural voters | 2 | 1 |
| Order check | 7 | 2 |
| Crowd factor | 1 | 2 |

### When is V4.3's clue on? (test)

| Group | n (%) | V4.3 | V3 |
| --- | ---: | ---: | ---: |
| Decided before the clue (only candidate / quick match) | 292 (35 %) | 98.3 | 98.3 |
| **True player away < 5 s: his clue off, rivals' on** | 199 (24 %) | **86.9** | **95.5** |
| Off: voters disagree / too few | 134 (16 %) | 61.2 | 61.2 |
| On, half (2 agree) | 97 (12 %) | 72.2 | **89.7** |
| On, full (3 agree) | 31 (4 %) | 80.6 | **93.5** |
| On, but crowded: clue × 0 | 78 (9 %) | 80.8 | 80.8 |

### Neighbour pairs (top-1 mix-ups, test)

| Pair | V3 | V4.2 | V4.3 |
| --- | ---: | ---: | ---: |
| Blind / de Jong | 3 | 5 | **3** |
| Kouyaté / N. Mendy | 1 | 3 | 4 |
| Sabaly / Koulibaly | 1 | 0 | 3 |
| Koulibaly / Cissé | 2 | 2 | 3 |
| Gakpo / Dumfries | 2 | 2 | 3 |

Plots: `3_bars.png`, `4_accuracy_vs_time_away.png`, `5_crowded_vs_not.png`.

### Why V4.3 loses: one clear cause

**The structural votes are almost always positive.**
- Structural partners are chosen **because** they are stable companions. So for any candidate with
  partners on screen, both the company lift and the order vote tend to come out above 1 (positive in
  logs).
- The clue therefore works as a **bonus for "has partners on screen"**, not as a fair comparison
  between candidates.

**The time gate works per candidate.**
- A rival who left more than 5 s ago gets the bonus, while a true player who left 3 s ago gets
  nothing.
- With a large weight (u_max 2, reached quickly with u_half 5 s), the bonus beats V3's distance
  evidence. This is the group "true player away < 5 s": 86.9 % vs 95.5 %.
- When the clue is fully on it also loses (80.6 % vs 93.5 %), for the same reason: the bonus is not
  centred.

**The order check alone shows the same effect.** Order votes are summed over two axes (left/right
and ahead/behind) without any centring, so on top of V4.2 they also hurt (6 vs 24).

**The 229 validation re-entries did not show this** (V4.3 vs V3: 8 vs 7). There were few
"rival boosted over a just-left player" cases.

### Main takeaways

- **V4.3 does not beat V3 or V4.2: it is clearly worse on the test** (−4.6 points vs V3,
  p < 0.0001). V4.2 and "V4.2 + crowd factor" remain the best rows (89.3 %), but still not
  significantly better than V3.
- **The learned football structure is right; the way it enters the score is not.** Roles and
  partners match the real line-ups, and in the crowded-box example the order check pointed the right
  way. But un-centred positive votes, together with a per-candidate time gate and a big weight, turn
  the clue into a bonus that overrules good distance evidence.
- **Which change helps?**
  - **The crowd rule is harmless** and fixed V4.2's crowded-box mistake (Blind vs Bergwijn), but
    changes nothing overall (5 vs 5).
  - **Structural voters alone are neutral** (10 vs 14), with slightly better group entries (77.9 %).
  - **The order check hurts** (6 vs 24, p = 0.001) as built.

## 6. Worked examples (test part)

Pictures: `7_worked_examples.png`. Every number is in
[results/v4_3_examples.md](results/v4_3_examples.md).

### Example 1: the crowded box, Blind vs Bergwijn (V4.2 was wrong)

**Results:** V3 Blind ✔, V4.2 Bergwijn ✘, **V4.3 Blind ✔**.

1. **V3:** Blind −0.59 (away 10 s, 24 m), Bergwijn −0.80 (away 43 s, 43 m).
2. **Crowd check:** the entry is **inside the penalty area** → crowded → factor **0**.
3. **Structural voters**, with what they said:

   | Candidate | Voter | Distance | Company | Order | Vote |
   | --- | --- | ---: | ---: | ---: | ---: |
   | Blind | Diatta | 7 m | lift 1.30 | +1.56 | **+1.83** |
   | Blind | Aké | 11 m | lift 1.05 | +1.18 | **+1.22** |
   | Blind | de Jong | 26 m | | +1.25 | **+1.32** |
   | Bergwijn | de Jong | 26 m | | −1.70 | **−1.60** |

   The order check was right: the newcomer stood where Blind usually stands relative to these
   players, not where Bergwijn does.
4. **Agreement:** the 3 nearest point at Blind, Blind, Gakpo → 0.5.
5. **Final:** the crowd factor 0 switches the clue off, so V4.3 = V3 → **Blind ✔**.

In V4.2 the crowd made every voter look like Bergwijn's "company". Here the crowd rule avoids that
mistake, but it also throws away a structural signal that was right.

### Example 2: Blind vs de Jong, the order check

**Results:** truth de Jong. V3 Blind ✘, V4.2 Blind ✘, V4.3 Blind ✘.

1. **V3:** de Jong −0.39 (away 9 s, 16 m); Blind −0.27 (away 10 s, 12 m).
2. **Crowd check:** 5 players within 15 m (≥ 4) → crowded → factor **0**.
3. **Structural voters:**

   | Candidate | Voter | Company | Order | Vote |
   | --- | --- | --- | ---: | ---: |
   | de Jong | Gueye | lift 0.69 | +0.09 | −0.28 |
   | Blind | Kouyaté | lift 1.22 | +0.09 | +0.28 |
   | Blind | Bergwijn | | +1.05 | +1.22 |

   Here the order check favoured Blind. Bergwijn is Blind's flank partner, and the newcomer was on
   Blind's usual side of him.
4. **Agreement:** Blind, Blind, de Jong → 0.5. The crowd factor 0 kills the clue anyway.
5. **Final:** = V3 → **Blind ✘**.

Even without the crowd rule, the order check pointed the wrong way here. Blind and de Jong are line
neighbours on the same left side, so "left of P / ahead of P" is often the same for both.

### Example 3: Diallo vs Sarr, who votes now

**Results:** truth Diallo. V3 Sarr ✘, V4.2 Sarr ✘, V4.3 Sarr ✘.

1. **V3:** Diallo −0.22 (away 24 s, 16 m); Sarr −0.17 (away 10 s, 3.8 m).
2. **Crowd:** 1 player within 15 m, so not crowded.
3. **Structural voters:**
   - Diallo's partners on screen: **Dumfries** (his direct opponent), 5 m away.
     - company lift 0.44 → −0.81; order +0.46; vote **−0.35**.
   - Sarr's partners on screen:
     - Dumfries (also his direct opponent): lift 2.02 → +0.70; order −0.57; vote +0.14;
     - Gueye: vote +0.63;
     - de Ligt: vote +0.81.
4. **Agreement:** the 3 nearest structural voters point at Sarr, N. Mendy, Kouyaté → **0**. (Each
   voter points at whichever candidate he favours most, and these candidates are not shown.)
5. **Final:** = V3 → **Sarr ✘**.

Only Dumfries votes for Diallo, and he says "Dumfries is rarely this close to Diallo in this zone".
Diallo really was far up the pitch, so the company table was right about the past but wrong about
this moment.

### Example 4: V4.3 still wrong, Aké vs de Jong (the main failure)

**Results:** truth Aké. V3 Aké ✔, V4.2 Aké ✔, **V4.3 de Jong ✘**.

1. **V3:** Aké −0.07 (left **3.2 s** ago, 2 m from his predicted spot); de Jong −0.45 (away 15.6 s,
   22 m).
2. **Crowd:** nobody within 15 m, so not crowded.
3. **Structural voters:**
   - Aké's clue: van Dijk +0.48 and Dia +1.48 → **+0.90**;
   - de Jong's clue: van Dijk +0.44 and Berghuis +0.83 → **+0.60**.
   - Aké's clue is the *better* one.
4. **Time gate:** Aké left less than 5 s ago → his u = **0**. de Jong's u = 1.36.
   - Agreement: Aké, Aké, de Jong → 0.5.
   - de Jong gets 1.36 × 0.5 × 0.60 = **+0.41**, so −0.45 → **−0.04**.
5. **Final:** de Jong −0.04 beats Aké −0.07 → **de Jong ✘**.

**One-line reason:** a positive bonus given only to the candidate who has been away longer overruled
a player who left 3 s ago, 2 m from the entry.

## 7. What still goes wrong, and next steps

- **Centre the clue across candidates.** For each re-entry, subtract the average clue over the
  candidates, so only differences count. Then "has partners on screen" stops being a bonus.
- **Gate the whole re-entry, not each candidate.** If the best V3 candidate left less than 5 s ago,
  no candidate gets a partner term.
- **Keep the weight small.** u_max 2 lets the clue swamp V3; V4.1's 0.1 was safer.
- **Order between line neighbours on the same side** (Blind / de Jong) carries little information.
  Use order mainly across lines (ahead/behind) and against direct opponents.
- **The crowd rule** was harmless and fixed the crowded-box mistake. Keep it, but let the order
  check speak in the box when the structural voters agree.
- **The "empty slot" idea.** The learned formation tells, at any moment, which **slots** of the
  team picture are empty: for example, "nobody is in the left-wing / defence slot right now". A
  newcomer arriving near an empty slot is probably that slot's owner. This uses the structure
  directly, without votes, and is naturally centred: only one player owns each slot.
- **Roles and partners in the re-check (chained mode).**
  - Over time, a named player should keep his role: a "left-back" who is always in the right-wing
    slot is probably misnamed.
  - His structural partners should keep their usual order around him.
  - A re-check function can test both every few seconds and swap names that break the structure.
- **More data:** the second half (with the teams' ends mirrored) to check whether any of this holds
  outside the part we studied.

## 8. Choices made

1. **Roles:**
   - Lines by a 1-D 3-group clustering of the median forward position.
   - Lanes by left-right rank, 2 players per lane.
   - The goalkeeper is the player furthest from the centre line.
   - V3's team picture (used for the relative positions) still leaves out the roster goalkeeper,
     exactly as V3 does. The roles themselves never read the roster.
2. **Stability** = strength ÷ (1 + spread / 10 m), with spread = the standard deviation of the offset.
   A pair needs 5 s together.
3. **Order** uses pitch coordinates (period 1 only), with a 2 m margin, against "how often anybody is
   on that side of P".
4. **Agreement over structural voters:**
   - take the 3 nearest on-screen players who vote for at least one candidate;
   - a voter who is a partner of only one candidate points at him if his vote is positive.
5. **Crowd** for scoring = in a penalty area or ≥ N players within 15 m (N tuned). For the
   crowded-vs-not table, N = 6 is fixed.
6. **Ablations** each tune only their new settings plus u_max and u_half, on validation. u_max now
   goes up to 4 because V4.2 had hit 2.
7. **Disclosure:** none of the numbers above was seen before the single test run. But the design
   choices themselves came from studying this test part earlier (honesty note).

## Plots (`reid/plots/v4_3/`)

1. `1_learned_formation.png`: the learned formation for each team (lines, lanes, roster as a check).
2. `2_partner_network.png`: structural partners for each team (flank triangle, line neighbours,
   direct opponents).
3. `3_bars.png`: V3, V4.2, V4.3, the three ablations, last seen and random (all and hard events).
4. `4_accuracy_vs_time_away.png`: V3, V4.2 and V4.3 by time away, test and validation.
5. `5_crowded_vs_not.png`: crowded vs not crowded entries for V3, V4.2, V4.3 and the crowd ablation.
6. `6_validation_tuning.png`: u_max, the company/order balance, and the crowd settings.
7. `7_worked_examples.png`: the four examples. Arrows are structural voters, with their votes; the
   dotted circle is the 15 m crowd zone.
