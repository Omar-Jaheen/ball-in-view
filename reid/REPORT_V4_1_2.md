# V4.1 and V4.2: two partner clues, compared with V3 and V4

Fixed-camera export (`exports/3812`, period 1). The split is the same as before:

| | Maps / tables from | Re-entries |
| --- | --- | --- |
| **Validation** | frames 0–60 % | 60–70 %: 229 re-entries |
| **Test** | frames 0–70 % | 70–100 %: 831 re-entries |

Scoring is case by case (the system is told the truth after each re-entry). All settings were
chosen on validation only, and the test was run once with them.

Every number comes from [results/v4_1_2_tables.md](results/v4_1_2_tables.md),
[results/v4_1_2_summary.json](results/v4_1_2_summary.json) and
[results/v4_1_2_examples.md](results/v4_1_2_examples.md). Rerun with `python -m reid.v41.evaluate`
(about 1.5 minutes).

> **Honesty note.** Both designs (the time gate, the 5 nearest voters, the agreement rule, the zone
> company) were suggested **after looking at the test part** in [DIAG_PARTNER.md](DIAG_PARTNER.md).
> The settings were tuned on validation only, but the test part is no longer a clean, unseen test
> for these ideas. The real confirmation has to come from **new data**: the second half, or another
> match. Also, a code check printed one untuned test score per version (V4.1 85.8 %, V4.2 88.4 %);
> nothing was chosen from them.

**Short answers**

- **Neither version clearly beats V3.**
  - V4.2: 89.3 % vs V3's 88.8 %. It is right where V3 is wrong 16 times, and the reverse happens
    12 times, so it could be chance (p = 0.57).
  - V4.1: 88.3 %, right 5 times where V3 is wrong and wrong 9 times where V3 is right (p = 0.42).
- **V4.1 fixed most of V4's 2–5 s problem.**
  - 2–5 s: V4 88.8 % → V4.1 93.2 % (V3: 95.1 %).
  - Close exit points that the clue overruled: V4 16 → V4.1 4 → V4.2 1.
- **The zone-company idea is different but not better yet.** It is the best row on the test and on
  validation, but only by a few events, and it confuses Blind and de Jong more often.

---

## 1. What each version does

Both versions keep V3's whole pipeline:

1. only one candidate → him;
2. quick match (left < 2 s ago and inside the circle; if 2+ fit, the closest);
3. otherwise, score every candidate;
4. newcomers on the same frame are named together, so no name is used twice.

Only the score changes:

> **score = V3 score + u(t) × agreement × clue**
>
> - **u(t), the time gate:** 0 if the candidate left less than 5 s ago. After that it grows:
>   u_max × (t − 5) / (t − 5 + u_half).
> - **agreement:** the 3 on-screen players nearest to the entry each "point at" the candidate they
>   favour most.
>   - All 3 point at the same candidate → 1.
>   - Two of them do → 0.5.
>   - Otherwise → 0, which means exactly V3 for this re-entry.
> - **u_max = 0 gives exactly V3** (unit test, and checked on all 831 test re-entries).

The gate is applied **per candidate**. A candidate who left 3 s ago gets no clue, but a rival who left
20 s ago can still get one. That matters below.

**V4.1, V4's clue, fixed.** It uses the same maps as V4: "where X usually stands, seen from P", in
5 m squares. The steps:

1. Take the 5 on-screen players nearest to the entry (both teams).
2. Each gives a vote = log(map value at "entry − P" ÷ chance), weighted by strength × e^(−distance/20 m).
3. The clue = the weighted average vote.

**V4.2, the zone company (Zeyad's idea).** Cut the pitch into big zones. For every player and zone,
learn **who is usually within R metres of him while he is in that zone**. The steps:

1. **Training** (every 3rd frame, on-camera players only, frames before the part starts):
   - N[Z, X] = frames X was in zone Z;
   - C[Z, X, P] = frames P was within R of X while X was in Z.
2. **Typical rate** of P in zone Z = how often P is within R of whoever is in Z.
3. **Rate** for the pair = (C + α × typical) / (N + α). This is "shrunk" towards typical when there
   is little data.
4. **Lift** = rate ÷ typical. 2 = P is twice as often around X as around a typical player there.
5. **At a re-entry:**
   - Z = the entry's zone;
   - voters = on-screen players within R of the entry (the nearest 5);
   - clue(X) = the weighted average of log(lift), with weight e^(−distance/20 m).
   - If X has fewer than min_n frames in Z, or nobody votes, the clue is neutral.

## 2. Chosen settings (validation only)

Tuning scores each re-entry on its own (no group step), as for V2–V4. That is why V3 shows 79.5 %
here but 83.4 % in the validation table below.

| Version | Settings | Validation top-1 |
| --- | --- | ---: |
| V3 | unchanged | 79.5 % |
| **V4.1** | strength kept (on), u_max 0.1, u_half 5 s | 80.3 % |
| **V4.2** | 9 × 4 zones, R = 20 m, α = 50 frames, min N = 100 frames (10 s), distance weight on, u_max 2.0, u_half 15 s | 81.2 % |

Plot `4_validation_tuning.png` shows the search:
- **V4.1** only helps with a small weight (0.1); bigger weights hurt fast.
- **V4.2** likes a much bigger weight (0.5–2). 2.0 is the edge of the grid, so a larger value was
  not tried.

On validation, the gains are 2 events (V4.1) and 4 events (V4.2) out of 229.

## 3. Results

### Main table

Top-1 %. Hard = the re-entries V1's quick match does not decide (the same set for every row).

| Method | **Test** top-1 | top-3 | hard | group | held | moving | **Validation** top-1 | hard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | 23.9 | 61.2 | 23.5 | 15.5 | 25.1 | 23.8 | 22.4 | 20.9 |
| Last seen | 79.7 | 95.5 | 74.6 | 60.2 | 71.0 | 80.0 | 68.6 | 65.4 |
| V3 | 88.8 | 97.2 | 85.7 | 76.1 | 83.9 | 89.0 | 83.4 | 80.8 |
| V4 | 87.7 | **98.0** | 84.9 | **80.5** | 74.2 | 88.2 | 84.3 | 81.9 |
| V4.1 | 88.3 | 97.2 | 85.4 | 75.2 | 83.9 | 88.5 | 83.8 | 81.3 |
| **V4.2** | **89.3** | 97.0 | **86.2** | 75.2 | **87.1** | **89.4** | **85.2** | **82.4** |

Test: 831 re-entries (hard 615, group 113, held 31). Validation: 229 (hard 182, group 65, held 14).

### By time away (top-1 %)

| Time away | Test n | V3 | V4 | V4.1 | V4.2 | Validation n | V3 | V4 | V4.1 | V4.2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| < 1 s | 146 | 99.3 | 99.3 | 99.3 | 99.3 | 20 | 100.0 | 100.0 | 100.0 | 100.0 |
| 1–2 s | 120 | 99.2 | 99.2 | 99.2 | 99.2 | 36 | 100.0 | 100.0 | 100.0 | 100.0 |
| 2–5 s | 206 | **95.1** | 88.8 | 93.2 | **95.1** | 47 | 97.9 | 97.9 | 95.7 | 97.9 |
| 5–10 s | 127 | 80.3 | 79.5 | 78.0 | **81.1** | 28 | 96.4 | 92.9 | **100.0** | 92.9 |
| 10–20 s | 104 | **82.7** | 81.7 | **82.7** | 81.7 | 53 | 60.4 | **69.8** | 62.3 | 67.9 |
| 20–30 s | 65 | 70.8 | **75.4** | 73.8 | 73.8 | 33 | 66.7 | 63.6 | 66.7 | **72.7** |
| > 30 s | 63 | 69.8 | **74.6** | 71.4 | 73.0 | 12 | 66.7 | 58.3 | 66.7 | 58.3 |

### Is any difference real?

Each row counts, on the same events, how often only one of the two methods is right. A lopsided
split means a real difference; a close one could be chance.

| Comparison | Test: only first right | only second right | p | Validation | p |
| --- | ---: | ---: | ---: | --- | ---: |
| V4.1 vs V3 | 5 | 9 | 0.42 | 2 vs 1 | 1 |
| V4.2 vs V3 | 16 | 12 | 0.57 | 10 vs 6 | 0.45 |
| V4.1 vs V4 | 28 | 23 | 0.58 | 8 vs 9 | 1 |
| V4.2 vs V4.1 | 22 | 14 | 0.24 | 10 vs 7 | 0.63 |

**None of these differences is bigger than chance.**

### "Overruled a close exit point"

These are re-entries where the true player's predicted spot was within 5 m of the entry and the quick
match did not decide. On the test that is 213 re-entries, and V3 gets 203 right.

| Version | Broke (V3 right, version wrong) | Fixed (V3 wrong, version right) |
| --- | ---: | ---: |
| V4 | 16 | 3 |
| **V4.1** | **4** | 0 |
| **V4.2** | **1** | 2 |

On validation, it is 1 / 0 / 1 broken out of 62.

### When is the clue switched on? (test)

| Group | V4.1 n (%) | V4.1 top-1 | V3 top-1 | V4.2 n (%) | V4.2 top-1 | V3 top-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Decided before the clue (only candidate or quick match) | 292 (35 %) | 98.3 | 98.3 | 292 (35 %) | 98.3 | 98.3 |
| Truth away < 5 s: his clue is off (a rival's may be on) | 199 (24 %) | 93.5 | 95.5 | 199 (24 %) | 95.5 | 95.5 |
| Off: the 3 nearest voters disagree | 56 (7 %) | 60.7 | 60.7 | 146 (18 %) | 78.1 | 78.1 |
| On, half (2 of 3 agree) | 160 (19 %) | 75.6 | 75.0 | 141 (17 %) | 78.7 | 78.0 |
| On, full (all 3 agree) | 124 (15 %) | 85.5 | 86.3 | 53 (6 %) | **75.5** | 69.8 |

What this means:
- The clue is on, fully or half, for 34 % of re-entries in V4.1 and 23 % in V4.2.
- When it is on, it changes the result by only a few events either way.
- V4.1's small loss is in the "truth away < 5 s" group (93.5 vs 95.5 %). There, the true player's
  clue is off, but a rival who left longer ago still gets a boost.

Plot: `5_agreement_groups.png`.

### Neighbour pairs (top-1 mix-ups, test)

| Pair | V3 | V4 | V4.1 | V4.2 |
| --- | ---: | ---: | ---: | ---: |
| Sabaly / Koulibaly | 1 | 1 | 2 | 0 |
| Koulibaly / Cissé | 2 | 2 | 2 | 2 |
| Kouyaté / N. Mendy | 1 | 2 | 1 | 3 |
| Blind / de Jong | 3 | 2 | 2 | **5** |
| Gakpo / Dumfries | 2 | 1 | 2 | 2 |

### Main takeaways

- **Neither V4.1 nor V4.2 beats V3 by more than chance.** V4.2 is the best row on both parts, but
  only by a handful of events: 16 vs 12 on the test, 10 vs 6 on validation.
- **V4.1 fixed V4's main fault.** The time gate and the agreement rule stopped the clue from
  overruling close exit points (16 → 4) and won back most of the 2–5 s loss (88.8 → 93.2 %). But
  with the small weight validation chose, it now does almost nothing: 5 won, 9 lost against V3.
- **The zone company adds something different but noisy.**
  - It is the only clue that helps when all 3 voters agree (75.5 vs 69.8 %).
  - It does best when the camera is held (87.1 vs 83.9 %, only 31 events).
  - But in crowded zones everyone is "company" (see example 3), and it mixes up Blind and de Jong
    more often (5 vs 3).

## 4. Worked examples (test part)

Pictures: `6_worked_examples.png`. Every number is in
[results/v4_1_2_examples.md](results/v4_1_2_examples.md).

"Points at" means the candidate a voter favours most among **all** candidates, not only the two
shown.

### Example 1: Diallo vs Sarr (Diallo away 24 s; plot v4/6 top-left)

**Results:** V3 Sarr ✘, V4 Diallo ✔, V4.1 Sarr ✘, V4.2 Sarr ✘.

**Step 1, V3.**
- Diallo: away 24.1 s, predicted spot 16 m from the entry, score −0.22.
- Sarr: away 9.8 s, 3.8 m away, score −0.17.
- So V3 picks Sarr by 0.05.

**Step 2, V4.1.** The 5 nearest players are Dumfries (5 m), Gueye (16), de Jong (18), Dia (25) and
van Dijk (25).
- Dumfries votes +3.16 for Diallo and +2.76 for Sarr; he points at Diallo.
- Gueye points at N. Mendy, and de Jong points at Koulibaly.
- Three different answers → **agreement 0**, so V4.1 = V3 → **Sarr ✘**.
- Diallo's clue was +2.34 against Sarr's +1.15, but it was not used.
- V4 used it, with every on-screen player voting and no agreement check, and was right here. This
  is the price of the safety rule.

**Step 3, V4.2.** The entry zone is column 5 of 9, row 1 of 4 (the middle column, along the
bottom touchline). The voters within 20 m are Dumfries, Gueye and de Jong.

| Voter | Near Diallo in this zone | Lift for Diallo | Near Sarr in this zone | Lift for Sarr | Points at |
| --- | --- | ---: | --- | ---: | --- |
| Dumfries (5 m) | 72 of 576 frames | 0.44 | 760 of 1,165 | 2.02 | Sarr |
| Gueye (16 m) | 33 of 576 | 0.27 | 394 of 1,165 | 1.22 | N. Mendy |
| de Jong (18 m) | 0 of 576 | 0.08 | 111 of 1,165 | 0.59 | N. Mendy |

(Typical rates in this zone: Dumfries 0.32, Gueye 0.28, de Jong 0.17.)

- Agreement: Sarr, N. Mendy, N. Mendy → **0.5**.
- Clue: Diallo −1.37, Sarr +0.26.
- Gate: Diallo u = 1.12, Sarr 0.49.
- Final: Diallo −0.22 + 1.12 × 0.5 × (−1.37) = **−0.99**; Sarr −0.17 + 0.49 × 0.5 × 0.26 = **−0.11**.
- → **Sarr ✘**.

The company table says "Diallo is rarely around these players in this zone". That is true in
general, but it was this moment that mattered.

### Example 2: Diallo vs Diatta (Diallo away 3 s; plot v4/6 bottom-left, V4's mistake)

**Results:** V3 Diallo ✔, V4 Diatta ✘, V4.1 Diallo ✔, V4.2 Diallo ✔.

**Step 1, V3.**
- Diallo: away 3.4 s, 1.7 m from his predicted spot, score −0.08.
- Diatta: away 16.6 s, 24 m away, score −0.41.

**Step 2, the time gate.** Diallo left 3.4 s ago, which is less than 5 s, so **his u = 0**: his clue
is switched off.
- Diatta left 16.6 s ago, so his gate is open: u = 0.07 (V4.1) and 0.87 (V4.2).
- Agreement: V4.1's three nearest point at Gueye, Diatta, Diatta; V4.2's at Diatta, Diatta, Gueye.
  Both give **0.5**.
- Diatta's boost:
  - V4.1: 0.07 × 0.5 × 2.77 = +0.10, so −0.41 → −0.31;
  - V4.2: 0.87 × 0.5 × 0.30 = +0.13, so −0.41 → −0.28.
- Diallo stays at −0.08, so **both say Diallo ✔**.
- In V4, the clue was on for Diallo too (with a strong negative vote from N. Mendy), and that is
  what flipped it.

### Example 3: Blind vs Bergwijn (V4.1 right, V4.2 wrong)

**Results:** V3 Blind ✔, V4 Blind ✔, V4.1 Blind ✔, V4.2 Bergwijn ✘.

**Step 1, V3.**
- Blind: away 9.9 s, 24 m from his predicted spot, score −0.59.
- Bergwijn: away 42.6 s, 43 m away, score −0.80.

**Step 2, V4.1.** The 3 nearest are Diatta (7 m), Aké (11 m) and Noppert (12 m). All point at
**Blind**, for example Diatta's votes are +3.06 for Blind and +1.40 for Bergwijn. So **agreement 1**.
- Clues: Blind +2.77, Bergwijn +0.28.
- Gates: u = 0.05 and 0.09.
- Final: Blind −0.45, Bergwijn −0.78 → **Blind ✔**.

**Step 3, V4.2.** The zone is column 2 of 9, row 3 of 4 (near the left-hand goal). Bergwijn spent 496
frames there, and Diatta, Aké, de Ligt and Dia were within 20 m of him on **all 496**. Near a crowded
goal, everyone is "around" a striker.
- So Bergwijn gets lifts of 1.1–1.5 from every voter, while Blind gets 0.8–1.3.
- All 3 point at **Bergwijn**, so agreement 1.
- Clues: Blind +0.02, Bergwijn +0.21.
- With Bergwijn away 43 s, his gate is wide open (u = 1.43), against Blind's 0.50.
- Final: Bergwijn −0.80 + 1.43 × 0.21 = −0.50; Blind −0.58 → **Bergwijn ✘**.

This shows V4.2's weak spot: in crowded zones "who is around him" measures the crowd, not real
partnership.

## 5. What still goes wrong, and next steps

- **Both clues are small.** The chosen weights mean the clue only matters in near-ties. Over 831
  test re-entries, V4.1 changed 14 answers and V4.2 changed 28 (counted against V3).
- **The per-candidate time gate still lets a long-gone rival get a boost** against a player who
  just left (V4.1: 93.5 vs 95.5 % in that group). Next step: switch the clue off for the whole
  re-entry when the best V3 candidate left less than 5 s ago.
- **Agreement is a strict filter.** In example 1 it threw away V4's correct answer.
- **V4.2 in crowded zones:** use a smaller R near the goals, or divide by how crowded the zone usually
  is. A lift built from "is P near X more than P is near anyone" already does part of this, but not
  enough in the box.
- **Blind / de Jong** get mixed up more in V4.2: their company is the same Dutch midfield crowd.
- **Data:** 229 validation re-entries decide every setting, and V4.2's weight hit the edge of the
  search grid (2.0). Before trusting either version, it needs the second half, or another match.
  - Zones must be mirrored for the second half, because the teams change ends.
  - The partner maps should then be learnt per half or mirrored too.

## 6. Choices made and open questions

1. **Branch:** `zeyad/reid-v4-1` from `zeyad/reid-v4-diag`. The new code is in `reid/v41/` (shared
   core, V4.1 clue, tuning, evaluation, examples, plots) and `reid/v42/company.py`. No V1–V4 file
   changed, and the V3 and V4 test numbers are reproduced exactly (unit test).
2. **Agreement with only 2 pointing voters** that agree counts as 0.5 ("2 agree"). A voter with no
   opinion (votes for fewer than 2 candidates) does not point.
3. **"Points at"** = the voter's highest vote (V4.1) or lift (V4.2) over all candidates he has data
   for.
4. **V4.2's typical rate** for P in zone Z = all frames P was within R of someone in Z, divided by
   all frames of other players in Z.
5. **Grids searched:**
   - α: 10, 50 or 200 frames; min N: 30 or 100 frames; distance weight on or off;
   - zones 4 × 3, 6 × 3 or 9 × 4; R = 10, 20 or 30 m;
   - u_max and u_half as specified.
   That is 108 V4.2 clue settings × 24 weights, and 2 V4.1 settings × 24 weights.
6. **Rows on validation** use the same 0–60 % maps that the tuning used, so those numbers are not
   independent of the tuning.
7. **Open question:** would a whole-event time gate (no clue at all when V3's favourite left less
   than 5 s ago) remove V4.1's remaining 2–5 s loss? Decide on new data.

## Plots (`reid/plots/v4_1_2/`)

1. `1_bars.png`: V3, V4, V4.1, V4.2, last seen and random, on all and hard test events.
2. `2_accuracy_vs_time_away.png`: V3, V4, V4.1 and V4.2 by time away, test and validation.
3. `3_company_tables.png`: V4.2's company tables for Diallo and Sarr in their two most common zones
   (who is usually within 20 m of them, as a lift).
4. `4_validation_tuning.png`: u_max for both versions; zone grid and radius for V4.2.
5. `5_agreement_groups.png`: accuracy when the clue is fully on, half on or off, V3 vs each version.
6. `6_worked_examples.png`: the three examples above, for V4.1 and V4.2. Each line is a voter:
   thickness = weight, and the colour shows who he points at.
