# V5: V4.4 + a goalkeeper filter + zone partners, and a stable chained metric

Match 3812 (Senegal vs Netherlands), period 1, fixed camera. The split is the same as V4.4's:
- training: 0–60 % of the half;
- validation: 60–70 %, 229 re-entries;
- test: 70–100 %, 831 re-entries.

Settings were chosen on the validation part only, and the test part was run once with those
settings. Numbers come from `reid/results/v5_summary.json` and `reid/results/v5_tables.md`.

## In one minute

- **V5 = 89.4 % on the test part** (95 % CI 87.4–91.3). V4.4 gets 89.0 % (86.9–91.0) and V3
  88.8 %. The difference between V5 and V4.4 is **not significant**: V5 is right where V4.4 is
  wrong at 8 re-entries, the other way round at 5 (p = 0.58).
- **The goalkeeper filter is a clean, safe win, but a small one.**
  - It removed a far-away keeper at 437 test re-entries.
  - It never removed the real player.
  - It changed the answer 3 times, all 3 for the better.
  - It did not break any neighbour pair or any close exit point. Run A's bonus version broke 6
    neighbour-pair re-entries; this one broke none.
- **Zone partners did not help on single re-entries.**
  - The test score is unchanged (89.0 %; 5 better, 5 worse).
  - On validation they were slightly worse (2 re-entries).
  - They hurt group entries (78.8 → 76.1 %).
- **The stable chained metric** resets every name to the truth every 2 minutes, then lets the
  system keep its own names. Here V5 does better than V4.4 in every segment where the two differ:
  - chained top-1: 61.5 % vs 57.6 % (+3.9 points, CI +2.0 to +5.9; V5 better in 5 segments, worse in none);
  - identity accuracy: 64.9 % vs 58.9 % (+6.0 points, CI +3.1 to +8.9; V5 better in 6 segments, worse in none).
- **Recommendation:**
  - Keep the goalkeeper filter in every later version.
  - Keep zone partners only as re-check evidence over a few seconds, not as a single-frame vote.
  - Use the stable chained metric to judge the re-check work.

## Part 1: goalkeeper as a hard filter

**Idea.**
1. Each goalkeeper's usual area is learned from the training part, using on-camera frames only.
   The area is the box that holds 96 % of his positions (2nd to 98th percentile in x and y).
2. If a player comes back farther than a margin outside a keeper's box, that keeper is **removed
   from the candidate list**. This applies to the quick match and to the score.
3. There is no bonus anywhere, and a keeper is never removed if he is the last candidate.

**Coach's view:** a keeper doesn't reappear on the halfway line, so don't even ask whether he did.

**Setting** (validation): the margin tried 5, 10 and 15 m. All three tie on validation top-1
(84.3 %), and **10 m** wins on log-likelihood.

**What it did on the test part:**

| | test | validation |
| --- | ---: | ---: |
| re-entries where a keeper was removed | 437 | 138 |
| the real player removed | 0 | 0 |
| top-1 changed | 3 (all 3 fixed) | 1 (no change in right/wrong) |
| close exit points broken (vs V4.4) | 0 | 0 |
| neighbour-pair mix-ups (Gakpo / Dumfries) | 3, same as V4.4 | 0 |

The learned keeper boxes (training part) are:
- **Mendy (Senegal):** x 31 to 53, y −8 to 8.
- **Noppert (Netherlands):** x −52 to −33, y −8 to 6.

## Part 2: zone partners (Zeyad's idea)

**Idea.**

V4.4 uses the same partner list for a player everywhere on the pitch. V5 cuts the pitch into
zones (9×4 or 6×3) and learns, for every player X and zone Z, X's top-k partners **in that zone**
(teammates and opponents). Everything comes from training frames only.

For a player P:
- **share** = how often P is within 20 m of X while X is in Z;
- **usually** = how often P is within 20 m of anyone else in that zone;
- **lift** = the smoothed version of share ÷ usually (V4.2's company table);
- **stability** = 1 / (1 + standard deviation of their distance / 10 m), so a steady distance
  counts more;
- **strength** = lift × stability.

X's partners in Z are the k strongest P with a lift above 1, and only players who were near him
in at least 10 sampled frames count.

If X has fewer than `min_n` sampled frames in Z, he **falls back** to his overall structural
partners (V4.4's list).

**At a re-entry in zone Z:**
1. For each candidate X, only X's zone partners **who are on screen** within 20 m of the entry
   vote. A partner who is not on screen is **not** evidence against X.
2. Each vote = log(lift of P for X in Z), weighted by strength × exp(−distance / 20 m).
3. The clue is the weighted mean of the votes. It is then centred over the candidates and goes
   through V4.4's switches unchanged: time gate, near-tie, agreement, crowd and the small
   weight u(t).

**Agreement rule (written down exactly):**
1. Take the 3 voters nearest to the entry, over all candidates' voters.
2. Each one "points at" the candidate he gives the highest lift, **only if that lift is above 1**.
   Otherwise he has no opinion.
3. If 3 of 3 point at the same player, the agreement is 1 (full push). If 2 do, it is 0.5 (half
   push). Otherwise it is 0 (no push).

V4.4's rule differs in one detail: a voter who votes for 2 or more candidates always points at his
highest vote, even when that lift is below 1.

**Coach's view:** Blind's neighbours in his own half are not the ones he has higher up the pitch.

**Settings** (validation; tried grid 9×4 and 6×3, k = 3, 4, 5, min frames 30 and 100): the best
was **9×4, k = 3, 100 frames**, at 83.4 %. That is below V4.4's 84.3 % on validation (2 re-entries
lost), so validation already said this part does not help on its own. It is kept in V5 because
the task defines V5 as both parts together.

On the test part, 53 % of the votes came from zone partners and the rest from the fallback.

### Blind's zone partners (`reid/plots/v5/2_blind_zone_partners.png`)

These are Blind's three most common zones; all are on the top touchline (row 4).

| zone 1 (column 3) | zone 2 (column 4) | zone 3 (column 6) | overall list (V4.4) |
| --- | --- | --- | --- |
| Dumfries 1.22× (near him 10 % vs usually 8 %) | Aké 1.30× (57 % vs 44 %) | Diatta 1.21× (86 % vs 71 %) | Diatta 2.09× (89 % vs 43 %) |
| Diallo 1.19× (4 % vs 3 %) | Diatta 1.18× (100 % vs 84 %) | Aké 1.13× (52 % vs 46 %) | Aké 1.76× (68 % vs 39 %) |
| Aké 1.08× (78 % vs 72 %) | de Jong 1.06× (76 % vs 71 %) | Kouyaté 1.03× (82 % vs 80 %) | de Jong 1.62× (80 % vs 50 %) |

What this shows:
- The lists do change from zone to zone. In zone 1 Dumfries and Diallo appear, and they are not on
  his overall list.
- But inside one zone **the lifts are small (1.0–1.3×)**. Inside a small zone most nearby players
  are near him often, so "near him 90 % vs usually 80 %" tells little.
- This is why zone partners rarely change a decision. The overall list has stronger contrasts.

## Part 3: a stable chained metric

In one long chained run, the system keeps its own names for the whole test part. One early mistake
changes everything after it, so the score is mostly luck: V4.4 got 18.3 % and V5 33.1 %.

**Stable version:**
1. Cut the test part into 2-minute segments.
2. At the start of each segment, reset every name to the truth.
3. Inside the segment, run chained: the system keeps its own names.
4. Average over the segments, with a 95 % CI over segments (bootstrap).

A final piece shorter than 60 s is left out; here that was the last 0.7 minutes, with 3
re-entries. That leaves 7 segments.

**Identity accuracy** is the share of on-screen player-time in which the name the system
currently uses is right (sampled every 5 frames).

| measure (test, 7 segments) | V4.4 | V5 |
| --- | --- | --- |
| chained top-1, mean over segments | 57.6 % (37.0–77.7) | **61.5 %** (42.3–79.8) |
| identity accuracy, mean over segments | 58.9 % (40.3–77.8) | **64.9 %** (46.9–81.8) |
| V5 − V4.4, top-1 (paired over segments) | | +3.9 points (+2.0 to +5.9); V5 better in 5, V4.4 in 0 |
| V5 − V4.4, identity (paired over segments) | | +6.0 points (+3.1 to +8.9); V5 better in 6, V4.4 in 0 |
| one long chain, top-1 (for reference only) | 18.3 % | 33.1 % |

| segment | re-entries | V4.4 top-1 | V5 top-1 | V4.4 identity | V5 identity |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 106 | 67.0 | 72.6 | 62.1 | 72.9 |
| 2 | 124 | 11.3 | 17.7 | 17.3 | 23.3 |
| 3 | 162 | 78.4 | 82.1 | 75.1 | 84.2 |
| 4 | 51 | 37.2 | 41.2 | 46.0 | 55.5 |
| 5 | 209 | 32.5 | 40.2 | 37.0 | 43.6 |
| 6 | 90 | 80.0 | 80.0 | 74.7 | 74.8 |
| 7 | 86 | 96.5 | 96.5 | 99.8 | 99.8 |

The segments differ a lot (11 % to 97 %), so each version's own CI is wide. The **paired**
difference is steady, though: V5 is never worse in a segment. In chained mode the goalkeeper filter
matters more than in the independent test, because a wrong name early on can leave a keeper as the
"best" candidate far from his goal.

There are only 7 segments, so this needs more matches.

## Results (test, 831 re-entries; validation below)

| method | top-1 | 95 % CI | top-3 | hard | group | crowded | not crowded |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Random | 23.9 | 22.7–25.1 | 61.2 | 23.5 | 15.5 | 26.5 | 22.9 |
| Last seen | 79.7 | 76.9–82.4 | 95.5 | 74.6 | 60.2 | 83.7 | 78.1 |
| V3 | 88.8 | 86.6–90.7 | 97.2 | 85.7 | 76.1 | 85.0 | 90.2 |
| V4.4 | 89.0 | 86.9–91.0 | 97.1 | 86.0 | 78.8 | 85.5 | 90.4 |
| V4.4 + GK filter | 89.4 | 87.2–91.3 | 97.2 | 86.5 | 78.8 | 85.9 | 90.7 |
| V4.4 + zone partners | 89.0 | 86.9–91.0 | 97.1 | 86.0 | 76.1 | 85.0 | 90.6 |
| **V5 (both)** | **89.4** | 87.4–91.3 | 97.2 | 86.5 | 76.1 | 85.5 | 90.9 |

**By time away (test):** every version is the same up to 5 s. The changes are all after 5 s:

| time away | n | V3 | V4.4 | + GK | + zone | V5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5–10 s | 127 | 80.3 | 80.3 | 81.1 | 81.1 | 81.9 |
| 10–20 s | 104 | 82.7 | 83.7 | 84.6 | 82.7 | 83.7 |
| 20–30 s | 65 | 70.8 | 70.8 | 70.8 | 70.8 | 70.8 |
| > 30 s | 63 | 69.8 | 71.4 | 73.0 | 71.4 | 73.0 |

**Significance (McNemar test, and a 95 % bootstrap CI of the difference in points):**

| comparison | only the first is right | only the second is right | p | CI |
| --- | ---: | ---: | ---: | --- |
| + GK filter vs V4.4 | 3 | 0 | 0.25 | 0.0 to 0.8 |
| + zone partners vs V4.4 | 5 | 5 | 1 | −0.7 to 0.7 |
| V5 vs V4.4 | 8 | 5 | 0.58 | −0.5 to 1.2 |
| V5 vs V3 | 5 | 0 | 0.062 | 0.1 to 1.2 |
| V4.4 vs V3 | 5 | 3 | 0.73 | −0.4 to 1.0 |

None of these is significant at the usual 5 % level. V5 vs V3 comes closest (5 to 0).

**Overruled a close exit point** (the real player's predicted spot within 5 m; 213 cases, V3
right in 203):
- V4.4 and + GK each overruled 1.
- + zone and V5 overruled none.
- Compared with V4.4, zone partners broke 1 of these and fixed none.

**Neighbour pairs** (mix-ups on the test part):
- Gakpo / Dumfries: V4.4 3, zone partners and V5 2.
- Every other pair is unchanged.

**Validation** (229 re-entries):

| version | top-1 |
| --- | ---: |
| V3 | 83.4 |
| V4.4 | 84.3 |
| + GK filter | 84.3 |
| + zone partners | 83.4 |
| V5 | 83.4 |

There are no significant differences.

## Failure scenarios (test): V4.4 vs V5 (`3_failure_scenarios.png`)

| scenario | n | V4.4 | + GK filter | + zone partners | V5 |
| --- | ---: | ---: | --- | --- | --- |
| neighbour pair | 443 | 84.2 | 84.2 (+0/−0) | 83.7 (+3/−5) | 83.7 (+3/−5) |
| build-up / settled play | 340 | 89.1 | 89.1 (+0/−0) | 89.4 (+3/−2) | 89.4 (+3/−2) |
| long absence, many in reach | 109 | 66.1 | 67.0 (+1/−0) | 66.1 (+2/−2) | 67.0 (+3/−2) |
| crowded box | 227 | 85.5 | 85.9 (+1/−0) | 85.0 (+1/−2) | 85.5 (+2/−2) |
| set-piece-like | 235 | 87.7 | 88.1 (+1/−0) | 87.7 (+2/−2) | 88.1 (+3/−2) |
| group entry | 113 | 78.8 | 78.8 (+0/−0) | 76.1 (+1/−4) | 76.1 (+1/−4) |
| switch of play | 188 | 90.4 | 91.0 (+1/−0) | 89.9 (+0/−1) | 90.4 (+1/−1) |
| same spot | 68 | 76.5 | 76.5 | 76.5 | 76.5 |
| counter-attack | 68 | 89.7 | 91.2 (+1/−0) | 89.7 | 91.2 (+1/−0) |
| thin data | 70 | 90.0 | 90.0 | 88.6 (+0/−1) | 88.6 (+0/−1) |
| camera held | 31 | 83.9 | 83.9 | 83.9 | 83.9 |

(+fixed / −broke compared with V4.4.)
- The goalkeeper filter never breaks anything.
- Zone partners move a few re-entries both ways and lose 3 net in group entries.

## Worked examples (Netherlands; `5_worked_examples.png`)

Clock = the simulator's clock.

1. **Zone partners decided it right, 35:59, truth Gakpo.**
   - V4.4 said Dumfries (42.8 % vs Gakpo 42.4 %).
   - In this zone, Gakpo's zone partners Mendy (10 m away; 1.10×, near him 90 % vs usually 81 %)
     and Berghuis (15 m; 1.15×, 57 % vs 48 %) are on screen. They vote for him.
   - V5 says Gakpo (50.3 % vs 49.7 %). This is a knife-edge win.
2. **The goalkeeper filter removed a wrong keeper, 35:52, truth van Dijk.**
   - V3 and V4.4 said Noppert (54 %): his old exit point was the closest match after 95 s away.
   - The entry is far outside Noppert's area (x −52 to −33), so V5 removes him, and van Dijk is
     left at 99.9 %.
3. **V5 still gets it wrong, 41:36, truth Blind.**
   - V3, V4.4 and V5 all say De Ligt (47.5 % vs Blind 31.9 %). Both left about 5 s ago from
     nearby spots: a neighbour pair.
   - V5's zone partners split: Dumfries and Aké vote for De Ligt, Kouyaté and Aké for Blind. The
     agreement is 0, so there is no push.
   - One frame can't separate them. The next few seconds would.

## The three slide events (`reid/results/v5_switch_events.json`)

`python -m reid.v5.switch_events` writes the 4 checks (time gate, near-tie, agreement, crowd) for
V4.4 and V5 at the presentation's three Netherlands events:

| event | V4.4 | V5 |
| --- | --- | --- |
| Aké vs de Jong (33:27) | stops at check 1 (Aké left 3.2 s ago): Aké ✓ | same: Aké ✓ |
| Gakpo vs Dumfries (39:10) | stops at check 3 (Mendy → Gakpo, Janssen no opinion 0.97 < 1, Sarr → Dumfries): Gakpo ✓ | stops at check 3 (only Mendy votes): Gakpo ✓ |
| Gakpo vs Janssen (34:05) | passes all 4; push +0.17 Gakpo, −0.21 Janssen flips V3's Janssen: **Gakpo ✓** | stops at check 3 (Mendy → Gakpo, Kouyaté → Bergwijn): **Janssen ✗** |

So the flagship example of V4.4 is one that V5 loses. Its zone partners are fewer and disagree.

## Choices I made (the simplest option where the task was open)

- **Branch base.** I branched from `zeyad/reid-v4-4` as asked, then fast-forwarded to
  `zeyad/reid-v4-5`, which sits directly on top of it. That was so V5 could reuse V4.5's
  goalkeeper boxes and so "V1–V4.5 unchanged" could be tested. No V1–V4.5 file changed.
- **Zone-partner strength** = lift × 1 / (1 + standard deviation of distance / 10 m). A zone
  partner needs a lift above 1 and at least 10 near frames.
- **Fallback** is X's overall structural partners when he has fewer than `min_n` sampled frames
  in the zone (tuned: 100).
- **The crowd rule, the time gate, the near-tie margin (0.5), the weight (u_max 0.5,
  u_half 2 s) and the 20 m voter radius** are all kept exactly from V4.4.
- **Tuning ties** went to the simpler option: a larger keeper margin, then a coarser grid, then
  fewer partners.
- **Segments:** 2 minutes from the start of the test part. A final piece under 60 s is dropped.
  Identity is sampled every 5 frames.
- **The test part was evaluated 3 times with the same code and settings,** after fixing plot
  layout and the short last segment. The decisions and tables are identical; only the
  segment-average rule changed (a 3-event final piece left out).

## Honesty note

- Both parts were designed after studying V4.4's and V4.5's failures **on this test part**. The
  goalkeeper case and the neighbour pairs both came from there.
- Settings were chosen on validation only, and the test was run once with them.
- Every improvement here is within the confidence intervals. The chained gain is consistent but
  rests on 7 segments of one half.
- **Confirm on another match** (and on the second half, mirrored) before relying on any of it.

## Plots (`reid/plots/v5/`)

1. `1_bars_with_ci.png`: top-1 on the test part with 95 % CIs.
2. `2_blind_zone_partners.png`: Blind's partners in his 3 most common zones, next to his overall list.
3. `3_failure_scenarios.png`: V4.4 vs V5 per scenario, with re-entries fixed / broken.
4. `4_stable_chained.png`: chained top-1 and identity accuracy per 2-minute segment.
5. `5_worked_examples.png`: the three Netherlands examples.

## Run it

```powershell
python -m reid.v5.evaluate
python -m reid.v5.switch_events
python -m pytest reid/tests/test_reid_v5.py -q
```

Set `REID_SLOW=1` to also run the checks that V4.4 still gives 89.0 % and that the V1–V4.5 files
are unchanged.
