# A wrong-name detector: can the system notice that a player has the wrong name?

Match 3812 (Senegal vs Netherlands), first half, one fixed TV camera. The half is split by time:
- the first 60 % is used to **learn** how each player usually plays;
- 60–70 % is used to **tune** the settings;
- the last 30 % (14.3 minutes) is used to **test**.

The detector sees only the players inside the camera picture, and at any moment it uses only what
has happened up to that moment. Everything was tuned on the 60–70 % part. The test part was then
run once with those settings.

Numbers: `reid/results/detector_summary.json` and `detector_evidence.json`.
Plots: `reid/plots/detector/`.

## 1. In one minute

- **A wrong name for a player from another area of the pitch is caught often.** With the best
  method (D3), a player shown with the name of a teammate who is not on screen:
  - **57 %** of these errors are flagged within 10 s, and 48 % also get the right name back
    (random teammate);
  - **23 %** are flagged within 10 s when the wrong name belongs to a teammate who was last seen
    within 10 m.
  - This costs **0.56 false alarms a minute** for the whole screen, about one every 2 minutes.
    83 % of D3's flags in those random-teammate tests were real errors.
- **Two nearby teammates swapping names is almost never caught.** Less than 1 % within 10 s.
  Two players close together usually play the same part of the pitch, so nothing in a few seconds
  of positions tells them apart.
- **Most errors leave the screen before anyone could catch them.** A player stays in the TV picture
  a median of only **6 seconds**. In 68–99 % of trials (depending on the error), a wrong-named
  player had already left before he was caught.
  - When the players stayed on screen at least 10 s, D3 flagged **46 %** of nearby wrong
    off-screen names (B nearby) and **78 %** of random ones (B random), but still under 1 % of
    nearby swaps.
- **Best clue:** a player's **role over time** (E2): where he stays relative to his team. Used
  alone it even did a bit better on the test than the tuned mix (28 % vs 23 % for nearby wrong
  off-screen names). The **goalkeeper filter** (E7) catches any keeper's name in the wrong place.

## 2. What we test

![What we test](plots/detector/0_what_we_test.png)

1. **All names are correct.** Every player in the picture has his real name. There is no naming
   step at all: a player who comes back into the picture simply gets his real name again.
2. **We put ONE wrong name in** (the "injected error"). Two kinds:
   - **A:** swap two teammates' names (e.g. Aké ↔ van Dijk);
   - **B:** give a player the name of a teammate who is not in the picture (e.g. Blind shown as
     "Bergwijn").

   Each kind is tested with a **nearby** pair (within 10 m; for B, the off-screen player's last
   seen position) and a **random** pair.
3. **Every second, the detector looks at every player** and asks: "does his name fit what he has
   done in the last L seconds?" It never changes a name; it only **flags** ("this name looks
   wrong") and **proposes** a name.
4. **We measure:**
   - **detected** = the wrong-named player(s) are flagged;
   - **corrected** = the proposed name is also right (for a swap, both players);
   - both must hold for **2 checks in a row**;
   - **false alarm** = a flag on a player whose name is correct, counted on the same match minutes
     with no error;
   - **left the picture** = an affected player left the camera before being caught. This is
     counted separately, not as a miss.

**Trials:** a new trial every 5 s of the test part, with 5 random choices of the pair (seeds), each
lasting up to 60 s. Every trial starts from correct names and is independent of the others. That
gives 170 starting moments and 470–790 trials per error kind.

## 3. The methods

| method | what it does | when it should help |
| --- | --- | --- |
| **D1 "Does his name fit?"** | Scores every team name for this player with the clues of the last L s. Flags him if another name beats his own by more than a margin; proposes the best name. | One player with a clearly wrong name. |
| **D2 "Swap check"** | For every pair of teammates on screen: is "swap their names" better than "keep them" by more than a margin? If so, flags both and proposes the swap. | Built for swaps (type A). |
| **D3 "Whole team together"** | Re-assigns all on-screen names of a team at once (the Hungarian method: the best one-to-one matching), allowing off-screen names. Each player's current name gets a bonus equal to the margin. Flags every player whose name would change. | Several players at once; wrong off-screen names (type B). |
| **D4 "Be patient"** | D3, but flags only when D3 has said the same thing for N checks in a row. | Fewer false alarms. |

**Tuned settings** (validation part only; the most catches with ≤ 1 false alarm a minute):

| method | window L | margin | N |
| --- | ---: | ---: | ---: |
| D1 | 10 s | 32 | – |
| D2 | 10 s | 64 | – |
| **D3** | 5 s | 32 | – |
| D4 | 5 s | 32 | 2 |

**D3 was the best on validation**, and also on the test part.

## 4. The clues

All clues are learned from the first 60 % of the half. "Centred" means that only the difference
between names counts.

| clue | what it asks | Netherlands example | weight (tuned) |
| --- | --- | --- | ---: |
| **E2 role over time** | Does he stay where that name usually plays, relative to his team? | A player who stays wide on the left is Blind, not Bergwijn up front. | 1 |
| E3 structural partners | Are that name's usual partners around him? | Dumfries usually has Sarr (his direct opponent) nearby. | 0 |
| E4 departure memory | Is he near the players that name was near when last seen? | Gakpo left near Mendy; is Mendy next to him now? | 0 |
| **E6 empty slot** | Is he filling the hole in the team shape where that name should be? | The left-back spot is empty and he stands in it: Blind. | 2 |
| **E7 goalkeeper filter** | A keeper's name more than 10 m outside his usual area is impossible. | "Noppert" on a player at the halfway line. | on |
| E8 movement fingerprint | Does he move like that name (speed, sprints, accelerations, sideways)? | Dumfries vs de Jong (almost the same on camera). | 0 |
| E9 zone partners | Are that name's partners in this zone within 8 m of him? | van Dijk's partners near his own box. | 0 |
| E1 exit point, E5 left together | *Not used here*: they only work when a player comes back into the picture. | – | – |

Weights were tried only at 0, 1 or 2, and on a tie the setting with fewer clues won. On validation
the detector kept E2, E6 (double) and E7.

## 5. Main results (test part, run once)

Each cell: % detected, or detected and corrected, within 2 / 5 / 10 / 30 s. The 95 % interval of
the 10 s value is in brackets (bootstrap over trials).
- **Median** = median time to detect, among detected errors.
- **Left** = % of trials where a wrong-named player left the picture first.
- **False alarms** are per minute for the whole screen (all names true).
- **Precision** = share of flags that were real errors.

**A nearby (two teammates within 10 m swapped)**

| method | n | detected 2 / 5 / 10 / 30 s | corrected 2 / 5 / 10 / 30 s | median | left | false alarms / min | precision |
| --- | ---: | --- | --- | ---: | ---: | --- | ---: |
| D1 | 680 | 0.0 / 0.3 / 0.4 (0.0–1.0) / 0.7 | 0.0 / 0.0 / 0.0 (0.0–0.0) / 0.0 | 8 s | 99.1 % | 1.40 (0.64–2.29) | 2.9 % |
| D2 | 680 | 0.0 / 0.3 / 0.6 (0.1–1.2) / 0.7 | 0.0 / 0.3 / 0.4 (0.0–1.0) / 0.6 | 7 s | 99.1 % | 0.56 (0.00–1.29) | 5.4 % |
| **D3** | 680 | 0.0 / 0.3 / 0.4 (0.0–1.0) / 0.6 | 0.0 / 0.3 / 0.3 (0.0–0.7) / 0.6 | 6 s | 99.3 % | 0.56 (0.14–1.07) | 6.9 % |
| D4 | 680 | 0.0 / 0.0 / 0.0 (0.0–0.0) / 0.1 | 0.0 / 0.0 / 0.0 (0.0–0.0) / 0.1 | 15 s | 99.7 % | 0.49 (0.00–1.29) | 2.5 % |

**A random (two random teammates swapped)**

| method | n | detected 2 / 5 / 10 / 30 s | corrected 2 / 5 / 10 / 30 s | median | left | precision |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| D1 | 760 | 7.6 / 8.3 / 9.7 (7.8–11.7) / 10.0 | 3.9 / 4.2 / 5.7 (4.1–7.4) / 6.2 | 2 s | 89.6 % | 37.1 % |
| D2 | 760 | 11.3 / 12.6 / 13.7 (11.3–16.1) / 13.9 | 11.3 / 12.6 / 13.6 (11.2–15.9) / 13.8 | 2 s | 85.7 % | 50.2 % |
| **D3** | 760 | 8.9 / 9.7 / 10.4 (8.3–12.5) / 10.7 | 6.4 / 7.1 / 7.9 (6.1–9.7) / 8.0 | 2 s | 88.9 % | 61.4 % |
| D4 | 760 | 0.0 / 8.2 / 8.9 (7.0–10.9) / 9.1 | 0.0 / 5.9 / 6.6 (4.9–8.3) / 6.7 | 3 s | 90.5 % | 64.5 % |

**B nearby (a teammate last seen within 10 m, now off screen, gives his name)**

| method | n | detected 2 / 5 / 10 / 30 s | corrected 2 / 5 / 10 / 30 s | median | left | precision |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| D1 | 470 | 0.2 / 0.6 / 1.7 (0.6–3.0) / 2.1 | 0.2 / 0.6 / 1.5 (0.4–2.8) / 1.7 | 8 s | 97.2 % | 7.2 % |
| D2 | 470 | 0.0 / 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 / 0.0 | – | 99.4 % | 0.0 % |
| **D3** | 470 | 7.0 / 16.6 / **23.0** (19.1–26.8) / 31.3 | 6.8 / 14.7 / **20.6** (17.0–24.3) / 29.1 | 5 s | 67.9 % | 55.9 % |
| D4 | 470 | 0.0 / 11.9 / 19.1 (15.7–22.6) / 26.4 | 0.0 / 10.6 / 17.7 (14.3–21.1) / 25.1 | 6 s | 73.0 % | 55.9 % |

**B random (any off-screen teammate's name)**

| method | n | detected 2 / 5 / 10 / 30 s | corrected 2 / 5 / 10 / 30 s | median | left | precision |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| D1 | 790 | 42.9 / 44.9 / 46.8 (43.3–50.3) / 49.2 | 23.0 / 25.9 / 28.9 (25.8–31.9) / 32.3 | 2 s | 49.4 % | 68.9 % |
| D2 | 790 | 1.4 / 1.8 / 2.2 (1.3–3.2) / 3.7 | 0.0 / 0.0 / 0.0 / 0.0 | 8.5 s | 93.5 % | 13.8 % |
| **D3** | 790 | 41.8 / 51.0 / **57.2** (53.8–60.4) / 63.0 | 33.7 / 42.8 / **48.2** (44.9–51.6) / 55.2 | 2 s | 36.5 % | 83.9 % |
| D4 | 790 | 0.0 / 39.4 / 47.3 (43.9–50.6) / 53.4 | 0.0 / 33.5 / 40.4 (37.1–43.8) / 48.0 | 3 s | 45.9 % | 85.6 % |

**False alarms** (the false-alarm column in the A-nearby table, for the whole test part):

| method | per minute (95 % interval) |
| --- | --- |
| D1 | 1.40 (0.64–2.29) |
| D2 | 0.56 (0.00–1.29) |
| D3 | 0.56 (0.14–1.07) |
| D4 | 0.49 (0.00–1.29) |

D1 went over the 1-a-minute target it met on validation (0.83 there).

**When the players stay on screen at least 10 s** (or are caught before). % detected within 10 s:

| method | A nearby | A random | B nearby | B random |
| --- | --- | --- | --- | --- |
| D1 | 0.9 % (n 330) | 23.2 % (319) | 3.6 % (220) | 65.6 % (564) |
| D2 | 1.2 % (330) | **30.9 %** (337) | 0.0 % (218) | 4.0 % (425) |
| **D3** | 0.9 % (330) | 24.6 % (321) | **45.8 %** (236) | **78.2 %** (578) |
| D4 | 0.0 % (328) | 21.8 % (312) | 38.3 % (235) | 71.8 % (521) |

**Why "left the picture" is so common:** a player stays in the TV picture a median of **6 s**
(mean 14.5 s), and only 3 % of stays last a minute. After the error, the wrong-named player stayed
a median of 4–9 s. The detector needs 2 checks in a row and a few seconds of movement, so for most
errors there is simply not enough time while the player is visible.

The **trade-off curve** (`2_tradeoff_catches_vs_false_alarms.png`) shows every margin on the test
part (a sweep shown for reading only, not used to choose anything). D3 is the best method at every
false-alarm level below about 10 a minute. Catching 50 % of errors within 10 s would cost about
20 false alarms a minute.

![Detected over time](plots/detector/1_detected_vs_time.png)

![Trade-off](plots/detector/2_tradeoff_catches_vs_false_alarms.png)

## 6. Where it fails (best method, D3)

% detected within 10 s (number of trials):

| | type A (swap) | type B (wrong off-screen name) |
| --- | --- | --- |
| **distance 0–5 m** | 0.0 % (164) | 15.9 % (107) |
| 5–10 m | 0.5 % (665) | 24.1 % (410) |
| 10–20 m | 2.5 % (276) | 31.0 % (145) |
| **> 20 m** | 21.5 % (335) | 66.7 % (598) |
| same role (e.g. two centre-backs) | 2.7 % (223) | 33.9 % (112) |
| same line (e.g. centre-back vs full-back) | 1.1 % (276) | 31.8 % (151) |
| different lines (e.g. defender vs winger) | 2.4 % (755) | 35.7 % (767) |
| **goalkeeper involved** | 29.6 % (186) | 87.0 % (230) |
| crowded (in the box or 4+ players within 15 m) | 5.9 % (1196) | 46.4 % (730) |
| open play | 4.5 % (244) | 41.7 % (530) |
| Netherlands | 6.1 % (741) | 44.5 % (705) |
| Senegal | 5.3 % (699) | 44.3 % (555) |

What these rows say:
- **Distance is what matters most.** The closer the two players, the more their recent movement
  looks alike. Within 5 m a swap is never caught. Beyond 20 m, 22 % of swaps and 67 % of wrong
  off-screen names are caught.
- **The role pair matters less than expected** once the goalkeeper is excluded. "Different lines"
  is not much easier than "same role", because in a few seconds a centre-back and a winger near
  each other still occupy the same small area.
- **Anything involving a goalkeeper is easy**: E7 makes a keeper's name in the wrong place
  impossible (87 % of B errors caught within 10 s).
- **Crowded vs open, and the two teams, make little difference.** Crowding does not make it
  harder; the distance between the two players does.

![By distance and role pair](plots/detector/3_detected_by_distance_and_role.png)

## 7. Which clue works best (inside D3, same settings)

- **Alone** = only that clue, with its tuned weight (1 if it was tuned to 0); for E7, only the
  filter.
- **Minus one** = the tuned mix without that clue. Clues with weight 0 are not in the mix, so
  "minus" changes nothing for them.

| clue | weight | alone: A nearby ≤ 10 s | alone: B nearby ≤ 10 s | alone: false alarms / min | minus one: B nearby ≤ 10 s | minus one: false alarms / min |
| --- | ---: | --- | --- | --- | --- | --- |
| (the tuned mix) | | | | | 23.0 (19.1–26.8) | 0.56 |
| **E2 role over time** | 1 | 0.0 | **28.3** (24.3–32.3) | **0.00** | 21.7 (17.9–25.3) | 0.63 |
| E3 structural partners | 0 | 0.0 | 20.4 (16.8–23.8) | 0.00 | – | – |
| E4 departure memory | 0 | 0.0 | 22.8 (18.9–26.4) | 0.00 | – | – |
| E6 empty slot | 2 | 0.0 | 21.7 (17.9–25.3) | 0.49 | **28.3** (24.3–32.3) | **0.14** |
| E7 goalkeeper filter | on | 0.0 | 0.0 | 0.14 | 23.0 (19.1–26.8) | 0.42 |
| E8 movement fingerprint | 0 | 0.0 | 24.5 (20.6–28.3) | 0.63 | – | – |
| E9 zone partners | 0 | 0.0 | 20.9 (17.4–24.5) | 0.56 | – | – |

A nearby is 0–0.4 % for every row, so it is left out of the "minus one" columns. Plot:
`4_what_each_clue_adds.png`.

One sentence per clue:
- **E2 role over time** is the best single clue. Alone it catches more nearby wrong names (28 %)
  than the tuned mix, with no false alarms on the test part.
- **E6 empty slot** was chosen on validation (weight 2) but **hurt on the test part**. Without it,
  D3 catches more (28.3 % vs 23.0 %) and raises fewer false alarms (0.14 vs 0.56 a minute). Its
  hint is often wrong when the team shape is stretched.
- **E7 goalkeeper filter** catches nothing alone in these nearby tests (keepers are rarely
  nearby), but it is the reason errors with a goalkeeper involved are caught most often (87 % of type B,
  30 % of type A). Removing it lowers the false alarms only a little (0.56 to 0.42 a minute).
- **E3, E4, E8, E9** each catch about 20–25 % of nearby wrong names alone. That is less than E2,
  and E8 and E9 cost false alarms. They were rightly left out.
- **Nothing catches a nearby swap.** No clue alone reached even 1 %.

## 8. Worked examples (Netherlands, test part)

![Worked examples](plots/detector/5_worked_examples.png)

Clue values = weighted evidence for the real name minus the shown name (positive = points to the
truth).

1. **Aké and van Dijk swapped (33:42):** not caught; the players left the picture first.
   - The clues **disagreed**. For the player shown as "Aké" (really van Dijk), role over time
     pointed to the truth (E2 +4.7) but the empty slot pointed the other way (E6 −5.4).
   - For the player shown as "van Dijk" (really Aké) it was the reverse (E6 +8.3, E2 −2.3).
   - *Coach's view: two centre-backs side by side look the same from the stand too.*
2. **Blind shown as "Bergwijn" (34:24):** **detected after 6 s**, and the right name was proposed
   after 10 s.
   - Role over time did it (E2 +5.5): he kept defending on the left, far from where Bergwijn
     plays. At first D3 proposed Aké; four seconds later it proposed Blind.
   - *Coach's view: a winger's name on a player who keeps defending is soon visibly wrong.*
3. **De Ligt and van Dijk swapped (34:04), a nearby swap it missed:** both were on screen for more
   than 10 s and **both clues pointed the right way**:
   - De Ligt: E6 +12.3, E2 +2.6;
   - van Dijk: E6 +3.8, E2 +1.7.

   But D3's margin (32 for each player whose name would change) needed a much bigger difference.
   The players then left the picture. *Coach's view: you would suspect it, but not be sure enough
   to call it.*

## 9. Limits and honesty

- **One half of one match, one camera.** All numbers come from 14.3 minutes of test play. They
  must be confirmed on another match and on the second half.
- **What was tuned where:** the clue weights (with D1) and each method's window, margin and N were
  tuned on the validation part (60–70 % of the half), choosing the most catches with ≤ 1 false
  alarm a minute. The test part (70–100 %) was run once with those settings for every number in
  sections 5–7. The margin sweep on the test part is shown only as a trade-off curve.
- **The run was done twice with the same code and settings.** The first run crashed while drawing
  the worked examples, before any result was written. The second run gave the same tuning (the
  same chosen settings) and wrote the results.
  - Later, only the plots were redrawn (layout fixes) from the saved results.
  - The search for the "missed" example was widened, and the three example trials were run again
    for the drawing.
  - No reported number changed.
- **The tuning partly overfitted.** On validation, E6 earned weight 2; on the test part it hurts,
  and E2 alone would have been better. Validation has only about 4 minutes of play.
- **Simplification:** the clues of the other players are computed with the true names, not with
  the injected wrong name. In a real system a wrong name would also slightly change his
  neighbours' clues.
- "Nearby" for type B uses the off-screen player's last seen position.

## 10. For the paper

- **Main table:** D3's row from section 5 for the four error kinds (detected and corrected within
  10 s, false alarms per minute, precision), with the "stayed 10 s" line from the same section.
- **Plot 1:** `1_detected_vs_time.png` (detected against time, A nearby / B nearby, one line per
  method).
- **Plot 2:** `2_tradeoff_catches_vs_false_alarms.png` (catches against false alarms per minute,
  one line per method, the chosen setting marked).
- **One-sentence result:**
  - a few seconds of positions can tell a player's name apart from a teammate who plays elsewhere
    (B random: 57 % within 10 s at 0.56 false alarms a minute);
  - it cannot tell apart two teammates standing next to each other (A nearby: < 1 %);
  - on a TV camera most players leave the picture within seconds, so most errors are never
    checked for long.

## Run it

```powershell
python -m reid.detector.evaluate
```

```powershell
python -m pytest reid/tests/test_reid_detector.py -q
```
