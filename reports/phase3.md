# Phase 3: chained mode

Results of Phase 3 (the system runs a whole match on its own earlier answers). Phase 2 is in reports/phase2.md.

## Phase 3, Stage 13: the final AI only model in chained mode (own labels only)

**In short.**

* Run on its own answers for a whole match, with **no true identity anywhere in its inputs**, the final AI only model names **11.8%** of re-entries correctly (plain chained), against 92.76% when each decision is judged with the true history. With Stage 7 team re-anchoring: **21.3%** (IDF1 59.8% vs 28.2%).
* The Phase 1 AI only model under the same own-label rules: 10.0% (plain). Final vs Phase 1, plain: +1.81 points (whole-match 95% CI +0.79 to +2.82; clear).
* Re-anchoring vs plain: +9.50 points (whole-match 95% CI +5.64 to +13.57; clear).
* Report-only check: computing the inputs from TRUE identities (as Phase 1's chained code and the stored Phase 2 inputs would) gives 40.9% plain and 44.8% with re-anchoring, i.e. +29.07 and +23.54 points of inflation. Not used.
* Team re-anchoring fixes slightly more names than it breaks over whole matches, but in the wrong-name harness it changes correct names often when nothing is wrong (see the last section).

### What the system gets

* **Only in-view rows**, with team, position and the app's display number. True identities, tracked-person links across separate times on screen, and substitution information never reach the system; the truth sits in a separate scoring table joined after each replay.
* **Free labels only for players on screen at the first-half kick-off frame.** A starter's later first entry, every player at the second-half start, substitutes and re-entries are all predicted. *Phase 1 also gave a starter's first entry for free* (shown below next to R1 and R2).
* **Candidates** for an entry: the team's 11 numbers minus the labels on that team's players in view one frame earlier (same half). No departure rule for substitutes.
* **Every input** (Phase 1 inputs, team shape, recent role, re-anchoring) is computed from the labels the system has given.

| Match | Free labels (own-label run) | Phase 1 free labels | Continuations | Substitutes' first entries | Starters' later first entries | Second-half restarts |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3812 Senegal vs Netherlands | 17 | 22 | 0 | 8 | 5 | 22 |
| 3813 England vs Iran | 10 | 22 | 0 | 11 | 12 | 19 |
| 3814 Qatar vs Ecuador | 17 | 22 | 0 | 6 | 5 | 22 |
| 3815 United States vs Wales | 15 | 22 | 0 | 9 | 7 | 21 |
| 3833 Poland vs Saudi Arabia | 20 | 22 | 0 | 7 | 2 | 21 |
| 3835 Argentina vs Mexico | 15 | 22 | 0 | 9 | 7 | 22 |
| 3836 Japan vs Costa Rica | 17 | 22 | 0 | 9 | 5 | 18 |
| 3839 Spain vs Germany | 15 | 22 | 0 | 9 | 7 | 22 |
| 3848 Australia vs Denmark | 19 | 22 | 0 | 9 | 3 | 20 |
| 3849 Tunisia vs France | 17 | 22 | 0 | 8 | 5 | 22 |
| 3852 Croatia vs Belgium | 16 | 22 | 0 | 8 | 6 | 21 |
| 3853 Canada vs Morocco | 17 | 22 | 0 | 10 | 5 | 22 |

The app's kick-off numbers equal the true IDs in 12 of 12 matches.

### Checks (before any result was read)

**Equivalence.** With an oracle that always answers the truth, every input of every re-entry was recomputed from the system's labels and compared with the stored true-history inputs. Every difference must have a known reason; anything else is a failure.

| Match | Pairs | Identical | Group with a starter's first entry | After the first entry the oracle could not name | Recent role after a substitution / half-time window | Unexplained |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3812 | 23,039 | 19,836 | 8 | 1,846 | 1,349 | **0** |
| 3813 | 22,507 | 16,551 | 3 | 5,150 | 803 | **0** |
| 3814 | 22,794 | 19,789 | 0 | 3,005 | 0 | **0** |
| 3815 | 26,612 | 24,103 | 0 | 754 | 1,755 | **0** |
| 3833 | 21,315 | 19,462 | 0 | 1,109 | 744 | **0** |
| 3835 | 23,975 | 18,771 | 0 | 4,663 | 541 | **0** |
| 3836 | 27,311 | 19,552 | 0 | 7,285 | 474 | **0** |
| 3839 | 20,719 | 16,898 | 0 | 3,149 | 672 | **0** |
| 3848 | 26,289 | 20,600 | 0 | 5,326 | 363 | **0** |
| 3849 | 24,091 | 17,375 | 0 | 6,445 | 271 | **0** |
| 3852 | 27,271 | 24,576 | 0 | 0 | 2,695 | **0** |
| 3853 | 27,689 | 20,263 | 7 | 7,419 | 0 | **0** |

Entries where even the oracle could not answer (the true number was not a candidate): 30 substitutes' first entries, 23 re-entries.

Why (each one checked; the truth is read after the replay):

| Cause | Substitutes' first entries | Re-entries | Other kinds | Total |
| :--- | ---: | ---: | ---: | ---: |
| substitution overlap: number held correctly by the replaced player | 23 | 0 | 0 | 23 |
| number held by a wrongly labelled player | 2 | 23 | 0 | 25 |
| empty list | 5 | 0 | 0 | 5 |

With the oracle every label it gives is right, so a wrongly labelled player here is one the oracle itself could not name earlier: a substitute who came on while the replaced player still held his number. All of these cases go back to substitutions, which the system is not told about.

**Leak tests** (first 15 minutes of 3812, fold-0 model): in a chained replay, the true identity of every row was shuffled; the tracked-person link was replaced by a fresh random ID for every time on screen; the internal keys were shuffled. Every input, decision and label timeline must be identical:

| Shuffle | Plain: identical | Re-anchoring: identical |
| :--- | :--- | :--- |
| identities shuffled | yes (757 decisions) | yes (757 decisions) |
| person links shuffled | yes (757 decisions) | yes (757 decisions) |
| display keys shuffled | yes (757 decisions) | yes (757 decisions) |

The same shuffle changes the inputs of the true-identity version (R2): yes (the test can catch a leak).

### Results (12 development matches, 5 folds; seed 42 unless stated)

| Variant | Free labels / match | Chained top-1 % | Top-3 % | Truth among candidates % | IDF1 % | Frame accuracy % | ID switches / match (right->wrong / wrong->right / wrong->wrong) | First swap, median minute | Error episodes / match, % recovered | Time to recover, mean / median s | Wrong relabels / min | Fixing relabels / min |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | :--- | :--- | ---: | ---: |
| Final AI only model, plain chained | 16.2 | **11.8** | 29.8 | 49.2 | 28.2 | 11.7 | 924 (108 / 93 / 724) | 0.01 | 113, 82.3% | 825 / 415 | 0.00 | 0.00 |
| Final AI only model, team re-anchoring | 16.2 | **21.3** | 40.6 | 55.1 | 59.8 | 21.7 | 3432 (536 / 522 / 2374) | 0.01 | 541, 96.6% | 157 / 48 | 3.71 | 4.07 |
| R1: Phase 1 AI only model, plain chained | 16.2 | **10.0** | 27.3 | 47.5 | 22.7 | 9.5 | 1156 (121 / 105 / 930) | 0.01 | 126, 83.4% | 863 / 514 | 0.00 | 0.00 |
| R2 (report only): final model with TRUE-identity inputs, plain | 22.0 | **40.9** | 57.7 | 64.6 | 40.4 | 39.6 | 920 (241 / 227 / 452) | 0.21 | 241, 94.0% | 312 / 188 | 0.00 | 0.00 |
| R2 (report only): final model with TRUE-identity inputs, re-anchoring | 22.0 | **44.8** | 60.8 | 67.5 | 58.9 | 42.6 | 3735 (858 / 843 / 2034) | 0.21 | 858, 98.3% | 82 / 37 | 6.07 | 6.01 |

Seeds (final model): plain top-1 11.8 / 12.7 / 12.5; re-anchoring 21.3 / 21.9 / 21.7 (seeds 42 / 43 / 44).
True history (each decision judged on its own, same fold models): 92.76% / 92.81% / 92.83% (seeds 42 / 43 / 44; Stage 10: 92.81%).
Phase 1 for reference (3 matches, leave-one-match-out, Phase 1 rules incl. free first entries and substitution departures): AI only plain 11.2%, with re-anchoring 31.0%.

**Other predicted entries (seed 42), top-1 %:**

| Variant | Substitutes' first entries | Starters' later first entries | Second-half restarts |
| :--- | :--- | :--- | :--- |
| Final AI only model, plain chained | 6.8 (n=103) | 10.1 (n=69) | 8.7 (n=252) |
| Final AI only model, team re-anchoring | 12.6 (n=103) | 11.6 (n=69) | 13.5 (n=252) |
| R1: Phase 1 AI only model, plain chained | 5.8 (n=103) | 8.7 (n=69) | 7.5 (n=252) |
| R2 (report only): final model with TRUE-identity inputs, plain | 27.2 (n=103) | - (n=0) | 22.2 (n=72) |
| R2 (report only): final model with TRUE-identity inputs, re-anchoring | 33.0 (n=103) | - (n=0) | 22.2 (n=72) |

(R2 runs in Phase 1's replay, where a starter's first entry is free, so it has no first entries to predict; its second-half restarts follow Phase 1's entry rules, hence the different n.)

**Empty candidate lists.** Rule fixed before any result: when all of a team's 11 numbers are already on that team's players in view, the entering player gets no label ("unknown") for that time on screen; it counts as wrong in top-1 and its rows as unlabelled in IDF1. Count per match (seed 42):

| Variant | 3812 | 3813 | 3814 | 3815 | 3833 | 3835 | 3836 | 3839 | 3848 | 3849 | 3852 | 3853 | Total |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Final AI only model, plain chained | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 2 | 5 |
| Final AI only model, team re-anchoring | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 2 | 5 |
| R1: Phase 1 AI only model, plain chained | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 2 | 5 |
| R2 (report only): final model with TRUE-identity inputs, plain | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| R2 (report only): final model with TRUE-identity inputs, re-anchoring | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

| Variant | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Causes | Entry kinds |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| Final AI only model, plain chained | 1 | 3 | 0 | 0 | 1 | earlier wrong labels: 5 | sub_first: 5 |
| Final AI only model, team re-anchoring | 1 | 3 | 0 | 0 | 1 | earlier wrong labels: 5 | sub_first: 5 |
| R1: Phase 1 AI only model, plain chained | 1 | 3 | 0 | 0 | 1 | earlier wrong labels: 5 | sub_first: 5 |
| R2 (report only): final model with TRUE-identity inputs, plain | 0 | 0 | 0 | 0 | 0 | - | - |
| R2 (report only): final model with TRUE-identity inputs, re-anchoring | 0 | 0 | 0 | 0 | 0 | - | - |

**Diagnosis with the own-label oracle** (always answers the truth when it is a candidate; all 12 matches): 5 empty lists.

| Match | Empty lists | Substitute on, replaced player still on screen | Earlier wrong labels | Other |
| :--- | ---: | ---: | ---: | ---: |
| 3812 | 0 | 0 | 0 | 0 |
| 3813 | 0 | 0 | 0 | 0 |
| 3814 | 0 | 0 | 0 | 0 |
| 3815 | 0 | 0 | 0 | 0 |
| 3833 | 1 | 1 | 0 | 0 |
| 3835 | 1 | 1 | 0 | 0 |
| 3836 | 1 | 0 | 1 | 0 |
| 3839 | 0 | 0 | 0 | 0 |
| 3848 | 0 | 0 | 0 | 0 |
| 3849 | 0 | 0 | 0 | 0 |
| 3852 | 0 | 0 | 0 | 0 |
| 3853 | 2 | 1 | 1 | 0 |

Causes: *earlier wrong labels* = a player of that team in view one frame earlier carried a wrong label; *substitute on, replaced player still on screen* = all those labels were right and the entering player's true number was one of them (a substitute coming on while the man he replaces is still tracked; with no substitution information nothing can tell the system). The cause is read from the truth after the replay, for the report only.

**An empty list is itself a sign that a name on screen is wrong** (or that a substitute has come on): the system knows at that moment that its labels cannot all be right. Stage 16 (undoable swaps) is to use it as a trigger.

**Comparisons (family 13; primary = paired bootstrap over whole matches, Holm over 2 on its p-values; 5-minute blocks secondary; McNemar reported only):**

| Comparison | Re-entries | Base % | New % | Difference | Whole-match 95% CI | p (match) | Holm | 5-minute-block 95% CI | Fixed / broken | McNemar p | Seeds 42 / 43 / 44 | Clear? |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | :--- | :--- | ---: | :--- | :--- |
| Team re-anchoring vs plain (final model) | 57,051 | 11.8 | 21.3 | +9.50 | +5.64 to +13.57 | < 0.0001 | 0.0002 | +8.55 to +10.41 | 9,951 / 4,532 | < 0.0001 | +9.50 / +9.20 / +9.13 | yes |
| Final model vs Phase 1 model (both plain) | 57,051 | 10.0 | 11.8 | +1.81 | +0.79 to +2.82 | 0.0006 | 0.0006 | +0.85 to +2.80 | 5,524 / 4,492 | < 0.0001 | +1.81 / +2.68 / +2.56 | yes |

Re-anchoring by the Phase 3 decision rule (information only; Stage 13 keeps nothing): CI above 0: yes; IDF1 not worse in all seeds: yes; same sign in 3 seeds: yes.

**Report-only: how much true-identity inputs would inflate the number** (same final model, seed 42; R2 = Phase 1's replay with the Phase 2 inputs computed from true identities, free first entries and the substitution departure rule):

| Setting | Re-entries in both | Own labels % | True-identity inputs % | Inflation | Whole-match 95% CI |
| :--- | ---: | ---: | ---: | ---: | :--- |
| plain | 57,051 | 11.8 | 40.9 | +29.07 | +26.34 to +32.27 |
| anchored | 57,051 | 21.3 | 44.8 | +23.54 | +18.46 to +29.58 |

**Chained top-1 by time out of view and by group (seed 42), % (n):**

| Variant | <1 s | 1-5 s | 5-30 s | 30 s+ | Alone | 2 together | 3+ together |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Final AI only model, plain chained | 12.0 (7,305) | 12.2 (22,116) | 11.4 (22,869) | 11.7 (4,761) | 11.7 (49,866) | 13.2 (4,047) | 11.2 (3,138) |
| Final AI only model, team re-anchoring | 21.5 (7,305) | 21.2 (22,116) | 21.9 (22,869) | 18.8 (4,761) | 21.4 (49,866) | 21.3 (4,047) | 19.3 (3,138) |
| R1: Phase 1 AI only model, plain chained | 9.9 (7,305) | 10.3 (22,116) | 10.1 (22,869) | 8.4 (4,761) | 10.0 (49,866) | 10.2 (4,047) | 9.7 (3,138) |

**Chained top-1 by minute of the match (seed 42), %:**

| Variant | 0-15 | 15-30 | 30-45 | 45-60 | 60-75 | 75-90 | 90+ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Final AI only model, plain chained | 22.5 | 13.7 | 11.0 | 7.3 | 9.9 | 8.4 | 9.0 |
| Final AI only model, team re-anchoring | 26.5 | 22.1 | 21.2 | 21.0 | 21.1 | 18.1 | 18.1 |
| R1: Phase 1 AI only model, plain chained | 14.2 | 10.0 | 10.0 | 10.4 | 8.3 | 8.6 | 7.5 |

**Per match (seed 42): chained top-1 % / IDF1 % / first swap (minute):**

| Match | Fold | Plain | Re-anchoring | R1 Phase 1 model | R2 true-identity, plain | R2 true-identity, re-anchoring |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| 3812 Senegal vs Netherlands | 0 | 10.2 / 27.6 / 0.00 | 10.5 / 58.3 / 0.00 | 11.2 / 22.6 / 0.00 | 44.6 / 43.8 / 0.72 | 30.9 / 60.0 / 0.72 |
| 3813 England vs Iran | 1 | 9.2 / 27.9 / 0.03 | 14.4 / 56.9 / 0.03 | 9.4 / 23.7 / 0.03 | 36.5 / 35.5 / 0.21 | 35.7 / 52.9 / 0.21 |
| 3814 Qatar vs Ecuador | 2 | 13.4 / 28.1 / 0.00 | 19.8 / 68.1 / 0.00 | 9.6 / 20.9 / 0.00 | 45.6 / 43.7 / 0.18 | 59.6 / 67.1 / 0.18 |
| 3815 United States vs Wales | 3 | 10.0 / 25.1 / 0.01 | 20.4 / 71.7 / 0.01 | 8.4 / 25.1 / 0.01 | 49.5 / 47.9 / 1.21 | 63.4 / 72.2 / 1.21 |
| 3833 Poland vs Saudi Arabia | 4 | 14.1 / 28.5 / 0.02 | 29.6 / 55.9 / 0.02 | 10.4 / 21.7 / 0.02 | 39.6 / 39.0 / 0.10 | 44.2 / 59.2 / 0.10 |
| 3835 Argentina vs Mexico | 0 | 12.4 / 24.1 / 0.01 | 17.8 / 53.2 / 0.01 | 10.4 / 20.4 / 0.01 | 36.6 / 37.3 / 0.37 | 39.1 / 45.7 / 0.37 |
| 3836 Japan vs Costa Rica | 1 | 10.2 / 27.3 / 0.00 | 8.6 / 48.9 / 0.00 | 7.0 / 20.4 / 0.00 | 37.4 / 38.2 / 0.13 | 22.0 / 50.2 / 0.13 |
| 3839 Spain vs Germany | 2 | 10.2 / 35.9 / 0.00 | 32.1 / 67.3 / 0.00 | 9.1 / 30.9 / 0.00 | 48.8 / 48.6 / 0.11 | 62.2 / 67.2 / 0.11 |
| 3848 Australia vs Denmark | 3 | 12.2 / 29.2 / 0.10 | 33.5 / 59.9 / 0.10 | 11.8 / 20.9 / 0.10 | 38.6 / 38.0 / 0.60 | 59.7 / 59.6 / 0.60 |
| 3849 Tunisia vs France | 4 | 14.0 / 26.5 / 0.03 | 24.4 / 68.3 / 0.03 | 9.8 / 21.3 / 0.03 | 40.1 / 37.0 / 0.22 | 52.6 / 63.7 / 0.22 |
| 3852 Croatia vs Belgium | 0 | 10.5 / 27.8 / 0.01 | 18.2 / 53.4 / 0.01 | 11.1 / 20.6 / 0.01 | 37.0 / 36.6 / 0.46 | 33.3 / 53.5 / 0.46 |
| 3853 Canada vs Morocco | 1 | 15.5 / 30.9 / 0.03 | 28.2 / 55.3 / 0.03 | 11.7 / 23.7 / 0.03 | 38.2 / 39.9 / 0.20 | 40.5 / 55.7 / 0.20 |

**Re-anchoring margin, chosen per outer fold** (nested: the other 4 folds, each replayed with a model trained on the remaining 3, seed 42; chained top-1 % of those replays per margin):

| Fold | off | 200 m^2 | 100 m^2 | 50 m^2 | 25 m^2 | Chosen |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 0 | 12.46 | 22.91 | 23.69 | 25.68 | 25.44 | 50 |
| 1 | 13.57 | 20.23 | 25.79 | 23.94 | 26.15 | 25 |
| 2 | 11.22 | 20.99 | 23.36 | 21.37 | 21.31 | 100 |
| 3 | 11.98 | 22.28 | 26.48 | 22.56 | 22.37 | 100 |
| 4 | 11.63 | 23.25 | 25.30 | 22.59 | 23.01 | 100 |

### Wrong-name harness (Zeyad's protocol)

**Setting.** Match 3812, Senegal vs Netherlands, first half, from 70% of the half's play time to its end (14.3 minutes of play); 160 trial starts (one every 5 s), 5 seeds each. System: the fold-0 final AI only model (seed 42) with the fold-0 re-anchoring margin (50 m^2), or plain chained. **Zeyad's D3 learned how each player plays from the first 60% of the same half of match 3812 (and was tuned on 60-70%); our models never saw match 3812** (fold 0 is its test fold). Trials start from correct names (the test's starting condition); after the injection everything is the system's own labels.

**% of wrong names detected within 10 seconds** (as Zeyad's table; plain = first change, [Z] = the change stays at least 3 s):

| System | A: nearby swap | A: random swap | B: nearby wrong name | B: random wrong name | False alarms / min |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Plain chained (only re-entries can repair) | 0.0 | 0.0 | 0.0 | 0.0 | 0.00 |
| Plain chained (only re-entries can repair) [Z] | 0.0 | 0.0 | 0.0 | 0.0 | 0.00 |
| Stage 7 team re-anchoring | 77.7 | 85.2 | 36.6 | 64.9 | 12.74 |
| Stage 7 team re-anchoring [Z] | 68.8 | 76.6 | 30.0 | 52.3 | 10.71 |
| Zeyad's D3 (his PDF; different training, see above) | 0.4 | 10.4 | 23.0 | 57.2 | 0.56 |

**Detection and correction within 2 / 5 / 10 / 30 s (%)**, plain and [Z]; trials per kind; % where an affected player left the camera before being caught:

| System | Kind | Trials | Detected 2/5/10/30 | Detected [Z] | Corrected 2/5/10/30 | Corrected [Z] | Left before caught | Detected in 10 s if on screen 10 s+ (n) |
| :--- | :--- | ---: | :--- | :--- | :--- | :--- | ---: | :--- |
| plain | A_near | 690 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 1 / 9 | 0 / 0 / 1 / 7 | 100.0 | 0.0 (378) |
| plain | A_rand | 775 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 5 | 0 / 0 / 0 / 4 | 99.2 | 0.0 (353) |
| plain | B_near | 440 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 1 / 3 / 10 / 15 | 1 / 3 / 10 / 15 | 98.2 | 0.0 (205) |
| plain | B_rand | 795 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 2 / 5 / 12 | 0 / 2 / 5 / 12 | 95.6 | 0.0 (471) |
| anchored | A_near | 690 | 57 / 67 / 78 / 87 | 52 / 59 / 69 / 76 | 27 / 37 / 49 / 75 | 27 / 36 / 47 / 70 | 19.0 | 79.1 (378) |
| anchored | A_rand | 775 | 67 / 77 / 85 / 92 | 61 / 69 / 77 / 82 | 36 / 43 / 55 / 78 | 35 / 41 / 52 / 76 | 19.9 | 87.3 (353) |
| anchored | B_near | 440 | 20 / 26 / 37 / 50 | 16 / 20 / 30 / 41 | 1 / 12 / 26 / 61 | 1 / 12 / 26 / 60 | 49.8 | 56.1 (205) |
| anchored | B_rand | 795 | 46 / 54 / 65 / 74 | 39 / 45 / 52 / 57 | 1 / 8 / 19 / 50 | 1 / 7 / 18 / 48 | 25.5 | 70.9 (471) |

**Re-anchoring, detected within 10 s (%) by distance between the two players and with a goalkeeper involved** (all kinds pooled per type):

| Type | 0-5 m | 5-10 m | 10-20 m | > 20 m | Goalkeeper involved |
| :--- | ---: | ---: | ---: | ---: | ---: |
| A | 80.3 (n=203) | 78.5 (n=659) | 83.6 (n=286) | 87.4 (n=317) | 87.6 (n=186) |
| B | 46.8 (n=47) | 36.6 (n=432) | 47.4 (n=152) | 70.4 (n=604) | 73.7 (n=236) |

### Does team re-anchoring break more correct names than it fixes?

| System | False alarms / min, harness windows with no injected error (plain / [Z]) | Wrong relabels / min, full replays | Fixing relabels / min, full replays | Wrong / fixing relabels (count) |
| :--- | :--- | ---: | ---: | :--- |
| Plain chained | 0.00 / 0.00 | 0.000 | 0.000 | 0 / 0 |
| Team re-anchoring | 12.74 / 10.71 | 3.714 | 4.071 | 4,565 / 5,003 |

**No: team re-anchoring fixes more wrong names than it breaks** (5,003 wrong names fixed vs 4,565 correct names broken over the 12 matches, seed 42). (Plain chained has no relabels: a name changes only when its player leaves and comes back. A harness false alarm is any name change in a window with no injected error.)

**But when the names are already right, it breaks them:** in the harness windows with no injected error, re-anchoring turns 12.7 correct names wrong per minute (Zeyad's D3: 0.56). Over whole matches, where most names are wrong (frame accuracy about 20%), it fixes slightly more than it breaks (1.10 fixes per break), which is why chained top-1 and IDF1 still rise. Its high detection rates in the harness come with this false-alarm rate, so they are not comparable with D3's as a detector.

### Notes

* The setting of the final model is the Stage 11 one (XGBoost rank:ndcg, depth 8, 4 pairs, 800 trees, temperature 0.5, 55 inputs), retrained per fold on the 4 other folds with true labels; only the test match is chained.
* An ID switch is counted at every label change of a player, so every relabel by re-anchoring is a switch (fixing or breaking); the split by direction shows which.
* Run time: 7.6 h of job time for the 5 folds.


## Phase 3, Stage 14: a learned wrong-name checker (AI only)

**In short.**

* **C1 gate**: chained top-1 **25.1%** vs 21.3% for re-anchoring (+3.78 points, whole-match 95% CI +0.01 to +7.93, Holm p 0.1488; not kept); IDF1 59.7%; fixes / breaks per minute 3.73 / 3.20 (re-anchoring 4.07 / 3.71).
* **C2 checker re-match**: chained top-1 **17.5%** vs 21.3% for re-anchoring (-3.76 points, whole-match 95% CI -7.91 to +0.01, Holm p 0.1488; not kept); IDF1 43.4%; fixes / breaks per minute 4.31 / 3.42 (re-anchoring 4.07 / 3.71).
* **C3 patience**: chained top-1 **21.4%** vs 21.3% for re-anchoring (+0.07 points, whole-match 95% CI -4.22 to +4.24, Holm p 0.9792; not kept); IDF1 57.7%; fixes / breaks per minute 2.64 / 2.20 (re-anchoring 4.07 / 3.71).
* Choice for the next stages: **none (re-anchoring stays)**.
* The checker on its own (held-out folds): area under the curve 0.612 on real errors, 0.872 on injected errors.
* Harness, all 12 development matches, false alarms per minute: Team re-anchoring (baseline) 10.10, C1 gate 7.93, C2 checker re-match 7.68, C3 patience 5.75 (target: about 1 or less; D3 0.56).

### Set-up

* **Checker**: a second XGBoost (binary, depth 6, 400 trees, learning rate 0.05, not tuned) gives P(name wrong) for every visible named player once per second, from the system's own labels and in-view positions only. Inputs: role fit over time (whole match, last 5 minutes, and the clean anchor from the free kick-off time), each with rank and gap among the visible team-mates; re-anchoring's own view (its gain for this player, best swap with a team-mate, best off-screen name); a goalkeeper check; movement style; how and when the name was given; empty candidate lists of the team since; context.
* **Training data** (per outer fold, training folds only, cross-fitted: each training match replayed by a ranker that never saw it): real rows from those replays with re-anchoring, and injected rows (the harness errors, a start every 60 s, 30-s windows, 3 right names per wrong one at the same moments). Weights: real 2 : injected 1; right and wrong weigh the same within each source.
* **Uses** (tuned nested on chained top-1, seed 42; then seeds 42 / 43 / 44): C1 gate (re-anchoring may move only players with P >= tau), C2 re-match (doubted players re-matched to their names plus the team's off-screen names; cost -log(1 - P(name wrong | player, name)) + role distance; act if the gain per relabelled player >= g; replaces Stage 7 re-anchoring), C3 patience (the same proposal at 2 checks in a row, on the better of the inner-best C1 and C2).
* Stop rule: projected 13.5 h; cuts applied: none.

| Fold | Real rows (wrong %) | Injected rows (wrong %) |
| ---: | :--- | :--- |
| 0 | 757,083 (77%) | 972,253 (44%) |
| 1 | 751,042 (75%) | 932,122 (43%) |
| 2 | 845,284 (80%) | 1,067,301 (42%) |
| 3 | 843,448 (73%) | 1,011,553 (40%) |
| 4 | 831,091 (76%) | 1,025,167 (42%) |

### Results (12 development matches, 5 folds; seed 42 unless stated)

| Variant | Chained top-1 % | Seeds 42 / 43 / 44 | Top-3 % | IDF1 % | Frame accuracy % | ID switches / match | First swap, median minute | Error episodes recovered % | Time to recover, median s | Fixes / min | Breaks / min | Wrong-name rows from players not on screen at kick-off |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain chained (Stage 13) | **11.8** | 11.8 / 12.7 / 12.5 | 29.8 | 28.2 | 11.7 | 924 | 0.01 | 82.3 | 415 | 0.00 | 0.00 | - |
| Team re-anchoring (baseline) | **21.3** | 21.3 / 21.9 / 21.7 | 40.6 | 59.8 | 21.7 | 3432 | 0.01 | 96.6 | 48 | 4.07 | 3.71 | 26.4% |
| C1 gate | **25.1** | 25.1 / 26.2 / 25.3 | 43.2 | 59.7 | 25.7 | 3035 | 0.01 | 96.4 | 45 | 3.73 | 3.20 | 28.0% |
| C2 checker re-match | **17.5** | 17.5 / 18.8 / 16.9 | 35.7 | 43.4 | 19.7 | 4304 | 0.01 | 97.2 | 49 | 4.31 | 3.42 | 25.4% |
| C3 patience | **21.4** | 21.4 / 23.4 / 20.9 | 39.9 | 57.7 | 22.6 | 2490 | 0.01 | 95.4 | 64 | 2.64 | 2.20 | 27.2% |

True-history top-1 is unchanged by construction (the checker never changes the ranker): 92.76% / 92.81% / 92.83% (seeds 42 / 43 / 44, as Stage 13).
The first wrong name still appears in the first minute of every match (players not on screen at kick-off); Stage 14 does not address it.

**Comparisons vs re-anchoring (family of 3; whole-match bootstrap, Holm on its p-values; 5-minute blocks secondary; McNemar reported only):**

| Variant | Re-entries | Re-anchoring % | Variant % | Difference | Whole-match 95% CI | p (match) | Holm | 5-minute-block 95% CI | Fixed / broken | McNemar p | Seeds 42 / 43 / 44 | IDF1 not worse (3 seeds) | Kept? |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | :--- | :--- | ---: | :--- | :--- | :--- |
| C1 gate | 57,051 | 21.3 | 25.1 | +3.78 | +0.01 to +7.93 | 0.0496 | 0.1488 | +3.04 to +4.49 | 8,333 / 6,179 | < 0.0001 | +3.78 / +4.38 / +3.63 | no | no |
| C2 checker re-match | 57,051 | 21.3 | 17.5 | -3.76 | -7.91 to +0.01 | 0.0506 | 0.1488 | -4.54 to -3.04 | 6,456 / 8,601 | < 0.0001 | -3.76 / -3.10 / -4.81 | no | no |
| C3 patience | 57,051 | 21.3 | 21.4 | +0.07 | -4.22 to +4.24 | 0.9792 | 0.9792 | -0.70 to +0.78 | 7,320 / 7,278 | 0.7344 | +0.07 / +1.49 / -0.82 | no | no |

**Vs plain chained** (reported with CIs, outside the family):

| Variant | Plain % | Variant % | Difference | Whole-match 95% CI |
| :--- | ---: | ---: | ---: | :--- |
| C1 gate | 11.8 | 25.1 | +13.27 | +10.05 to +17.06 |
| C2 checker re-match | 11.8 | 17.5 | +5.74 | +3.26 to +8.39 |
| C3 patience | 11.8 | 21.4 | +9.57 | +6.52 to +12.73 |
| Team re-anchoring (baseline) | 11.8 | 21.3 | +9.50 | +5.64 to +13.57 |

**Per match (seed 42): chained top-1 % / IDF1 % / fixes / breaks:**

| Match | Fold | Plain chained (Stage 13) | Team re-anchoring (baseline) | C1 gate | C2 checker re-match | C3 patience |
| :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| 3812 Senegal vs Netherlands | 0 | 10.2 / 27.6 | 10.5 / 58.3 / 413 / 425 | 22.3 / 67.2 / 376 / 331 | 15.4 / 48.6 / 422 / 344 | 21.8 / 61.1 / 293 / 260 |
| 3813 England vs Iran | 1 | 9.2 / 27.9 | 14.4 / 56.9 / 418 / 416 | 14.4 / 55.9 / 374 / 366 | 11.7 / 30.7 / 280 / 222 | 15.6 / 54.8 / 377 / 360 |
| 3814 Qatar vs Ecuador | 2 | 13.4 / 28.1 | 19.8 / 68.1 / 273 / 232 | 24.6 / 61.2 / 258 / 225 | 22.4 / 47.6 / 467 / 343 | 27.6 / 64.6 / 218 / 129 |
| 3815 United States vs Wales | 3 | 10.0 / 25.1 | 20.4 / 71.7 / 244 / 213 | 20.7 / 70.5 / 236 / 211 | 20.6 / 59.2 / 533 / 437 | 11.7 / 74.1 / 121 / 129 |
| 3833 Poland vs Saudi Arabia | 4 | 14.1 / 28.5 | 29.6 / 55.9 / 428 / 328 | 23.7 / 54.3 / 312 / 269 | 15.9 / 39.9 / 636 / 570 | 22.1 / 50.8 / 264 / 209 |
| 3835 Argentina vs Mexico | 0 | 12.4 / 24.1 | 17.8 / 53.2 / 453 / 451 | 23.3 / 51.4 / 466 / 425 | 19.4 / 39.4 / 333 / 267 | 20.3 / 48.0 / 310 / 254 |
| 3836 Japan vs Costa Rica | 1 | 10.2 / 27.3 | 8.6 / 48.9 / 477 / 480 | 26.9 / 51.5 / 595 / 539 | 10.5 / 34.0 / 143 / 134 | 18.1 / 47.6 / 327 / 280 |
| 3839 Spain vs Germany | 2 | 10.2 / 35.9 | 32.1 / 67.3 / 367 / 294 | 31.4 / 67.1 / 267 / 193 | 14.9 / 57.2 / 342 / 265 | 24.1 / 65.7 / 200 / 147 |
| 3848 Australia vs Denmark | 3 | 12.2 / 29.2 | 33.5 / 59.9 / 484 / 405 | 38.5 / 57.1 / 512 / 363 | 24.4 / 48.6 / 714 / 517 | 31.4 / 55.1 / 383 / 240 |
| 3849 Tunisia vs France | 4 | 14.0 / 26.5 | 24.4 / 68.3 / 244 / 213 | 34.0 / 67.3 / 314 / 203 | 27.1 / 44.2 / 884 / 608 | 29.6 / 60.6 / 204 / 156 |
| 3852 Croatia vs Belgium | 0 | 10.5 / 27.8 | 18.2 / 53.4 / 450 / 437 | 18.5 / 57.0 / 338 / 351 | 13.4 / 42.3 / 275 / 276 | 19.9 / 55.4 / 233 / 225 |
| 3853 Canada vs Morocco | 1 | 15.5 / 30.9 | 28.2 / 55.3 / 752 / 671 | 23.0 / 55.7 / 533 / 454 | 15.3 / 30.0 / 272 / 226 | 16.1 / 54.8 / 314 / 309 |

**Chosen per outer fold** (nested; inner chained top-1 % of each setting):

| Setting | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| C1 tau=0.5 | 26.54 | 20.87 | 22.41 | 22.99 | 21.74 |
| C1 tau=0.7 | 15.88 | 17.15 | 16.40 | 18.97 | 17.33 |
| C1 tau=0.9 | 12.70 | 12.62 | 11.13 | 11.91 | 11.79 |
| C2 tau=0.5 g=0.5 | 19.76 | 16.66 | 15.97 | 14.96 | 17.38 |
| C2 tau=0.5 g=1 | 21.93 | 16.73 | 19.08 | 17.09 | 17.04 |
| C2 tau=0.5 g=2 | 15.32 | 14.58 | 15.67 | 12.84 | 13.41 |
| C2 tau=0.7 g=0.5 | 17.36 | 15.80 | 16.34 | 14.91 | 14.47 |
| C2 tau=0.7 g=1 | 16.30 | 17.62 | 17.20 | 15.28 | 14.38 |
| C2 tau=0.7 g=2 | 14.22 | 14.46 | 15.99 | 13.69 | 12.59 |
| C2 tau=0.9 g=0.5 | 11.83 | 13.43 | 13.27 | 12.42 | 12.42 |
| C2 tau=0.9 g=1 | 12.11 | 13.03 | 12.87 | 12.41 | 12.64 |
| C2 tau=0.9 g=2 | 10.94 | 13.96 | 12.75 | 13.18 | 12.22 |
| C3 (C1 tau=0.5) | 23.26 | 20.80 | 20.55 | 20.48 | 19.33 |
| C3 (C2 tau=0.5 g=1) | 17.66 | - | 18.20 | 17.47 | - |
| **Chosen** | C1: C1 tau=0.5<br>C2: C2 tau=0.5 g=1<br>C3: C3 (C1 tau=0.5) | C1: C1 tau=0.5<br>C2: C2 tau=0.7 g=1<br>C3: C3 (C1 tau=0.5) | C1: C1 tau=0.5<br>C2: C2 tau=0.5 g=1<br>C3: C3 (C1 tau=0.5) | C1: C1 tau=0.5<br>C2: C2 tau=0.5 g=1<br>C3: C3 (C1 tau=0.5) | C1: C1 tau=0.5<br>C2: C2 tau=0.5 g=0.5<br>C3: C3 (C1 tau=0.5) |

### The checker on its own (held-out outer folds, seed 42)

* Real rows (re-anchoring replays of the test matches): 1,006,987, 78% wrong. Area under the curve **0.612** (seeds 42 / 43 / 44: 0.612 / 0.624 / 0.612); a checker trained on real rows only: 0.599.
* Injected rows (harness errors on the test matches): 1,263,014, 43% wrong. Area under the curve **0.872**; real-only checker 0.628.

| Error type | Wrong rows | Area under the curve (vs all right names of that source) |
| :--- | ---: | ---: |
| Real: owner on screen <= 10 m | 177,174 | 0.663 |
| Real: owner on screen > 10 m | 427,453 | 0.594 |
| Real: owner off screen | 184,220 | 0.604 |
| Real: goalkeeper involved | 107,093 | 0.539 |
| Real: no goalkeeper | 681,754 | 0.623 |
| Injected: A_near | 143,324 | 0.867 |
| Injected: A_rand | 154,975 | 0.868 |
| Injected: B_near | 66,426 | 0.845 |
| Injected: B_rand | 173,943 | 0.889 |
| Injected: goalkeeper involved | 113,570 | 0.909 |

*Owner* = the player who truly has the shown name (read from the truth after the replay).

**Calibration** (P(name wrong) band: rows, % actually wrong):

| Band | Real rows | Real % wrong | Injected rows | Injected % wrong |
| :--- | ---: | ---: | ---: | ---: |
| 0.0-0.2 | 30,152 | 58.5 | 331,292 | 3.2 |
| 0.2-0.4 | 185,256 | 70.2 | 161,001 | 17.9 |
| 0.4-0.6 | 339,712 | 76.5 | 248,407 | 41.3 |
| 0.6-0.8 | 350,013 | 83.5 | 356,948 | 70.7 |
| 0.8-1.0 | 101,854 | 87.4 | 165,366 | 87.2 |

**Most useful inputs.** Drop in area under the curve when a group is shuffled (mean of the 5 folds):

| Input group | Drop |
| :--- | ---: |
| re-anchoring view (gain, swap, off-screen) | 0.0254 |
| how the name was given | 0.0215 |
| clean anchor | 0.0154 |
| context | 0.0144 |
| goalkeeper check | 0.0075 |
| movement style | 0.0009 |
| empty lists | -0.0000 |
| role over time (whole match, last 5 min) | -0.0003 |

Top inputs by XGBoost gain (mean of the 5 folds): given_anchor (0.420), given_ranker (0.286), anchor_moves (0.038), given_preset (0.029), swap_gain (0.022), d_clean (0.019), given_group (0.014), label_deepest (0.012), label_goal_dist (0.011), offscreen_gain (0.010), since_given_s (0.010), given_share (0.009), period (0.008), rank_clean (0.008), minute (0.008).

### Wrong-name harness

**Match 3812, Zeyad's protocol** (plain and re-anchoring: the Stage 13 harness; fold-0 models; Zeyad's D3 learned from the first 60% of the same half, our models never saw 3812). % detected within 10 s, plain / [Z]:

| System | A nearby | A random | B nearby | B random | False alarms / min (plain / [Z]) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Plain chained (Stage 13) | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.00 / 0.00 |
| Team re-anchoring (baseline) | 77.7 / 68.8 | 85.2 / 76.6 | 36.6 / 30.0 | 64.9 / 52.3 | 12.74 / 10.71 |
| C1 gate | 76.8 / 68.0 | 84.9 / 76.4 | 32.7 / 26.6 | 63.4 / 51.3 | 10.11 / 8.15 |
| C2 checker re-match | 85.1 / 77.0 | 91.6 / 83.6 | 47.3 / 37.0 | 81.4 / 69.9 | 8.56 / 6.70 |
| C3 patience | 61.0 / 57.5 | 68.8 / 63.1 | 21.4 / 18.9 | 44.9 / 40.1 | 6.99 / 5.94 |
| Zeyad's D3 | 0.4 | 10.4 | 23.0 | 57.2 | 0.56 |

**All 12 development matches** (each with its own outer-fold models; a start every 60 s over the whole match, 1 seed). Detected / corrected within 2 / 5 / 10 / 30 s (%), plain and [Z]:

| System | Kind | Trials | Detected | Detected [Z] | Corrected | Corrected [Z] |
| :--- | :--- | ---: | :--- | :--- | :--- | :--- |
| Team re-anchoring (baseline) | A_near | 1038 | 45 / 54 / 63 / 70 | 42 / 50 / 57 / 64 | 18 / 24 / 35 / 60 | 18 / 24 / 33 / 55 |
| Team re-anchoring (baseline) | A_rand | 1171 | 63 / 71 / 77 / 81 | 58 / 65 / 70 / 74 | 30 / 37 / 48 / 69 | 29 / 36 / 45 / 64 |
| Team re-anchoring (baseline) | B_near | 574 | 14 / 24 / 34 / 42 | 11 / 19 / 27 / 34 | 3 / 11 / 24 / 51 | 3 / 11 / 23 / 49 |
| Team re-anchoring (baseline) | B_rand | 1197 | 47 / 55 / 61 / 68 | 41 / 47 / 52 / 57 | 1 / 6 / 14 / 42 | 1 / 5 / 14 / 41 |
| C1 gate | A_near | 1038 | 46 / 55 / 61 / 66 | 42 / 50 / 56 / 61 | 19 / 26 / 35 / 58 | 18 / 25 / 33 / 53 |
| C1 gate | A_rand | 1171 | 63 / 71 / 76 / 80 | 59 / 65 / 69 / 72 | 30 / 37 / 47 / 68 | 29 / 36 / 45 / 64 |
| C1 gate | B_near | 574 | 14 / 22 / 31 / 37 | 10 / 17 / 24 / 29 | 2 / 10 / 23 / 47 | 2 / 10 / 22 / 44 |
| C1 gate | B_rand | 1197 | 46 / 54 / 60 / 66 | 41 / 46 / 51 / 55 | 1 / 5 / 13 / 40 | 1 / 4 / 12 / 39 |
| C2 checker re-match | A_near | 1038 | 69 / 73 / 75 / 79 | 62 / 66 / 68 / 71 | 34 / 37 / 44 / 61 | 33 / 35 / 41 / 55 |
| C2 checker re-match | A_rand | 1171 | 83 / 86 / 88 / 90 | 76 / 78 / 80 / 82 | 43 / 47 / 53 / 71 | 40 / 45 / 50 / 64 |
| C2 checker re-match | B_near | 574 | 24 / 33 / 40 / 45 | 17 / 25 / 31 / 34 | 14 / 23 / 32 / 52 | 13 / 22 / 30 / 49 |
| C2 checker re-match | B_rand | 1197 | 75 / 79 / 82 / 84 | 64 / 68 / 70 / 71 | 42 / 48 / 53 / 65 | 41 / 47 / 52 / 64 |
| C3 patience | A_near | 1038 | 0 / 37 / 47 / 55 | 0 / 35 / 43 / 51 | 0 / 18 / 27 / 50 | 0 / 17 / 26 / 47 |
| C3 patience | A_rand | 1171 | 0 / 53 / 62 / 68 | 0 / 50 / 57 / 62 | 0 / 31 / 40 / 61 | 0 / 30 / 38 / 58 |
| C3 patience | B_near | 574 | 0 / 10 / 18 / 26 | 0 / 8 / 16 / 22 | 1 / 5 / 16 / 41 | 1 / 5 / 16 / 39 |
| C3 patience | B_rand | 1197 | 0 / 37 / 47 / 53 | 0 / 34 / 43 / 48 | 0 / 3 / 10 / 33 | 0 / 3 / 9 / 33 |

| System | False alarms / min | [Z] | At or below about 1 per minute? |
| :--- | ---: | ---: | :--- |
| Team re-anchoring (baseline) | 10.10 | 8.59 | no |
| C1 gate | 7.93 | 6.61 | no |
| C2 checker re-match | 7.68 | 6.01 | no |
| C3 patience | 5.75 | 4.97 | no |

### Start of match: roster positions (information only, not used)

Read-only check of the 12 development matches: the roster file (Rosters/<id>.json) gives each player a position group (GK, LB, LCB, MCB, RCB, RB, LWB, RWB, DM, CM, AM, LW, RW, CF), a shirt number and whether he started; no formation and no coordinates. Every one of the 367 players who appear in the Event Data has the same position group on all of his 575,360 player-events as in the roster (100% agreement), and 0 players change position during a match. So the position is one fixed tag per player per match, not where he played at each moment; the file does not say whether it was set before the match. Waiting for the professor before any use.

### Notes

* Compute time: 30.7 h summed over the 5 fold jobs (run 3 + 2 at a time), plus 3.2 h for the harness. Re-anchoring margins as chosen in Stage 13; inside the inner loop, the margin Stage 13's tuning would have chosen without that inner fold.
* Code note (found 2026-12-09, in the Stage 14b leak tests on a new match): the checker's last-5-minutes inputs (recent role fit with its rank and gap, the name's recent speed and sprint share) stopped summing at the first earlier holder of the name whose time on screen ended before the window; with two overlapping holders of one name it could skip rows inside the window, and where it stopped depended on the internal key order (not on the truth: the identity shuffles pass). Fixed for Stage 14b and later; the Stage 14 results above were made with the old code (kept behind a switch, so they stay reproducible). This note changes no Stage 14 number or rule.
* Fixes and breaks count every name change after a name was first given (re-anchoring or checker): a fix turns a wrong name right, a break turns a right name wrong.


## Phase 3, Stage 14b: confirmation of the C1 gate on 12 new matches (AI only)

**In short.**

* On 12 matches never used before in Phase 3, the C1 gate gives chained top-1 **27.7%** vs **30.0%** for re-anchoring (-2.29 points, whole-match 95% CI -5.89 to +2.00; seeds 42 / 43 / 44: -2.29 / -2.17 / -3.37).
* IDF1 58.8% vs 58.7% (+0.16 points).
* Decision rule (fixed before the run): CI lower bound > 0: **no**; IDF1 not down by more than 1 point: **yes**; a gain in all 3 seeds (same sign): **no** (3 of 3 seeds lower). Result: **not confirmed**.
* Whatever the result, these 12 matches now join the development set for Stages 15-18 (24 matches).

### Set-up

* **Matches**: the spent Phase 2 locked set (3824-3827) and 8 matches picked from the unused pool (without the Phase 3 locked set and its replacements) with seed 20261209 (reports/phase3/stage14b_manifest.json, committed before any result). All 8 exported; no replacement was needed. **Regulation time only** (periods 1 and 2): 10508 had extra time in its tracking, dropped before the replay; 10510's tracking stops at the end of regulation time. Unlike 3824-3827, the 8 new matches share teams with the development set (team identity is not an input).
* **Models**: trained on the 12 development matches only. Ranker: the final AI only model, seeds 42 / 43 / 44. Checker: the Stage 14 checker on 1,006,987 real rows (78% wrong; each development match replayed by its Stage 13 outer-fold ranker) and 1,263,014 injected rows (43% wrong).
* **Fixed settings, no tuning on the new matches**: re-anchoring margin 100 m^2 (Stage 13 chose 50, 25, 100, 100, 100), C1 tau 0.5 (Stage 14 chose 0.5, 0.5, 0.5, 0.5, 0.5); value chosen most often across the 5 folds (tie rule, not needed: higher pooled inner chained top-1, then the more cautious value). Both arms use the same margin; the only difference is the gate.
* **One comparison**: C1 vs re-anchoring, chained top-1 on re-entries, seed 42 for the whole-match bootstrap; IDF1 rule on the seed-42 point estimate; sign checked in seeds 42 / 43 / 44. Everything else below is reported only. No harness.

### Results (12 new matches)

| Variant | Chained top-1 % | Seeds 42 / 43 / 44 | Top-3 % | IDF1 % (seeds 42 / 43 / 44) | Frame accuracy % | ID switches / match | First swap, median minute | Recovered % | Time to recover, median s | Fixes / min | Breaks / min | Wrong-name rows from players not on screen at kick-off |
| :--- | ---: | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Team re-anchoring (baseline) | **30.0** | 30.0 / 28.9 / 30.4 | 47.3 | 58.7 / 60.0 / 59.9 | 31.4 | 2557 | 0.01 | 96.4 | 43 | 3.71 | 2.99 | 31.3% |
| C1 gate | **27.7** | 27.7 / 26.7 / 27.1 | 46.0 | 58.8 / 57.1 / 58.5 | 29.5 | 2257 | 0.01 | 95.8 | 54 | 3.00 | 2.33 | 31.1% |

**The comparison** (whole-match bootstrap over the 12 new matches, seed 42; 5-minute blocks and McNemar reported only):

| Re-entries | Re-anchoring % | C1 % | Difference | Whole-match 95% CI | p (match) | 5-minute-block 95% CI | Fixed / broken | McNemar p | Seeds 42 / 43 / 44 | IDF1 difference (42 / 43 / 44) | Passed? |
| ---: | ---: | ---: | ---: | :--- | ---: | :--- | :--- | ---: | :--- | :--- | :--- |
| 56,360 | 30.0 | 27.7 | -2.29 | -5.89 to +2.00 | 0.2694 | -3.11 to -1.42 | 5,608 / 6,899 | < 0.0001 | -2.29 / -2.17 / -3.37 | +0.16 / -2.91 / -1.36 | no |

**Per match (seed 42): re-entries, chained top-1 % / IDF1 % / fixes / breaks:**

| Match | Re-entries | Team re-anchoring | C1 gate | Difference (top-1) |
| :--- | ---: | :--- | :--- | ---: |
| 3824 Switzerland vs Cameroon | 4,806 | 49.1 / 53.1 / 677 / 476 | 41.9 / 67.2 / 375 / 266 | -7.2 |
| 3825 Uruguay vs South Korea | 4,741 | 11.0 / 58.7 / 188 / 198 | 13.1 / 50.3 / 178 / 159 | +2.2 |
| 3826 Portugal vs Ghana | 4,552 | 34.4 / 60.7 / 393 / 305 | 22.6 / 58.8 / 270 / 217 | -11.9 |
| 3827 Brazil vs Serbia | 4,676 | 38.7 / 66.5 / 470 / 389 | 31.8 / 66.4 / 338 / 241 | -7.0 |
| 3821 Germany vs Japan | 4,601 | 19.3 / 56.7 / 242 / 219 | 35.9 / 60.5 / 292 / 226 | +16.6 |
| 3845 Netherlands vs Qatar | 5,314 | 21.4 / 53.0 / 281 / 260 | 23.2 / 51.7 / 309 / 259 | +1.8 |
| 3844 Ecuador vs Senegal | 4,465 | 41.4 / 68.1 / 383 / 255 | 36.4 / 60.8 / 360 / 234 | -5.0 |
| 3832 Tunisia vs Australia | 4,764 | 30.2 / 61.5 / 415 / 296 | 30.1 / 60.3 / 359 / 249 | -0.1 |
| 10508 Morocco vs Spain (extra time dropped) | 4,213 | 51.9 / 75.3 / 414 / 296 | 51.2 / 73.3 / 395 / 268 | -0.8 |
| 10516 Croatia vs Morocco | 4,690 | 16.4 / 44.2 / 239 / 235 | 9.9 / 49.6 / 209 / 194 | -6.5 |
| 10514 Argentina vs Croatia | 4,999 | 15.5 / 39.8 / 317 / 302 | 13.4 / 41.9 / 213 / 222 | -2.1 |
| 10510 Croatia vs Brazil | 4,539 | 34.8 / 68.9 / 409 / 341 | 26.7 / 66.4 / 281 / 250 | -8.1 |

True-history top-1 on the new matches (the ranker on its own, unchanged by the gate): 93.17% / 93.08% / 93.13% (seeds 42 / 43 / 44).
The checker on the new matches (re-anchoring replay, seed 42): 981,663 rows, 69% wrong, area under the curve 0.639 (development matches, Stage 14: 0.612).

### Development set for Stages 15-18

The 12 new matches join the 12 development matches (24 in all). Folds redrawn by the existing rule (sorted match IDs, position mod 5); every old fold is split, so Stage 13-14 numbers are not directly comparable with later stages, and Stage 15 starts by re-running the baseline on these folds:

| Fold | Matches |
| ---: | :--- |
| 0 | 3812, 3824, 3833, 3845, 10508 |
| 1 | 3813, 3825, 3835, 3848, 10510 |
| 2 | 3814, 3826, 3836, 3849, 10514 |
| 3 | 3815, 3827, 3839, 3852, 10516 |
| 4 | 3821, 3832, 3844, 3853 |

Run time: 2.5 h summed over the 12 match jobs.

## Phase 3, Stage 15: line-up roles from the roster (AI only, 24 development matches)

**In short.**

* Baseline (team re-anchoring, margin tuned nested) on the 24 matches: chained top-1 **29.4%**, IDF1 60.0%.
* (a) Ranker + line-up inputs: **32.3%** (+2.96 points, whole-match 95% CI -0.27 to +6.18, Holm p 0.0698; seeds +2.96 / +2.17 / +4.65): **not kept** (CI includes 0; Holm p not below 0.05; IDF1 lower in 1 of 3 seeds).
* (b) Re-anchoring to roster zones: **53.8%** (+24.37 points, whole-match 95% CI +20.33 to +28.38, Holm p 0.0003; seeds +24.37 / +25.02 / +25.72): **not kept** (IDF1 lower in 3 of 3 seeds).
* (c) Both: **54.2%** (+24.86 points, whole-match 95% CI +20.97 to +28.81, Holm p 0.0003; seeds +24.86 / +25.33 / +26.09): **not kept** (IDF1 lower in 3 of 3 seeds).
* Decision: nothing kept; re-anchoring stays the baseline.
* True-history top-1 (the ranker on its own): baseline 93.18 / 93.09 / 93.18%, (a) 93.20 / 93.20 / 93.17% (seeds 42 / 43 / 44).

### The roster and how it is used

* The roster file (Rosters/<id>.json) is a separate file of the data download, next to the tracking data and its metadata; it is not part of the Event Data. From it only three things are used: whether a player started, his position group (GK, LB, LCB, ... CF) and so whether he is the goalkeeper.
* The position tag agrees 100% with the Event Data (Stage 14 check: 367 players, 575,360 player-events, 0 position changes), but the file does not say when it was set. It is one fixed tag per player per match, never a position at a given moment.
* **Label to group**: labels 1-22 are the kick-off numbering of the tracking export; each label gets the group of the roster starter with that team and shirt number, and keeps it all match (a substitute who later takes the label is never looked up: no substitution information reaches the system). Bench tags and the entering player's own tag are never used.
* **Zones** (learned on the training matches of each fold only): each group's usual place relative to its team, turned so the team attacks to the right and mirrored for the half. 'Relative to the team' uses the median shift of Stage 9b-3: for each visible labelled team-mate, his position minus his label's zone; the team shift is the median (at least 2 team-mates). So the camera (who is visible) and a few wrong names on screen barely move it. Rare groups (fewer than 10 player-matches in training) use a parent zone (DM and AM -> CM, LM -> LW, RM -> RW, wing-backs -> full-backs, MCB -> all centre-backs).
* **Attack direction** (tracking only): at the first-half kick-off frame each team is in its own half (at least 3 of its players in view); fallbacks: the other team reversed, then the first 60 s. Rule used (team-matches): kick-off frame 31, first 60 s 16, other team reversed 1. Check only: all 24 matches agree with the metadata's 'home team starts left'.
* **(a)** adds four ranker inputs: distance from the entering player to each candidate's expected point (zone + shift, in units of the zone's spread), its rank and gap within the entry, and 'candidate is the goalkeeper'. The ranker is retrained on the training folds with the final AI only settings (not re-tuned).
* **(b)** re-anchoring matches visible players to targets (1 - w) x own learned role + w x zone (a label without own history uses its zone), with the median team shift instead of the visible centre; w tuned nested in {0.25, 0.5, 1}. **(c)** = (a) + (b), w tuned again. All arms use the fold's baseline margin.

### Results (24 development matches, regulation time)

| Variant | Chained top-1 % | Seeds 42 / 43 / 44 | Top-3 % | IDF1 % (42 / 43 / 44) | Frame accuracy % | ID switches / match | First swap, median minute | Fixes / min | Breaks / min | Right names, first minute of 1st / 2nd half % |
| :--- | ---: | :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Team re-anchoring (baseline) | **29.4** | 29.4 / 28.5 / 27.9 | 46.7 | 60.0 / 60.0 / 60.3 | 30.4 | 2488 | 0.01 | 3.59 | 2.90 | 61.0 / 28.5 |
| (a) Ranker + line-up inputs | **32.3** | 32.3 / 30.6 / 32.6 | 49.2 | 60.6 / 59.9 / 60.4 | 33.0 | 2511 | 0.01 | 3.77 | 3.06 | 63.1 / 32.9 |
| (b) Re-anchoring to roster zones | **53.8** | 53.8 / 53.5 / 53.6 | 66.9 | 57.0 / 57.2 / 57.2 | 55.0 | 2142 | 0.01 | 4.65 | 2.92 | 73.5 / 55.3 |
| (c) Both | **54.2** | 54.2 / 53.8 / 54.0 | 67.2 | 58.0 / 57.3 / 57.6 | 55.3 | 2123 | 0.01 | 4.59 | 2.95 | 75.2 / 53.4 |

**Comparisons vs re-anchoring** (family of 3; whole-match bootstrap over the 24 matches, Holm on its p-values; 5-minute blocks secondary, McNemar reported only):

| Variant | Re-entries | Re-anchoring % | Variant % | Difference | Whole-match 95% CI | p (match) | Holm | 5-minute-block 95% CI | Fixed / broken | McNemar p | Seeds 42 / 43 / 44 | IDF1 diff (42 / 43 / 44) | True-history drop | Kept? |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | :--- | :--- | ---: | :--- | :--- | ---: | :--- |
| (a) Ranker + line-up inputs | 113,411 | 29.4 | 32.3 | +2.96 | -0.27 to +6.18 | 0.0698 | 0.0698 | +2.52 to +3.46 | 13,986 / 10,626 | < 0.0001 | +2.96 / +2.17 / +4.65 | +0.61 / -0.09 / +0.18 | +0.01 | no |
| (b) Re-anchoring to roster zones | 113,411 | 29.4 | 53.8 | +24.37 | +20.33 to +28.38 | < 0.0001 | 0.0003 | +23.53 to +25.20 | 38,343 / 10,701 | < 0.0001 | +24.37 / +25.02 / +25.72 | -2.93 / -2.85 / -3.07 | +0.00 | no |
| (c) Both | 113,411 | 29.4 | 54.2 | +24.86 | +20.97 to +28.81 | < 0.0001 | 0.0003 | +24.05 to +25.72 | 39,055 / 10,865 | < 0.0001 | +24.86 / +25.33 / +26.09 | -1.93 / -2.74 / -2.65 | +0.01 | no |

**By kind of entry** (seed 42, top-1 %, n; whole-match 95% CI of the difference vs re-anchoring; reported only):

| Kind | n | Re-anchoring | (a) | (b) | (c) |
| :--- | ---: | ---: | :--- | :--- | :--- |
| Re-entries | 113,411 | 29.4 | 32.3 (-0.3 to +6.2) | 53.8 (+20.3 to +28.4) | 54.2 (+21.0 to +28.8) |
| Starters' later first entries | 149 | 14.8 | 35.6 (+14.0 to +28.2) | 14.8 (-1.9 to +2.1) | 36.2 (+14.6 to +28.7) |
| Substitutes' first entries | 207 | 14.5 | 14.5 (-4.9 to +5.0) | 18.4 (-1.0 to +8.1) | 20.3 (-1.0 to +12.4) |
| Second-half start | 508 | 11.4 | 14.8 (-0.4 to +7.0) | 13.2 (-2.2 to +6.1) | 12.8 (-1.6 to +4.3) |

**Per match (seed 42, chained top-1 % on re-entries):**

| Match | Fold | Re-entries | Re-anchoring | (a) | (b) | (c) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3812 Senegal vs Netherlands | 0 | 4,522 | 27.9 | 20.0 | 54.1 | 57.3 |
| 3813 England vs Iran | 1 | 4,556 | 14.8 | 22.6 | 53.8 | 54.2 |
| 3814 Qatar vs Ecuador | 2 | 4,281 | 35.9 | 47.8 | 62.2 | 58.4 |
| 3815 United States vs Wales | 3 | 5,070 | 22.3 | 14.9 | 57.3 | 54.4 |
| 3821 Germany vs Japan | 4 | 4,601 | 30.8 | 22.0 | 54.0 | 54.2 |
| 3824 Switzerland vs Cameroon | 0 | 4,806 | 58.4 | 52.0 | 59.2 | 60.7 |
| 3825 Uruguay vs South Korea | 1 | 4,741 | 8.7 | 13.3 | 54.8 | 58.0 |
| 3826 Portugal vs Ghana | 2 | 4,552 | 34.9 | 54.3 | 54.2 | 54.6 |
| 3827 Brazil vs Serbia | 3 | 4,676 | 37.8 | 52.2 | 56.9 | 55.2 |
| 3832 Tunisia vs Australia | 4 | 4,764 | 29.0 | 41.2 | 57.7 | 57.1 |
| 3833 Poland vs Saudi Arabia | 0 | 4,169 | 26.4 | 31.6 | 51.7 | 52.7 |
| 3835 Argentina vs Mexico | 1 | 4,653 | 19.6 | 22.1 | 46.7 | 46.6 |
| 3836 Japan vs Costa Rica | 2 | 5,310 | 27.8 | 26.4 | 49.1 | 49.7 |
| 3839 Spain vs Germany | 3 | 4,125 | 27.0 | 38.6 | 60.8 | 62.9 |
| 3844 Ecuador vs Senegal | 4 | 4,465 | 42.3 | 47.3 | 55.6 | 55.9 |
| 3845 Netherlands vs Qatar | 0 | 5,314 | 20.6 | 31.6 | 47.9 | 50.5 |
| 3848 Australia vs Denmark | 1 | 5,045 | 38.4 | 25.2 | 52.4 | 55.5 |
| 3849 Tunisia vs France | 2 | 4,652 | 30.5 | 39.3 | 60.2 | 59.1 |
| 3852 Croatia vs Belgium | 3 | 5,433 | 19.4 | 20.6 | 51.4 | 48.4 |
| 3853 Canada vs Morocco | 4 | 5,235 | 35.4 | 35.8 | 49.7 | 51.2 |
| 10508 Morocco vs Spain | 0 | 4,213 | 55.0 | 53.1 | 58.2 | 61.2 |
| 10510 Croatia vs Brazil | 1 | 4,539 | 35.4 | 38.2 | 58.4 | 57.1 |
| 10514 Argentina vs Croatia | 2 | 4,999 | 16.2 | 14.9 | 41.4 | 43.0 |
| 10516 Croatia vs Morocco | 3 | 4,690 | 16.0 | 21.1 | 47.2 | 48.5 |

**Settings chosen per fold** (nested, seed 42):

| Fold | Training matches | Margin m^2 | w (b) | w (c) | Ranker inputs (baseline / a) |
| ---: | ---: | ---: | ---: | ---: | :--- |
| 0 | 19 | 100 | 1 | 1 | 55 / 59 |
| 1 | 19 | 100 | 1 | 1 | 55 / 59 |
| 2 | 19 | 100 | 1 | 1 | 55 / 59 |
| 3 | 19 | 100 | 1 | 1 | 55 / 59 |
| 4 | 20 | 100 | 1 | 1 | 55 / 59 |

**Zones of fold 0** (oriented: x toward the opponent's goal, y to the team's left; relative to the team shift; metres):

| Group | x | y | Spread x / y | Player-matches | Zone used |
| :--- | ---: | ---: | :--- | ---: | :--- |
| GK | -27.3 | +0.1 | 7.7 / 7.4 | 39 | GK |
| MCB | -14.6 | -0.9 | 5.7 / 6.0 | 9 | CB |
| LCB | -13.5 | +5.9 | 6.3 / 8.3 | 41 | LCB |
| CB | -13.3 | -0.2 | 6.6 / 9.8 | 99 | - |
| RCB | -13.2 | -5.7 | 7.0 / 8.2 | 49 | RCB |
| RB | -9.4 | -13.3 | 6.8 / 10.2 | 37 | RB |
| LB | -8.0 | +14.3 | 7.3 / 9.4 | 32 | LB |
| RWB | -7.1 | -15.3 | 7.4 / 8.8 | 9 | RB |
| LWB | -6.7 | +13.7 | 7.3 / 11.0 | 9 | LB |
| DM | -5.6 | +1.0 | 5.7 / 8.6 | 14 | DM |
| CM | -5.0 | -0.2 | 6.1 / 9.3 | 116 | CM |
| RM | -0.3 | -8.1 | 7.0 / 12.3 | 7 | RW |
| LM | +0.2 | +10.0 | 6.8 / 11.7 | 7 | LW |
| LW | +0.4 | +10.1 | 7.5 / 11.3 | 47 | LW |
| AM | +1.2 | +1.2 | 6.6 / 11.2 | 31 | AM |
| RW | +1.3 | -8.1 | 7.0 / 12.7 | 46 | RW |
| CF | +5.6 | +0.3 | 6.9 / 9.2 | 90 | CF |

### Notes

* Labels without own role history that re-anchoring moved using the zone alone (seed 42, all arms with zones): (b) 2, (c) 2 player-checks.
* Wrong-name rows from players not on screen at kick-off (seed 42): Team re-anchoring (baseline) 29.1%, (a) Ranker + line-up inputs 25.3%, (b) Re-anchoring to roster zones 16.1%, (c) Both 15.5%.
* The folds are new (24 matches), so Stage 13-14b numbers are not directly comparable with these.
* Compute: 9.1 h for the 5 outer jobs, plus the nested tuning jobs; timing run decision: full.

## Phase 3, Stage 15b: confirmation of (b) zone re-anchoring on 12 new matches (AI only)

**In short.**

* Re-anchoring (baseline): chained top-1 **26.2%**, frame accuracy 26.9%, IDF1 60.7%.
* (b) Re-anchoring to roster zones: **53.8%** (+27.60 points, whole-match 95% CI +22.81 to +32.28, p < 0.0001; seeds +27.60 / +27.86 / +30.43). Frame accuracy +28.56 / +28.18 / +31.21 points, identity switches per match -427 / -424 / -425 (seeds 42 / 43 / 44).
* Decision (fixed rule, one test): (b) is **confirmed**: CI above 0, a gain in all 3 seeds, frame accuracy not worse and identity switches not more in all 3 seeds.
* Reported only: (c) Both 53.2% (-0.59 vs (b), CI -1.72 to +0.44; +27.01 vs re-anchoring, CI +22.16 to +31.88).

### Why the guard rule changed (decided before any Stage 15b result)

* Until Stage 15 a variant also had to keep IDF1 not worse. IDF1 first pairs every label with the person it is with most of the time (one label, one person), and then counts the rows where the pair holds. So a label that follows the WRONG person all along still counts as right.
* Stage 15 (seed 42, 24 matches): the baseline had the right name on 30.4% of labelled rows, but at least 29.5% more were credited by IDF1 while carrying a wrong name (IDF1's matched rows minus right-name rows; a lower bound). (b) had the right name on 55.0%, with only 2.0% of such credit (lower in 24 of 24 matches). So IDF1 fell (60.0% to 57.0%) because (b) corrects names that were consistently wrong, not because it loses people.
* From Stage 15b on, the guard is: frame accuracy (right name on screen) not worse AND identity switches per match not more, point estimates, in all 3 seeds. IDF1 is still reported, next to the same wrong-name credit.

### Set-up

* New matches (picked with seed 20261210 from the 28 unused matches left after Stage 14b, manifest reports/phase3/stage15b_manifest.json, committed before any result): 10504 France vs Poland, 3823 Belgium vs Canada, 3854 Japan vs Spain, 3851 Saudi Arabia vs Mexico, 3843 Portugal vs Uruguay, 10515 France vs Morocco, 3858 Serbia vs Switzerland, 3847 Iran vs United States, 3859 Cameroon vs Brazil, 3857 South Korea vs Portugal, 10513 England vs France, 3830 Netherlands vs Ecuador. Regulation time only (periods 1 and 2).
* Models trained on the 24 development matches only: the final AI only ranker (seeds 42 / 43 / 44), the roster zones, and the (a) ranker with line-up inputs (final AI only settings, not re-tuned; used in (c)).
* Fixed from Stage 15, no tuning on the new matches: margin 100 m^2 (folds: 100, 100, 100, 100, 100), w = 1 for (b) and 1 for (c) (5 of 5 folds). Same margin in every arm.
* Attack direction (tracking only), rule used (team-matches): kick-off frame 18, first 60 s 6. Check only: 12 of 12 matches agree with the metadata's 'home team starts left'.

### Results (12 new matches, regulation time)

| Variant | Chained top-1 % (42 / 43 / 44) | Top-3 % | Frame accuracy % (42 / 43 / 44) | ID switches / match (42 / 43 / 44) | IDF1 % (42 / 43 / 44) | IDF1 credit for wrong names % | Fixes / min | Breaks / min | Right names, first minute of 1st / 2nd half % |
| :--- | :--- | ---: | :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| Team re-anchoring (baseline) | **26.2** / 25.7 / 23.3 | 45.1 | 26.9 / 26.4 / 23.7 | 2472 / 2484 / 2480 | 60.7 / 59.8 / 60.0 | 33.9 | 3.34 | 2.85 | 54.3 / 26.5 |
| (b) Re-anchoring to roster zones | **53.8** / 53.6 / 53.7 | 66.7 | 55.4 / 54.6 / 54.9 | 2045 / 2061 / 2056 | 58.0 / 58.3 / 57.7 | 2.5 | 4.46 | 2.73 | 62.6 / 53.9 |
| (c) Both | **53.2** / 53.9 / 54.3 | 66.4 | 54.7 / 55.5 / 55.8 | 2050 / 2050 / 2030 | 57.8 / 57.9 / 57.9 | 3.1 | 4.41 | 2.72 | 63.6 / 54.5 |

**Comparisons** (whole-match bootstrap over the 12 new matches; 5-minute blocks secondary, McNemar reported only). Only the first row decides:

| Comparison | Re-entries | Reference % | Variant % | Difference | Whole-match 95% CI | p (match) | 5-minute-block 95% CI | Fixed / broken | McNemar p | Top-1 diff (42 / 43 / 44) | Frame accuracy diff | Switches / match diff | IDF1 diff | Passed? |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | :--- | :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| (b) Re-anchoring to roster zones vs Team re-anchoring | 56,374 | 26.2 | 53.8 | +27.60 | +22.81 to +32.28 | < 0.0001 | +26.40 to +28.86 | 20,541 / 4,980 | < 0.0001 | +27.60 / +27.86 / +30.43 | +28.56 / +28.18 / +31.21 | -427 / -424 / -425 | -2.79 / -1.53 / -2.28 | yes |
| (c) Both vs (b) Re-anchoring to roster zones | 56,374 | 53.8 | 53.2 | -0.59 | -1.72 to +0.44 | 0.2818 | -1.30 to +0.14 | 3,838 / 4,173 | 0.0002 | -0.59 / +0.34 / +0.66 | -0.70 / +0.90 / +0.88 | +5 / -10 / -26 | -0.15 / -0.34 / +0.14 | reported only |
| (c) Both vs Team re-anchoring | 56,374 | 26.2 | 53.2 | +27.01 | +22.16 to +31.88 | < 0.0001 | +25.98 to +28.13 | 20,353 / 5,127 | < 0.0001 | +27.01 / +28.20 / +31.09 | +27.86 / +29.08 / +32.09 | -422 / -434 / -451 | -2.94 / -1.87 / -2.14 | reported only |

**By kind of entry** (seed 42, top-1 %; whole-match 95% CI of the difference vs re-anchoring; reported only):

| Kind | n | Re-anchoring | (b) | (c) |
| :--- | ---: | ---: | :--- | :--- |
| Re-entries | 56,374 | 26.2 | 53.8 (+22.8 to +32.3) | 53.2 (+22.2 to +31.9) |
| Starters' later first entries | 81 | 16.0 | 16.0 (+0.0 to +0.0) | 43.2 (+15.5 to +40.5) |
| Substitutes' first entries | 101 | 21.8 | 14.9 (-15.3 to +0.0) | 19.8 (-8.8 to +4.8) |
| Second-half start | 253 | 9.5 | 7.9 (-5.0 to +1.6) | 11.9 (-3.2 to +8.6) |

**Per match (seed 42, chained top-1 % on re-entries):**

| Match | Re-entries | Re-anchoring | (b) | (c) |
| :--- | ---: | ---: | ---: | ---: |
| 10504 France vs Poland | 4,918 | 19.3 | 54.2 | 54.4 |
| 3823 Belgium vs Canada | 4,569 | 14.8 | 53.4 | 51.6 |
| 3854 Japan vs Spain | 5,017 | 42.7 | 62.4 | 63.3 |
| 3851 Saudi Arabia vs Mexico | 4,402 | 33.1 | 45.8 | 46.4 |
| 3843 Portugal vs Uruguay | 4,785 | 26.7 | 50.3 | 47.1 |
| 10515 France vs Morocco | 4,743 | 26.5 | 48.9 | 50.3 |
| 3858 Serbia vs Switzerland | 4,521 | 19.6 | 61.6 | 62.3 |
| 3847 Iran vs United States | 4,998 | 25.4 | 52.9 | 48.7 |
| 3859 Cameroon vs Brazil | 4,389 | 19.8 | 50.7 | 53.2 |
| 3857 South Korea vs Portugal | 4,539 | 19.2 | 51.9 | 51.4 |
| 10513 England vs France | 4,459 | 43.9 | 59.7 | 57.7 |
| 3830 Netherlands vs Ecuador | 5,034 | 23.2 | 53.2 | 51.8 |

### Notes

* True-history top-1 on the new matches (the ranker on its own; (b) uses the baseline ranker unchanged): baseline 93.58 / 93.61 / 93.61%, (a) ranker used in (c) 93.64 / 93.58 / 93.62% (seeds 42 / 43 / 44).
* Labels without own role history moved by the zone alone (seed 42): (b) 5, (c) 5 player-checks (w = 1 uses the zone for every label).
* Compute: 3.2 h summed over the 12 match jobs.
* Afterwards, whatever the result, these 12 matches join the development set (36 matches) for Stage 16 on, folds redrawn by the existing rule.

## Phase 3, Stage 16: deferred decisions (AI only, 36 development matches)

**In short.**

* Baseline (b) re-anchoring to roster zones (margin 100, w = 1, fixed) on the 36 matches: chained top-1 **53.9%**, frame accuracy 55.1%.
* Deferred decisions: **53.9%** (+0.04 points, whole-match 95% CI -0.61 to +0.67, p 0.8690; seeds +0.04 / -0.24 / +0.60). Frame accuracy +0.04 / -0.59 / +0.40 points, identity switches per match -26 / -26 / -14 (seeds 42 / 43 / 44).
* Decision (fixed rule, one test): deferred decisions are **not kept** (CI includes 0; not a gain in all 3 seeds; frame accuracy lower in 1 of 3 seeds).
* Waiting (seed 42, re-entries): 5.2% of decisions waited; median wait of those 0.5 s (90th percentile 1.5 s); mean latency over all re-entries 0.04 s.
* Settings chosen per fold: fold 0: K=3, tau=0.2, D=3 s; fold 1: K=3, tau=0.2, D=10 s; fold 2: K=2, tau=0.2, D=3 s; fold 3: K=3, tau=0.2, D=3 s; fold 4: K=3, tau=0.4, D=3 s.

### How it works

* When a player enters, the ranker scores the possible names; its costs become probabilities over the names (as Stage 7). The *lead* is the best name's probability minus the second's.
* If the lead is at least tau, the name is given at once (exactly as before). Otherwise the system keeps the top K names and shows the player as unknown. Every 0.5 s it looks again: a kept name seen on another player in view since the entry is crossed off and is never given (two players would hold it at once); if all K are crossed off, the names become the team's names not seen on anyone else since the entry (a fresh look), and if none is left the player stays unknown (empty-list rule). Players entering together must each get their own name (else they all take the fresh look). The remaining names are scored again with the new frames: as if the player had entered at t - 4 frames, so the 5-frame window ends at the check time t, and every input (position, speed, time out of view, team-mates in view, the names' histories with the system's own labels) is taken at that moment.
* The name is given as soon as the lead reaches tau, one name is left, D seconds have passed, or the player leaves the view. Nothing after the check time is used. While waiting the player is unknown: those rows count as not right in frame accuracy (the guard charges deferral for its waiting time).
* Grid (fixed in advance): off + K {2, 3} x tau {0.2, 0.4} x D {3, 10} s, tuned nested on chained top-1 (seed 42). Tuning guard: a setting may be chosen only if its pooled frame accuracy on the inner validation matches is not lower than off's; ties go to less waiting. Margin and w fixed at 100 / 1 (chosen in 5 of 5 folds in Stage 15 and confirmed in Stage 15b). Timing run decision: full.

### Results (36 development matches, regulation time)

| Variant | Chained top-1 % (42 / 43 / 44) | Top-3 % | Frame accuracy % (42 / 43 / 44) | ID switches / match (42 / 43 / 44) | IDF1 % (42 / 43 / 44) | IDF1 credit for wrong names % | Fixes / min | Breaks / min | Right names, first minute of 1st / 2nd half % |
| :--- | :--- | ---: | :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| (b) re-anchoring to zones (baseline) | **53.9** / 54.4 / 53.8 | 66.9 | 55.1 / 55.7 / 55.0 | 2108 / 2104 / 2099 | 57.4 / 57.5 / 57.3 | 2.3 | 4.56 | 2.88 | 70.7 / 54.0 |
| Stage 16: deferred decisions | **53.9** / 54.2 / 54.4 | 66.8 | 55.1 / 55.1 / 55.4 | 2082 / 2078 / 2085 | 57.4 / 57.4 / 57.8 | 2.2 | 4.51 | 2.85 | 67.9 / 51.3 |

**Comparison** (whole-match bootstrap over the matches; 5-minute blocks secondary, McNemar reported only):

| Re-entries | (b) % | Stage 16 % | Difference | Whole-match 95% CI | p (match) | 5-minute-block 95% CI | Fixed / broken | McNemar p | Top-1 diff (42 / 43 / 44) | Frame accuracy diff | Switches / match diff | IDF1 diff | Kept? |
| ---: | ---: | ---: | ---: | :--- | ---: | :--- | :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| 169,785 | 53.9 | 53.9 | +0.04 | -0.61 to +0.67 | 0.8690 | -0.44 to +0.52 | 12,715 / 12,642 | 0.6512 | +0.04 / -0.24 / +0.60 | +0.04 / -0.59 / +0.40 | -26 / -26 / -14 | +0.02 / -0.15 / +0.46 | no |

**Latency and how decisions ended** (seed 42, Stage 16 arm; latency = seconds from entering the view to the name; 'waited' = decisions that did not commit at once):

| Kind | Decisions | Waited % | Mean latency, all (s) | Median / 90th pct. wait of those waited (s) | At once | Clear lead | One name left | Deadline | Left the view | No name left | Right among waited % |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Re-entries | 169,785 | 5.2 | 0.04 | 0.5 / 1.5 | 161,034 | 6,146 | 2,220 | 196 | 189 | 0 | 28.5 |
| Starters' later first entries | 230 | 60.9 | 1.76 | 3.0 / 3.2 | 90 | 3 | 34 | 58 | 45 | 0 | 12.1 |
| Substitutes' first entries | 308 | 15.6 | 0.13 | 0.5 / 1.7 | 260 | 37 | 8 | 3 | 0 | 0 | 18.8 |
| Second-half start | 761 | 36.7 | 0.24 | 0.5 / 1.0 | 482 | 238 | 37 | 0 | 4 | 0 | 10.8 |

**By kind of entry** (seed 42, top-1 %; whole-match 95% CI of the difference; reported only):

| Kind | n | (b) | Stage 16 | 95% CI |
| :--- | ---: | ---: | ---: | :--- |
| Re-entries | 169,785 | 53.9 | 53.9 | -0.6 to +0.7 |
| Starters' later first entries | 230 | 14.8 | 10.0 | -9.5 to -0.4 |
| Substitutes' first entries | 308 | 19.2 | 20.5 | -2.2 to +4.9 |
| Second-half start | 761 | 13.5 | 11.8 | -4.6 to +1.2 |

**Report-only check: the new frames** (seed 42, the 36 matches of folds that chose a deferral setting): same setting, but re-checks score the entry with its first 5 frames (only crossing off changes): chained top-1 54.1% vs 53.9% with the new frames (off 53.9%); frame accuracy 55.3% vs 55.1% (off 55.1%).

**Settings per fold** (nested, seed 42; pooled over the inner validation matches; guard = frame accuracy not lower than off):

| Fold | Training matches | Chosen | Excluded by the guard | Inner top-1 % (off / chosen) | Inner frame accuracy % (off / chosen) |
| ---: | ---: | :--- | :--- | :--- | :--- |
| 0 | 28 | K=3, tau=0.2, D=3 s | K=2, tau=0.4, D=3 s; K=3, tau=0.4, D=3 s; K=3, tau=0.2, D=10 s; K=2, tau=0.4, D=10 s; K=3, tau=0.4, D=10 s | 53.3 / 53.8 | 54.9 / 55.0 |
| 1 | 29 | K=3, tau=0.2, D=10 s | K=2, tau=0.2, D=3 s; K=3, tau=0.2, D=3 s; K=2, tau=0.4, D=3 s; K=3, tau=0.4, D=3 s; K=2, tau=0.2, D=10 s; K=2, tau=0.4, D=10 s; K=3, tau=0.4, D=10 s | 53.5 / 53.8 | 55.0 / 55.3 |
| 2 | 29 | K=2, tau=0.2, D=3 s | K=3, tau=0.2, D=3 s; K=2, tau=0.4, D=3 s; K=3, tau=0.4, D=3 s; K=2, tau=0.2, D=10 s; K=3, tau=0.2, D=10 s; K=3, tau=0.4, D=10 s | 53.5 / 54.2 | 54.5 / 55.0 |
| 3 | 29 | K=3, tau=0.2, D=3 s | K=2, tau=0.2, D=3 s; K=2, tau=0.4, D=3 s; K=3, tau=0.4, D=3 s; K=2, tau=0.4, D=10 s; K=3, tau=0.4, D=10 s | 54.7 / 55.2 | 56.5 / 56.8 |
| 4 | 29 | K=3, tau=0.4, D=3 s | K=2, tau=0.2, D=3 s; K=2, tau=0.4, D=3 s; K=3, tau=0.4, D=10 s | 54.0 / 54.7 | 55.2 / 55.5 |

**Per match (seed 42, chained top-1 % on re-entries):**

| Match | Fold | Re-entries | (b) | Stage 16 |
| :--- | ---: | ---: | ---: | ---: |
| 3812 Senegal vs Netherlands | 0 | 4,522 | 56.1 | 58.2 |
| 3813 England vs Iran | 1 | 4,556 | 53.8 | 53.2 |
| 3814 Qatar vs Ecuador | 2 | 4,281 | 57.3 | 55.5 |
| 3815 United States vs Wales | 3 | 5,070 | 57.5 | 60.2 |
| 3821 Germany vs Japan | 4 | 4,601 | 54.7 | 55.4 |
| 3823 Belgium vs Canada | 0 | 4,569 | 52.5 | 53.9 |
| 3824 Switzerland vs Cameroon | 1 | 4,806 | 59.8 | 61.4 |
| 3825 Uruguay vs South Korea | 2 | 4,741 | 54.4 | 57.3 |
| 3826 Portugal vs Ghana | 3 | 4,552 | 58.3 | 54.8 |
| 3827 Brazil vs Serbia | 4 | 4,676 | 56.5 | 58.4 |
| 3830 Netherlands vs Ecuador | 0 | 5,034 | 54.7 | 54.9 |
| 3832 Tunisia vs Australia | 1 | 4,764 | 55.4 | 55.5 |
| 3833 Poland vs Saudi Arabia | 2 | 4,169 | 51.2 | 50.5 |
| 3835 Argentina vs Mexico | 3 | 4,653 | 47.5 | 44.5 |
| 3836 Japan vs Costa Rica | 4 | 5,310 | 49.3 | 47.4 |
| 3839 Spain vs Germany | 0 | 4,125 | 59.9 | 62.4 |
| 3843 Portugal vs Uruguay | 1 | 4,785 | 51.5 | 51.0 |
| 3844 Ecuador vs Senegal | 2 | 4,465 | 58.9 | 56.4 |
| 3845 Netherlands vs Qatar | 3 | 5,314 | 48.1 | 48.3 |
| 3847 Iran vs United States | 4 | 4,998 | 50.2 | 51.5 |
| 3848 Australia vs Denmark | 0 | 5,045 | 54.7 | 53.4 |
| 3849 Tunisia vs France | 1 | 4,652 | 60.8 | 60.4 |
| 3851 Saudi Arabia vs Mexico | 2 | 4,402 | 44.9 | 46.7 |
| 3852 Croatia vs Belgium | 3 | 5,433 | 50.0 | 51.2 |
| 3853 Canada vs Morocco | 4 | 5,235 | 51.9 | 47.4 |
| 3854 Japan vs Spain | 0 | 5,017 | 68.3 | 65.2 |
| 3857 South Korea vs Portugal | 1 | 4,539 | 49.2 | 49.6 |
| 3858 Serbia vs Switzerland | 2 | 4,521 | 60.5 | 60.2 |
| 3859 Cameroon vs Brazil | 3 | 4,389 | 47.0 | 50.3 |
| 10504 France vs Poland | 4 | 4,918 | 55.6 | 53.3 |
| 10508 Morocco vs Spain | 0 | 4,213 | 60.0 | 60.5 |
| 10510 Croatia vs Brazil | 1 | 4,539 | 58.6 | 58.6 |
| 10513 England vs France | 2 | 4,459 | 56.6 | 59.3 |
| 10514 Argentina vs Croatia | 3 | 4,999 | 41.6 | 41.0 |
| 10515 France vs Morocco | 4 | 4,743 | 50.6 | 50.9 |
| 10516 Croatia vs Morocco | 0 | 4,690 | 45.5 | 46.9 |

### Notes

* True-history top-1 (the ranker on its own; unchanged by Stage 16): 93.40 / 93.43 / 93.40% (seeds 42 / 43 / 44).
* The folds are new (36 matches), so earlier numbers are not directly comparable with these.
* Compute: 6.7 h for the 5 outer jobs, plus the nested tuning jobs.

## Phase 3, Stage 17: steadier re-anchoring (AI only, 36 development matches)

**In short.**

* Baseline (b) re-anchoring to roster zones (margin 100, w = 1, fixed) on the 36 matches: chained top-1 **53.9%**, frame accuracy 55.1%.
* Steadier re-anchoring: **54.0%** (+0.06 points, whole-match 95% CI -0.33 to +0.45, p 0.7358; seeds +0.06 / -0.32 / +0.09). Frame accuracy +0.34 / -0.18 / +0.31 points, identity switches per match -43 / -40 / -40 (seeds 42 / 43 / 44).
* Decision (fixed rule, one test): steadier re-anchoring is **not kept** (CI includes 0; not a gain in all 3 seeds; frame accuracy lower in 1 of 3 seeds).
* Re-anchoring moves per match (seed 42): (b) 1348, Stage 17 1305; right names broken per match 290 -> 276; fixes still right after 2 min 33% -> 33%.
* Settings chosen per fold: fold 0: W=15 s, P=1, L=off; fold 1: (b); fold 2: (b); fold 3: (b); fold 4: (b).

### How it works

* (b) re-anchoring looks once a second at each team's labelled players on screen and, if another order of their names fits the roster zones clearly better (margin 100 m^2 per moved player), moves the names. The Stage 16 error breakdown showed that half of the wrong-name time starts with such a move breaking a right name, and that 67% of its fixes are wrong again within 2 minutes.
* Three knobs make it steadier. **W**: a player's position for the zone fit is his mean position over the last W seconds of his current time on screen (3 s in (b); 15 s ignores short runs out of position). **P**: a move is made only if the same move was proposed at P checks in a row (1 in (b)). **L**: a player whose name came from his entry decision with a clear lead (Stage 7 lead >= L, the ranker's first choice) cannot be moved by re-anchoring, for that time on screen only; when he comes back, his new entry decision decides again. Nothing after the check time is used.
* Grid (fixed in advance): W {3, 15} s x P {1, 3} x L {off, 0.5} (8 settings; (3 s, 1, off) = (b)), tuned nested on chained top-1 (seed 42). Tuning guard as Stage 16: a setting may be chosen only if its pooled frame accuracy on the inner validation matches is not lower than (b)'s; ties go to the setting closest to (b). Margin and w fixed at 100 / 1. Timing run decision: full.

### Results (36 development matches, regulation time)

| Variant | Chained top-1 % (42 / 43 / 44) | Top-3 % | Frame accuracy % (42 / 43 / 44) | ID switches / match (42 / 43 / 44) | IDF1 % (42 / 43 / 44) | IDF1 credit for wrong names % | Fixes / min | Breaks / min | Right names, first minute of 1st / 2nd half % |
| :--- | :--- | ---: | :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| (b) re-anchoring to zones (baseline) | **53.9** / 54.4 / 53.8 | 66.9 | 55.1 / 55.7 / 55.0 | 2108 / 2104 / 2099 | 57.4 / 57.5 / 57.3 | 2.3 | 4.56 | 2.88 | 70.7 / 54.0 |
| Stage 17: steadier re-anchoring | **54.0** / 54.1 / 53.9 | 66.9 | 55.4 / 55.5 / 55.3 | 2065 / 2064 / 2059 | 57.7 / 57.8 / 57.6 | 2.3 | 4.47 | 2.74 | 70.6 / 52.6 |

**Comparison** (whole-match bootstrap over the matches; 5-minute blocks secondary, McNemar reported only):

| Re-entries | (b) % | Stage 17 % | Difference | Whole-match 95% CI | p (match) | 5-minute-block 95% CI | Fixed / broken | McNemar p | Top-1 diff (42 / 43 / 44) | Frame accuracy diff | Switches / match diff | IDF1 diff | Kept? |
| ---: | ---: | ---: | ---: | :--- | ---: | :--- | :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| 169,785 | 53.9 | 54.0 | +0.06 | -0.33 to +0.45 | 0.7358 | -0.16 to +0.29 | 3,405 / 3,295 | 0.1830 | +0.06 / -0.32 / +0.09 | +0.34 / -0.18 / +0.31 | -43 / -40 / -40 | +0.35 / +0.27 / +0.25 | no |

**Error breakdown** (seed 42, every in-view row; reported only; as in the Stage 16 error breakdown):

| Variant | Right % | Wrong % | Of wrong: two-player swap / longer cycle / owner off screen % | Own name free (owner off screen) % | Episodes / match | Median / mean length s | Ended by re-anchoring / re-entry / never (% of episodes) | Wrong time in episodes > 2 min % |
| :--- | ---: | ---: | :--- | ---: | ---: | :--- | :--- | ---: |
| (b) re-anchoring to zones (baseline) | 55.1 | 44.9 | 24.8 / 58.5 / 16.7 | 51.1 | 615 | 39 / 91 | 74 / 24 / 2 | 68.7 |
| Stage 17: steadier re-anchoring | 55.4 | 44.6 | 24.8 / 58.4 / 16.8 | 51.3 | 603 | 39 / 93 | 74 / 23 / 2 | 69.1 |

**Re-anchoring moves** (seed 42, per person; a fix holds if the person shows no wrong name for the next 2 minutes):

| Variant | Moves / match | Fix (wrong -> right) % | Break (right -> wrong) % | Wrong -> wrong % | Fixes still right after 2 min % | Proposals / match | Applied / match | Protected times on screen / match |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| (b) re-anchoring to zones (baseline) | 1348 | 33.9 | 21.5 | 44.5 | 32.7 | 360 | 360 | 0 |
| Stage 17: steadier re-anchoring | 1305 | 34.4 | 21.2 | 44.5 | 33.5 | 348 | 348 | 0 |

**By kind of entry** (seed 42, top-1 %; whole-match 95% CI of the difference; reported only):

| Kind | n | (b) | Stage 17 | 95% CI |
| :--- | ---: | ---: | ---: | :--- |
| Re-entries | 169,785 | 53.9 | 54.0 | -0.3 to +0.4 |
| Starters' later first entries | 230 | 14.8 | 14.8 | +0.0 to +0.0 |
| Substitutes' first entries | 308 | 19.2 | 18.5 | -3.2 to +1.6 |
| Second-half start | 761 | 13.5 | 13.1 | -1.6 to +0.9 |

**Settings per fold** (nested, seed 42; pooled over the inner validation matches; guard = frame accuracy not lower than (b)):

| Fold | Training matches | Chosen | Excluded by the guard | Inner top-1 % ((b) / chosen) | Inner frame accuracy % ((b) / chosen) |
| ---: | ---: | :--- | :--- | :--- | :--- |
| 0 | 28 | W=15 s, P=1, L=off | W=3 s, P=1, L=0.5; W=3 s, P=3, L=off; W=3 s, P=3, L=0.5; W=15 s, P=1, L=0.5; W=15 s, P=3, L=off; W=15 s, P=3, L=0.5 | 53.3 / 53.5 | 54.9 / 55.2 |
| 1 | 29 | (b) | W=3 s, P=1, L=0.5; W=3 s, P=3, L=off; W=3 s, P=3, L=0.5; W=15 s, P=1, L=0.5; W=15 s, P=3, L=off; W=15 s, P=3, L=0.5 | 53.5 / 53.5 | 55.0 / 55.0 |
| 2 | 29 | (b) | W=3 s, P=1, L=0.5; W=3 s, P=3, L=off; W=15 s, P=1, L=off; W=3 s, P=3, L=0.5; W=15 s, P=1, L=0.5; W=15 s, P=3, L=off; W=15 s, P=3, L=0.5 | 53.5 / 53.5 | 54.5 / 54.5 |
| 3 | 29 | (b) | W=3 s, P=1, L=0.5; W=3 s, P=3, L=off; W=15 s, P=1, L=off; W=3 s, P=3, L=0.5; W=15 s, P=1, L=0.5; W=15 s, P=3, L=off; W=15 s, P=3, L=0.5 | 54.7 / 54.7 | 56.5 / 56.5 |
| 4 | 29 | (b) | W=3 s, P=1, L=0.5; W=3 s, P=3, L=off; W=3 s, P=3, L=0.5; W=15 s, P=1, L=0.5; W=15 s, P=3, L=off; W=15 s, P=3, L=0.5 | 54.0 / 54.0 | 55.2 / 55.2 |

**Inner tuning, all settings** (pooled over all folds' inner validation matches, seed 42):

| Setting | Inner top-1 % | Inner frame accuracy % | Excluded in folds |
| :--- | ---: | ---: | :--- |
| (b) | 53.8 | 55.2 | - |
| W=3 s, P=1, L=0.5 | 20.3 | 20.5 | 0, 1, 2, 3, 4 |
| W=3 s, P=3, L=off | 50.4 | 52.9 | 0, 1, 2, 3, 4 |
| W=15 s, P=1, L=off | 53.6 | 55.4 | 2, 3 |
| W=3 s, P=3, L=0.5 | 18.0 | 18.3 | 0, 1, 2, 3, 4 |
| W=15 s, P=1, L=0.5 | 20.5 | 20.8 | 0, 1, 2, 3, 4 |
| W=15 s, P=3, L=off | 50.3 | 52.8 | 0, 1, 2, 3, 4 |
| W=15 s, P=3, L=0.5 | 18.1 | 18.5 | 0, 1, 2, 3, 4 |

**Per match (seed 42, chained top-1 % on re-entries):**

| Match | Fold | Re-entries | (b) | Stage 17 |
| :--- | ---: | ---: | ---: | ---: |
| 3812 Senegal vs Netherlands | 0 | 4,522 | 56.1 | 59.6 |
| 3813 England vs Iran | 1 | 4,556 | 53.8 | 53.8 |
| 3814 Qatar vs Ecuador | 2 | 4,281 | 57.3 | 57.3 |
| 3815 United States vs Wales | 3 | 5,070 | 57.5 | 57.5 |
| 3821 Germany vs Japan | 4 | 4,601 | 54.7 | 54.7 |
| 3823 Belgium vs Canada | 0 | 4,569 | 52.5 | 55.0 |
| 3824 Switzerland vs Cameroon | 1 | 4,806 | 59.8 | 59.8 |
| 3825 Uruguay vs South Korea | 2 | 4,741 | 54.4 | 54.4 |
| 3826 Portugal vs Ghana | 3 | 4,552 | 58.3 | 58.3 |
| 3827 Brazil vs Serbia | 4 | 4,676 | 56.5 | 56.5 |
| 3830 Netherlands vs Ecuador | 0 | 5,034 | 54.7 | 54.7 |
| 3832 Tunisia vs Australia | 1 | 4,764 | 55.4 | 55.4 |
| 3833 Poland vs Saudi Arabia | 2 | 4,169 | 51.2 | 51.2 |
| 3835 Argentina vs Mexico | 3 | 4,653 | 47.5 | 47.5 |
| 3836 Japan vs Costa Rica | 4 | 5,310 | 49.3 | 49.3 |
| 3839 Spain vs Germany | 0 | 4,125 | 59.9 | 59.2 |
| 3843 Portugal vs Uruguay | 1 | 4,785 | 51.5 | 51.5 |
| 3844 Ecuador vs Senegal | 2 | 4,465 | 58.9 | 58.9 |
| 3845 Netherlands vs Qatar | 3 | 5,314 | 48.1 | 48.1 |
| 3847 Iran vs United States | 4 | 4,998 | 50.2 | 50.2 |
| 3848 Australia vs Denmark | 0 | 5,045 | 54.7 | 50.7 |
| 3849 Tunisia vs France | 1 | 4,652 | 60.8 | 60.8 |
| 3851 Saudi Arabia vs Mexico | 2 | 4,402 | 44.9 | 44.9 |
| 3852 Croatia vs Belgium | 3 | 5,433 | 50.0 | 50.0 |
| 3853 Canada vs Morocco | 4 | 5,235 | 51.9 | 51.9 |
| 3854 Japan vs Spain | 0 | 5,017 | 68.3 | 67.1 |
| 3857 South Korea vs Portugal | 1 | 4,539 | 49.2 | 49.2 |
| 3858 Serbia vs Switzerland | 2 | 4,521 | 60.5 | 60.5 |
| 3859 Cameroon vs Brazil | 3 | 4,389 | 47.0 | 47.0 |
| 10504 France vs Poland | 4 | 4,918 | 55.6 | 55.6 |
| 10508 Morocco vs Spain | 0 | 4,213 | 60.0 | 63.7 |
| 10510 Croatia vs Brazil | 1 | 4,539 | 58.6 | 58.6 |
| 10513 England vs France | 2 | 4,459 | 56.6 | 56.6 |
| 10514 Argentina vs Croatia | 3 | 4,999 | 41.6 | 41.6 |
| 10515 France vs Morocco | 4 | 4,743 | 50.6 | 50.6 |
| 10516 Croatia vs Morocco | 0 | 4,690 | 45.5 | 44.8 |

### Notes

* True-history top-1 (the ranker on its own; unchanged by Stage 17): 93.40 / 93.43 / 93.40% (seeds 42 / 43 / 44).
* Inner pooled numbers count each match once per outer fold it validates in (4 times).
* Compute: 28.8 CPU h for the 20 nested tuning jobs and 4.1 CPU h for the 5 outer jobs (3 jobs at once).

## Phase 3, Stage 19: final locked test (4 matches, run once, AI only)

**In short.**

* Final system, (b) re-anchoring to roster zones: chained top-1 on re-entries **55.8%** (seeds 42 / 43 / 44: 55.8 / 56.8 / 56.4), frame accuracy 55.9%, 2104 identity switches per match.
* Plain team re-anchoring: 31.2%; plain chained: 11.9% (seed 42).
* (b) vs plain re-anchoring: +24.56 points (whole-match 95% CI +15.16 to +35.71; seeds +24.56 / +25.96 / +24.44). (b) vs plain chained: +43.93 (CI +40.91 to +46.92).
* Only 4 matches: the intervals are wide. The 36-match development results (Stages 16-17: (b) 53.9%) are the more precise estimate; this test checks that the result holds on matches never used before.
* No keep/drop rule (fixed in advance): the numbers are reported as they came, from one run.

### Set-up

* Matches: the Phase 3 locked set, picked with seed 20261207 before any Phase 3 result (manifest reports/phase3/locked_manifest.json): 3818 Mexico vs Poland, 3837 Belgium vs Morocco, 3841 South Korea vs Ghana, 10507 Brazil vs South Korea. Never loaded before this stage. Regulation time only (periods 1 and 2).
* Models trained on the 36 development matches only: the final AI only ranker (seeds 42 / 43 / 44, final settings, not re-tuned) and the roster zones.
* Fixed settings (committed decisions, nothing tuned): margin 100 m^2 for both re-anchoring arms, w = 1 for (b). An empty candidate list leaves the player unknown in every arm (Stage 13 rule).
* Attack direction (tracking only), rule used (team-matches): kick-off frame 4, first 60 s 4. Check only: 4 of 4 matches agree with the metadata's 'home team starts left'.

### Results (4 locked matches, regulation time)

| Variant | Chained top-1 % (42 / 43 / 44) | Top-3 % | Frame accuracy % (42 / 43 / 44) | ID switches / match (42 / 43 / 44) | IDF1 % (42 / 43 / 44) | IDF1 credit for wrong names % | Fixes / min | Breaks / min | Right names, first minute of 1st / 2nd half % |
| :--- | :--- | ---: | :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| (b) Re-anchoring to roster zones (final system) | **55.8** / 56.8 / 56.4 | 68.2 | 55.9 / 56.3 / 56.4 | 2104 / 2079 / 2140 | 58.4 / 57.6 / 57.7 | 2.5 | 4.98 | 3.08 | 78.7 / 57.1 |
| Plain team re-anchoring (Stage 13) | **31.2** / 30.9 / 31.9 | 49.1 | 31.0 / 30.5 / 31.6 | 2444 / 2453 / 2411 | 58.0 / 57.8 / 58.6 | 27.0 | 3.85 | 3.04 | 69.2 / 32.5 |
| Plain chained (no re-anchoring) | **11.9** / 14.7 / 13.5 | 30.1 | 12.8 / 15.2 / 14.2 | 849 / 842 / 840 | 29.5 / 29.0 / 29.0 | 16.8 | 0.00 | 0.00 | 67.1 / 11.4 |

**Comparisons** (paired whole-match bootstrap over the 4 matches, seed 42 unless stated; 5-minute blocks secondary, McNemar reported only; the first row is the main comparison):

| Comparison | Re-entries | Reference % | Variant % | Difference | Whole-match 95% CI | p (match) | 5-minute-block 95% CI | Fixed / broken | McNemar p | Top-1 diff (42 / 43 / 44) | Whole-match CI seed 43 / 44 | Frame accuracy diff | Switches / match diff | IDF1 diff |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | :--- | :--- | ---: | :--- | :--- | :--- | :--- | :--- |
| (b) vs plain re-anchoring | 19,252 | 31.2 | 55.8 | +24.56 | +15.16 to +35.71 | < 0.0001 | +22.89 to +26.33 | 6,639 / 1,910 | < 0.0001 | +24.56 / +25.96 / +24.44 | +19.45 to +35.59; +15.13 to +36.40 | +24.95 / +25.79 / +24.88 | -340 / -374 / -272 | +0.41 / -0.21 / -0.90 |
| (b) vs plain chained | 19,252 | 11.9 | 55.8 | +43.93 | +40.91 to +46.92 | < 0.0001 | +41.36 to +46.51 | 9,354 / 897 | < 0.0001 | +43.93 / +42.16 / +42.83 | +39.74 to +44.05; +39.48 to +44.82 | +43.18 / +41.14 / +42.21 | +1256 / +1237 / +1299 | +28.89 / +28.57 / +28.62 |
| Plain re-anchoring vs plain chained | 19,252 | 11.9 | 31.2 | +19.36 | +11.31 to +25.85 | < 0.0001 | +17.58 to +21.27 | 4,928 / 1,200 | < 0.0001 | +19.36 / +16.20 / +18.38 | +3.96 to +24.04; +8.37 to +24.36 | +18.23 / +15.35 / +17.33 | +1596 / +1610 / +1571 | +28.48 / +28.78 / +29.52 |

**By kind of entry** (seed 42, top-1 %; whole-match 95% CI of (b)'s difference; few entries, very wide):

| Kind | n | (b) | Plain re-anchoring | Plain chained | (b) vs plain re-anchoring | (b) vs plain chained |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| Re-entries | 19,252 | 55.8 | 31.2 | 11.9 | +15.2 to +35.7 | +40.9 to +46.9 |
| Starters' later first entries | 25 | 24.0 | 24.0 | 24.0 | +0.0 to +0.0 | +0.0 to +0.0 |
| Substitutes' first entries | 35 | 25.7 | 11.4 | 2.9 | -6.2 to +33.3 | +7.1 to +37.8 |
| Second-half start | 83 | 19.3 | 15.7 | 7.2 | -6.0 to +14.6 | +4.9 to +19.0 |

**Per match and seed** (chained top-1 % on re-entries; frame accuracy % in brackets):

| Match | Seed | Re-entries | (b) | Plain re-anchoring | Plain chained |
| :--- | ---: | ---: | :--- | :--- | :--- |
| 3818 Mexico vs Poland | 42 | 4,565 | 55.6 (56.7) | 44.2 (45.9) | 15.9 (17.5) |
| 3818 Mexico vs Poland | 43 | 4,565 | 56.9 (57.9) | 38.1 (40.5) | 14.7 (16.1) |
| 3818 Mexico vs Poland | 44 | 4,565 | 55.6 (57.1) | 43.3 (45.6) | 17.9 (19.2) |
| 3837 Belgium vs Morocco | 42 | 4,973 | 53.5 (54.0) | 28.0 (28.1) | 9.8 (10.3) |
| 3837 Belgium vs Morocco | 43 | 4,973 | 53.0 (53.1) | 28.1 (28.2) | 10.3 (10.0) |
| 3837 Belgium vs Morocco | 44 | 4,973 | 54.0 (53.7) | 31.9 (32.0) | 10.4 (10.0) |
| 3841 South Korea vs Ghana | 42 | 4,483 | 59.5 (58.6) | 17.9 (18.8) | 11.4 (12.6) |
| 3841 South Korea vs Ghana | 43 | 4,483 | 57.2 (56.6) | 16.0 (17.2) | 18.6 (19.0) |
| 3841 South Korea vs Ghana | 44 | 4,483 | 57.5 (57.3) | 15.7 (17.0) | 12.8 (13.8) |
| 10507 Brazil vs South Korea | 42 | 5,231 | 55.0 (54.2) | 34.5 (33.6) | 10.7 (11.0) |
| 10507 Brazil vs South Korea | 43 | 5,231 | 60.0 (57.8) | 40.0 (38.5) | 15.4 (15.1) |
| 10507 Brazil vs South Korea | 44 | 5,231 | 58.2 (57.7) | 35.9 (34.3) | 13.3 (14.3) |

### Notes

* True-history top-1 on the locked matches (the ranker on its own, with true earlier identities; the same ranker in every arm): 93.75 / 93.86 / 93.73% (seeds 42 / 43 / 44).
* IDF1 pairs each label with the person it is with most, so a label that follows the wrong person all along counts as right; the credit column shows how much of IDF1 comes from such wrong names (see Stage 15b).
* Plain chained has the fewest identity switches because it never changes a name once given (no re-anchoring): a wrong name stays wrong for the whole time on screen. Fewer switches there do not mean more right names (compare frame accuracy).
* Compute: 0.7 h summed over the 4 match jobs.

## Phase 3 summary (chained mode, AI only)

**The task.** The system names every player who comes back into the camera view, for a whole match, using only its own earlier answers (nobody corrects it). Each answer is judged against the truth (chained top-1 on re-entries). Tracking data only, positions only while a player is on screen, nothing after the decision.

**Starting point (Stage 13, 12 development matches).** The final Phase 2 AI only model gets 93.9% per decision when its earlier answers are true, but run chained on its own answers it got only 11.8% (plain) and 21.3% with team re-anchoring (re-matching each team's visible players to their learned roles once a second). One wrong name spreads: later decisions build on it.

**What each stage did** (chained top-1 on re-entries; fixed decision rule: 95% whole-match CI above 0, a gain in all 3 seeds, and guards):

| Stage | Idea | Result | Kept? |
| :--- | :--- | :--- | :--- |
| 13 | Chained baseline; team re-anchoring | plain 11.8%, re-anchoring 21.3% (12 matches) | re-anchoring becomes the baseline |
| 14 | Learned wrong-name checker (C1 gate, C2 re-match, C3 patience) | best C1 25.1% (+3.78, CI +0.01 to +7.93, Holm p 0.149) | no |
| 14b | C1 gate on 12 new matches | 27.7% vs 30.0% (-2.29) | no (not confirmed) |
| 15 | Line-up roles from the roster: (a) ranker inputs, (b) re-anchoring to zones, (c) both | (b) 53.8% (+24.4, CI +20.3 to +28.4), but IDF1 lower | no by the rule then (IDF1 guard) |
| 15b | (b) on 12 new matches; guard changed to frame accuracy and identity switches (IDF1 rewards consistently wrong names) | 26.2% -> 53.8% (+27.6, CI +22.8 to +32.3, all seeds) | **yes: (b) is the system** |
| 16 | Deferred decisions (wait when unsure) | +0.04 (CI -0.61 to +0.67), 36 matches | no |
| 17 | Steadier re-anchoring (position window, patience, protect confident names) | +0.06 (CI -0.33 to +0.45), 36 matches | no |
| 18 | Training in chained conditions | skipped (see future work) | - |
| 19 | Final locked test, 4 never-used matches, run once | (b) 55.8%, plain re-anchoring 31.2%, plain 11.9% | reported |

**Final locked numbers (seed 42).** (b) re-anchoring to roster zones: chained top-1 55.8%, frame accuracy 55.9%, 2104 identity switches per match, IDF1 58.4%. Against plain team re-anchoring: +24.56 points (whole-match 95% CI +15.16 to +35.71, seeds +24.56 / +25.96 / +24.44). With only 4 matches the intervals are wide; the 36-match development result (53.9%) is the more precise estimate.

**The limit of position-only data** (Stage 16 error breakdown, (b), 36 matches): 44.9% of on-screen rows still carry a wrong name. 83% of those wrong rows are names swapped among players who are all on screen (two-player swaps 24.8%, longer cycles 58.5%); only 16.7% are names whose owner is off screen. The roster zones cannot tell these players apart: a wrong name is on average 0.97 zone spreads from its zone, a right name 0.81, and the true owner's zone is closer in only 20-32% of wrong rows. Half of the wrong time starts with re-anchoring breaking a right name, half with a wrong entry decision; two out of three re-anchoring fixes are wrong again within 2 minutes. Stages 16 and 17 (waiting, steadier moves) did not change this. Players of the same team who share an area look the same in positions alone.

**Future work.**

* Training in chained conditions (the skipped Stage 18): train the ranker on histories built from its own answers, with inputs that say how reliable a history is.
* Information beyond positions: shirt numbers or appearance from the broadcast video would separate team-mates who stand in the same area, which positions cannot.
