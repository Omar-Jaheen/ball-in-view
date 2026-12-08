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

Entries where even the oracle could not answer (the true number was not a candidate): {'sub_first': 30, 're_entry': 23}.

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
