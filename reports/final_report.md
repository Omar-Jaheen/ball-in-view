# Recognising football players when they come back into the camera view

*Final report, Phases 1 and 2. Player re-identification on a simulated broadcast camera, FIFA World Cup 2022 tracking data, 16 matches. Every number is computed from the stored results by `python -m app.reid final-report`; the full technical record is in `reports/summary.md` (Phase 1) and `reports/phase2.md` (Phase 2).*

## In short

* **The task.** When a footballer comes back into the camera view, he gets a new display number. We predict who he really is (one of his team's players on the pitch), using only where players were while the camera could see them.
* **The final artificial intelligence only model** (a learning model that uses only what the camera saw) names the right player first **93.9%** of the time on 4 matches that were locked away for the whole project and tested once (18,775 re-entries). The Phase 1 version of the same model reached 88.5%, and the classical method (Kalman filter + Hungarian algorithm) 87.7%. The gain of **+5.43 points** is clear (95% confidence interval +4.76 to +6.14).
* **The hardest cases improved most:** players out of view for more than 30 seconds 81% (Phase 1 model 69%), and three or more team-mates entering together 73% (65%).
* **The gain comes from the inputs, not the learning method:** four different learning methods all reach 93.6% to 94.0%. The hybrid model, which also gets the Kalman filter's prediction, is no better than the artificial intelligence only model (93.8%).
* **With realistic camera noise**, a model trained on perfect data drops to 73.2%; trained with similar noise it keeps **90.7%**.
* **Main caveat:** each decision is judged knowing the true identities of earlier players. Run over a whole match on its own earlier answers, a system's accuracy fell to 12 to 33% in Phase 1 (section 8).

## 1. The task and the data

The data are tracking positions (from the data provider PFF FC) of all 22 players and the ball, about 30 times a second (29.97), from the FIFA World Cup 2022. A simulated broadcast camera (a 60 degree triangle aimed at the ball) decides who is visible. When a player re-enters the view, the system must say which of his team's currently unseen players he is. Positions of players outside the view are never used (tests that delete them give identical results).

* **12 development matches** were used for all design and tuning, with five-fold cross-validation grouped by match (a match is never in both training and testing).
* **4 locked test matches** (3824 Switzerland against Cameroon, 3825 Uruguay against South Korea, 3826 Portugal against Ghana, 3827 Brazil against Serbia) were locked in code, never looked at, and tested once at the end. Their 8 teams never appear in the development matches.
* **Measure:** the share of re-entries where the model's first guess is the right player. Every comparison uses the same re-entries, three random seeds, a 95% confidence interval from a block bootstrap (resampling 5-minute blocks of play), the McNemar test, and the Holm correction for testing several comparisons at once. A difference is called **clear** when the interval excludes zero and the corrected p-value is below 0.05.

Two kinds of learning model are compared throughout. **The artificial intelligence only model** learns only from what the camera saw: where each candidate was last seen and how he was moving, the shape of the visible team, timing and the ball. **The hybrid model** gets the same inputs plus the prediction of a Kalman filter (a physics-style motion model), and leaves out five reachability inputs that the filter already covers. The artificial intelligence only model is the main result; the hybrid model is a secondary comparison.

## 2. Phase 1 (Stages 1 to 7): first methods

Phase 1 used 3 matches (13,359 re-entries, each match tested by a model trained on the other two), so its numbers are not directly comparable with the 12- and 4-match results below. Guessing at random among the possible players was right 26.4% of the time; picking the player last seen closest to the entry point 79.4%; the Kalman filter with the Hungarian algorithm (which assigns players entering together jointly) 86.9%; the first artificial intelligence only model (XGBoost, a library of boosted decision trees) 87.0%; the first hybrid model 88.9%.

When a system runs through a whole match on its own earlier answers (chained mode), one mistake swaps two players' names for good, and accuracy fell to 12.4%; the best repair tried in Stage 7 (re-anchoring identities from the team's formation) reached 32.9%. Phase 2 therefore focused on getting each single decision right.

## 3. Phase 2: improving the learning models step by step

On the 12 development matches, the Phase 1 models started at 87.6% (artificial intelligence only) and 89.4% (hybrid). Each change was compared with the best model so far and kept only under a rule fixed in advance: a clear overall gain, no clear loss for any time out of view or group size, and a gain with all three seeds. Each kept new input then got one confirming re-tuning of the model settings; none gave a clear further gain, so the earlier settings stayed.

| Stage | Change | Artificial intelligence only (points) | Hybrid (points) |
| :--- | :--- | ---: | ---: |
| 9a | **Ranking objective**: train the model to rank all candidates of an entry, not to judge pairs | +2.25, **kept** | +1.08, **kept** |
| 9a extension | **Larger settings grid**: more tree depths and learning settings | +0.02, not kept | +0.04, not kept |
| 9b-1 | **Reachability**: could the candidate have run to the entry point in the time? | +0.32, **kept** | +0.06, not kept |
| 9b-2 | **Direction and recency**: was the candidate heading there; who left most recently? | +0.66, **kept** | +0.49, **kept** |
| 9b-4 | **Speed profile**: each player's typical and top running speed | +0.08, not kept | +0.16, not kept |
| 9b-3 | **Team shape and holes**: which gap in the visible team formation the entry fills | +1.68, **kept** | +1.57, **kept** |
| 9b-5 | **Role by game phase**: each player's usual position for the ball's area | +0.08, not kept | +0.11, not kept |
| 9b-6 | **Recent role**: each player's position in the team over the last 5 minutes | +0.31, **kept** | +0.22, **kept** |
| 9b-7 | **Motion to slot**: a blend of motion prediction and formation slot | −0.01, not kept | +0.08, not kept |
| 9b-8 | **Group consistency**: players entering together judged as a group | −0.13, not kept; clear loss for group entries (−0.79) | −0.02, not kept |

Five kinds of change were kept for the artificial intelligence only model (reachability only for this model), taking it from 87.6% to **92.8%**; the hybrid model went from 89.4% to 92.8%. The largest single gains came from ranking all candidates together and from the team's shape (which gap in the visible formation the entering player fills). The other ideas (speed, role by game phase, motion blends, a larger settings grid) gave small gains that were not clear, and judging group entries jointly made them clearly worse for the artificial intelligence only model.

![Figure 1](figures/final/1_accuracy_by_stage.png)

## 4. Which learning method? (Stage 10)

The same inputs were given to four learning methods: XGBoost, LightGBM and CatBoost (three libraries that combine hundreds of small decision trees) and a small neural network that looks at all candidates of an entry together. Each was tuned with nested cross-validation on the development matches. Compared with XGBoost, for the artificial intelligence only model: LightGBM −0.05 points (tied), CatBoost −0.21 points (clearly worse), the neural network −0.34 points (clearly worse); for the hybrid model: LightGBM +0.03 points (tied), CatBoost −0.12 points (tied), the neural network −0.32 points (clearly worse). XGBoost was best or tied, so it stayed the main model; all four were still taken to the final test, as fixed in advance.

## 5. What the model relies on, and realistic camera noise (Stage 10b)

**Inputs.** For the artificial intelligence only model, where each candidate was last seen and how he was moving carries 56% of the model's total importance (measured with Shapley values), the team's shape and roles 23%, and the camera's geometry 8%. Removing the last-seen and motion inputs costs −8.39 points; removing all camera geometry only −0.57, and the ball −0.20. The hybrid model relies mostly on the Kalman filter (46%).

**Noise.** The simulation is perfect: exact camera, exact positions, every frame. A real broadcast is not. Each kind of error was added on its own to the development matches. Errors in the camera's corners, its viewing angle and missing frames cost little; errors in player positions cost most: with positions off by 1 metre, a model trained on clean data falls from 92.8% to 74.1%, but trained with the same noise it keeps 89.8%. With all errors at once ("moderate" noise) a noise-trained model reached 89.5% on the development matches.

## 6. The final test on four locked matches (Stage 11)

Before the locked matches were read, everything was fixed and written down: the models and their settings (the setting chosen most often in Stage 10), the 14 comparisons with one Holm correction over all of them, and a separate family of 2 noise comparisons. All models were trained on the 12 development matches with three seeds, their files frozen with checksums, and a full rehearsal on development matches reproduced every earlier result exactly. The locked matches were then answered once. For a fair comparison, the Phase 1 models were retrained on the same 12 development matches (with their own Phase 1 inputs and settings, one seed), and the Kalman filter was tuned on the same matches.

**Table 1.** Locked matches, 18,775 re-entries. "First guess" and "first three": share of re-entries where the right player is the first guess, or among the first three. Comparisons in points with 95% confidence intervals, Holm-corrected over the 14 comparisons; every comparison with the Phase 1 model is a clear gain.

| Model | Learning method | First guess % | First three % | Compared with Phase 1 model | Compared with XGBoost |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Artificial intelligence only** | XGBoost (final model) | 93.9 | 99.0 | +5.43 (+4.76 to +6.14) | - |
|  | LightGBM | 94.0 | 99.0 | +5.54 (+4.85 to +6.25) | +0.11, not clear |
|  | CatBoost | 93.8 | 99.0 | +5.32 (+4.63 to +6.02) | −0.11, not clear |
|  | Neural network | 93.6 | 98.9 | +5.10 (+4.47 to +5.81) | −0.33, not clear |
|  | Phase 1 model (Stage 7) | 88.5 | 98.3 | - | - |
| **Hybrid** | XGBoost (final model) | 93.8 | 99.0 | +3.76 (+3.26 to +4.28) | - |
|  | LightGBM | 94.0 | 99.0 | +3.97 (+3.47 to +4.48) | +0.21, not clear |
|  | CatBoost | 93.7 | 99.0 | +3.72 (+3.25 to +4.21) | −0.04, not clear |
|  | Neural network | 93.7 | 99.0 | +3.71 (+3.20 to +4.25) | −0.05, not clear |
|  | Phase 1 model (Stage 7) | 90.0 | 98.5 | - | - |
| - | Kalman filter + Hungarian algorithm | 87.7 | 97.5 | - | - |

All eight new models are clearly better than the Phase 1 model of the same kind, with all three seeds; no learning method is clearly different from XGBoost. The final artificial intelligence only model is right first 93.9% of the time and within its first three guesses 99.0%. Per match it ranges from 92.4% to 94.8%. The locked result is slightly above the development estimate (92.8%); the locked matches were never used for any decision, so the difference reflects the matches themselves (single matches differ by about 2 points).

![Figure 2](figures/final/2_time_out_of_view.png)

![Figure 3](figures/final/3_group_size.png)

For the artificial intelligence only model, no time out of view and no group size got worse; the gain grows with the time out of view, from +1.86 points at 1 to 5 seconds to +14.19 at 30 to 60 seconds. Three or more players entering together remain the hardest case (73.0%).

**Realistic camera noise.** The locked matches were also tested once with the "moderate" noise of Stage 10b (camera corners off by about 2 metres, viewing angle by 2 degrees, positions by 1 metre, 10% of frames missing; fixed noise seed).

**Table 2.** First guess correct (%), XGBoost, locked matches. Holm correction over these 2 comparisons.

| Model | Clean model, clean data | Clean model, noisy data | Noise-trained model, noisy data | Gain from noise training (points) | 95% confidence interval |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Artificial intelligence only | 93.9 | 73.2 | **90.7** | +17.51, clear | +16.77 to +18.25 |
| Hybrid | 93.8 | 53.1 | **90.8** | +37.72, clear | +36.72 to +38.83 |

![Figure 4](figures/final/4_noise.png)

A model trained only on perfect data is fragile: the hybrid model falls to 53.1%, most likely because it relies heavily on the Kalman filter, which was set up for precise positions. Trained with the same kind of noise, both models stay above 90%.

**Checks.** With all out-of-view positions deleted, every input of every model was identical on all 4 locked matches (passed); the noisy matches kept the same re-entries and answers; all 32 frozen model files matched their checksums.

## 7. What to expect on a new match

* **Clean tracking data** (as in this study): about **93 to 94%** first guess correct with the final artificial intelligence only model (93.9% on the locked matches, 92.4% to 94.8% per match).
* **Realistic broadcast data** with the noise-trained model: about **90 to 91%** (90.7%).
* **A clean-trained model meeting noisy data:** about **73%** (73.2%; the hybrid model only 53.1%). Train with noise whenever the data are not perfect.
* The noise-trained model was **not tested on clean data**, so its accuracy there is unknown.
* All of these judge each decision on its own, knowing the true identities of earlier players. A system running through a whole match on its own answers would be much less accurate (section 8).

## 8. Limitations

* **Each decision is judged on its own (true history).** The model is always told who the other players really are. Run over a whole match on its own earlier answers, mistakes carry forward; in Phase 1 this lowered accuracy to 12.4% (32.9% with the best repair). Phase 2 did not work on this mode.
* **Simulated camera.** The camera is a perfect triangle aimed at the ball, and the tracking positions are very precise. The noise test imitates real errors but is still a simulation, not real broadcast footage (no zoom, cuts, replays or occlusions).
* **Entries are not split by detection misses.** Every re-entry here happens at the edge of the simulated view. In real video, many re-entries come from a detector briefly missing a player who is still on screen; these were not modelled or scored separately (the dropped-frame noise removes frames but keeps the same entries).
* **16 matches only**, all from the group stage of one tournament (12 for development, 4 for the final test). Other teams, competitions or styles of play may give different results.
* **Positions only.** No appearance (shirt number, kit, body shape) is used, and the team of the entering player is taken as known. The statistics treat 5-minute blocks of play as independent; the Phase 1 models have one seed.

## 9. Future work

* Test on real broadcast footage with a player detector, including entries caused by detection misses.
* Add appearance (shirt number recognition) to re-anchor identities, and return to chained mode.
* Assign players entering together jointly with a learned score, and train with noise as the default.

## 10. How to reproduce

All commands run inside `.venv` on the branch `youssef/reid-improvements`; the stored results are in `reports/phase2/` and `reports/stage7/` (not committed: they contain row-level licensed data).

* Phase 1: `python -m app.reid report`, `python -m app.reid improve`.
* Phase 2: one command per stage (`errors`, `ranking`, `compare-features`, `compare-models`, `noise-check`, `final-test`; see `reports/phase2.md`), then `python -m app.reid phase2-report`.
* This report: `python -m app.reid final-report`.
