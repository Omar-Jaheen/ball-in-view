# reid v1: who is the player coming back into the camera?

When a player re-enters the synthetic camera, these scripts guess who he is from where he enters and
what the camera has shown before. The method, the results and the edge cases are in
[REPORT.md](REPORT.md).

## Rerun everything

Run all commands from the repository root (`D:\ball-in-view`).

**1. Make sure the export exists** for match 3812, period 1. Run this only if `exports/3812/` is
missing; it takes about 75 seconds:

```powershell
python -m app.export_camera --match 3812 --period 1
```

**2. Run the experiment.** It loads the export, builds the hidden-identity test view, trains the
heatmaps, replays the test part and scores every method. It takes about 20 seconds and writes:

- `reid/results/results.json`: every number, in a machine-readable form.
- `reid/results/tables.md`: the same numbers as tables.
- `reid/plots/*.png`: the plots.

```powershell
python -m reid.evaluate
```

Options:

- `--export-dir <folder>`: read the export from another folder.
- `--results-dir <folder>`, `--plots-dir <folder>`: write the outputs somewhere else.
- `--no-plots`: tables only.

**3. Run the unit tests:**

```powershell
python -m unittest discover -s reid/tests -t .
```

Requirements: the packages in `requirements-export.txt` (numpy, pyarrow, matplotlib). V2 also
needs scipy, for the Hungarian algorithm: `python -m pip install scipy`.

## V2

[REPORT_V2.md](REPORT_V2.md) compares V1 and V2. V1's code is unchanged and still runs with the
command above.

**4. Run V2.** It takes about one minute and does three things:

1. Tunes V2 on validation only. Heatmaps come from frames 0–60 % of the half, and the practice
   re-entries are in frames 60–70 %.
2. Rebuilds the heatmaps on frames 0–70 % and runs every method once on the test part (the last
   30 %), in both team settings and both scoring modes.
3. Re-runs V1 with its own code and checks that V1 gives the same answers.

It writes:

- `reid/results/v2_summary.json`: the key numbers for the presentation.
- `reid/results/v2_tables.md`: all the tables.
- `reid/results/v2_tuning_grid.csv`: every validation setting that was tried, with its score.
- `reid/plots/v2/*.png`: the V2 plots.

```powershell
python -m reid.v2.evaluate
```

It takes the same options as the V1 command (`--export-dir`, `--results-dir`, `--plots-dir`,
`--no-plots`).

| File | What it does |
| --- | --- |
| `v2/model.py` | The V2 formulas: closeness, heatmap weight, V2 score, the better quick match, and the group (Hungarian) assignment. |
| `v2/replay.py` | All methods, including the "one fix at a time" ablations; group entries; independent and chained scoring. |
| `v2/tune.py` | The validation set and the grid search. It never reads past 70 % of the half. |
| `v2/evaluate.py` | V1 vs V2 on the test part: tables and `v2_summary.json`. |
| `v2/plots.py` | The V2 plots. |
| `tests/test_reid_v2.py` | V2 unit tests. The V1 tests stay in `tests/test_reid.py`. |

## V3

[REPORT_V3.md](REPORT_V3.md) compares V2 and V3. V1 and V2 are unchanged and still run with the
commands above.

**5. Run V3.** It takes about one minute and does four things:

1. Re-runs V2's tuning, which gives the same settings as before.
2. Tunes V3's new settings on validation only (frames 0–60 % build the heatmaps, the practice
   re-entries are in frames 60–70 %).
3. Rebuilds the heatmaps on frames 0–70 % and scores every method once on the test part, with
   independent scoring, in both team settings.
4. Checks that V3's code with t_cap = 0 and absolute heatmaps gives V2's answers, and that V1
   gives the same answers as before.

It writes:

- `reid/results/v3_summary.json`: the key numbers.
- `reid/results/v3_tables.md`: all the tables.
- `reid/results/v3_tuning_grid.csv`: every validation setting tried, with its score.
- `reid/plots/v3/*.png`: the V3 plots.

```powershell
python -m reid.v3.evaluate
```

It takes the same options as the V1 and V2 commands.

| File | What it does |
| --- | --- |
| `v3/state.py` | The frame walker shared by training and test: exits, exit velocity, the team picture and team centres. |
| `v3/model.py` | Fix A (predicted point = exit + velocity × τ) and fix B (relative heatmaps); the V3 score and quick match. |
| `v3/replay.py` | Collects the test events once, scores each method, trains the relative heatmaps. |
| `v3/tune.py` | The validation set and the searches. It never reads past 70 % of the half. |
| `v3/evaluate.py` | V2 vs V3 on the test part: tables, checks and `v3_summary.json`. |
| `v3/plots.py` | The V3 plots. |
| `tests/test_reid_v3.py` | V3 unit tests. |

## Camera fix and V4

[REPORT_V4.md](REPORT_V4.md) explains the camera fix, V1–V3 before vs after it, and V4 (the
partner model).

**The camera fix** is one small change in `app/data_source.py`: when the smoothed ball is missing,
the camera now uses the first valid point in PFF's raw `balls` list. Since the fix:

- `exports/3812/` holds the **fixed-camera** export, made with
  `python -m app.export_camera --match 3812 --period 1`.
- The old **frozen-camera** export is kept in `exports/3812_frozen/`.
- The V1–V3 results in `reid/results/` (results.json, v2_summary.json, v3_summary.json) are the
  frozen-camera numbers. Rerun them with `--export-dir exports/3812_frozen`.

**6. Run V4.** It takes about 1.5 minutes and does three things:

1. Re-runs V1–V3 on the fixed camera with their old settings, plus V3 re-tuned on the new
   practice part.
2. Tunes V4 on validation and runs it on the test, together with the extra rows (teammates only,
   opponents only, free pick).
3. Runs V4 in chained mode.

It writes:

- `reid/results/v4_summary.json`, `v4_tables.md` and `v4_tuning_grid.csv`;
- `reid/plots/v4/*.png`.

```powershell
python -m reid.v4.evaluate
```

| File | What it does |
| --- | --- |
| `v4/partner.py` | The partner model: who is on camera with whom, where each player stands relative to each partner, and the partner clue. |
| `v4/replay.py` | V4's pipeline (V3 + partner clue) in independent or chained scoring. |
| `v4/tune.py` | Validation set and search for the partner settings. It never reads past 70 % of the half. |
| `v4/evaluate.py` | Camera before/after numbers, V1–V3 re-run, V4 and its variants, V4 chained. |
| `v4/plots.py` | The V4 plots. |
| `tests/test_reid_v4.py` | V4 unit tests. The camera-fix test is `tests/test_raw_ball_list.py` (repository root). |

## V4.1 and V4.2

[REPORT_V4_1_2.md](REPORT_V4_1_2.md) compares V3, V4, V4.1 (V4's partner clue with a time gate,
the 5 nearest voters and an agreement rule) and V4.2 (a zone-company clue). The diagnostics behind
them are in [DIAG_PARTNER.md](DIAG_PARTNER.md); run those with `python -m reid.v4.diagnose`.

**7. Run V4.1 and V4.2.** It takes about 1.5 minutes. It tunes both versions on validation, then
runs random, last seen, V1, V3, V4, V4.1 and V4.2 on the validation part and on the test part, and
writes the worked examples.

It writes `reid/results/v4_1_2_summary.json`, `v4_1_2_tables.md`, `v4_1_2_tuning_grid.csv` and
`v4_1_2_examples.md`, and the plots in `reid/plots/v4_1_2/`.

```powershell
python -m reid.v41.evaluate
```

| File | What it does |
| --- | --- |
| `v41/core.py` | Shared by both: the time gate, the agreement rule, and the replay (V3 + u × agreement × clue). |
| `v41/clue.py` | V4.1's clue: V4's partner maps, the 5 nearest voters. |
| `v42/company.py` | V4.2's zone-company tables and clue. |
| `v41/tune.py` | Validation tuning for both versions. |
| `v41/evaluate.py`, `v41/examples.py`, `v41/plots.py` | The comparison, the worked examples and the plots. |
| `tests/test_reid_v41.py` | Unit tests for V4.1 and V4.2. |

## V4.3

[REPORT_V4_3.md](REPORT_V4_3.md) adds football structure on top of V4.2:
- roles (lane and line) and structural partners (flank triangle, line neighbours, direct
  opponents), all learned from tracking;
- an order check (who is usually left of / ahead of whom);
- a crowd factor (penalty area or a crowded spot).

**8. Run V4.3.** It takes about 2 minutes. It learns the structure, tunes V4.3 and three ablations
built on V4.2 (structural voters only, order check, crowd factor) on validation, then runs every row
on the validation part and on the test part.

It writes `reid/results/v4_3_summary.json`, `v4_3_tables.md`, `v4_3_tuning_grid.csv` and
`v4_3_examples.md`, and the plots in `reid/plots/v4_3/`.

```powershell
python -m reid.v43.evaluate
```

| File | What it does |
| --- | --- |
| `v43/structure.py` | Learns roles (lines, lanes, goalkeeper), pair statistics (together, offset spread, order) and structural partners. |
| `v43/clue.py` | The V4.3 clue (structural voters, company + order, crowd) and the V4.2-based ablations. |
| `v43/evaluate.py`, `v43/examples.py`, `v43/plots.py` | Tuning, the comparison, the worked examples and the plots. |
| `tests/test_reid_v43.py` | Unit tests for V4.3. |

## V4.4 and the failure report

[REPORT_V4_4.md](REPORT_V4_4.md) covers V4.4: V4.3's structure with four scoring fixes (compare
instead of reward, one time gate for everyone, a small weight, a better order check), plus an
empty-slot variant. It also gives 95 % bootstrap confidence intervals and a report of the biggest
failures by scenario.

**9. Run V4.4.** It takes about 1.5 minutes and writes `reid/results/v4_4_summary.json`,
`v4_4_tables.md` (which includes the failure report) and `v4_4_tuning_grid.csv`, and the plots in
`reid/plots/v4_4/`.

```powershell
python -m reid.v44.evaluate
```

| File | What it does |
| --- | --- |
| `v44/model.py` | V4.4 scoring (centring, one gate, small weight / near-tie), the better order check, the empty-slot clue, and the replay. |
| `v44/tune.py` | Vectorised validation tuning. |
| `v44/evaluate.py` | All rows, bootstrap confidence intervals, significance. |
| `v44/failures.py` | Scenario tags (tracking only) and the failure table. |
| `v44/plots.py` | The plots, including the Aké worked example. |
| `tests/test_reid_v44.py` | Unit tests for V4.4. |

## V4.5: four quick additions and chained baselines (Run A)

[REPORT_V4_5.md](REPORT_V4_5.md) covers V4.5 = V4.4 + four additions (left together, departure
memory, a tighter empty slot, a goalkeeper rule), each tested alone and all together, plus V4.4 and
V4.5 in chained mode.

**10. Run V4.5.** It takes about 1.5 minutes and writes `reid/results/v4_5_summary.json`,
`v4_5_tables.md` and `v4_5_tuning_grid.csv`, and the plots in `reid/plots/v4_5/`. The export is
read from `exports/3812`, or from `D:/ball-in-view/exports/3812` when run from a worktree.

```powershell
python -m reid.v45.evaluate
```

Unit tests (the slow check that V4.4 is still 89.0 % needs `REID_SLOW=1`):

```powershell
python -m pytest reid/tests/test_reid_v45.py
```

| File | What it does |
| --- | --- |
| `v45/model.py` | The four additions, the departure memory, the joint naming with the "left together" bonus, and one replay for independent and chained mode. |
| `v45/tune.py` | Validation tuning, one addition at a time on top of V4.4. |
| `v45/evaluate.py` | All rows, confidence intervals, significance, the scenario table and the chained baselines. |
| `v45/plots.py` | The plots and the worked examples. |
| `tests/test_reid_v45.py` | Unit tests for V4.5. |

## V5: goalkeeper filter, zone partners and a stable chained metric

[REPORT_V5.md](REPORT_V5.md) covers V5 = V4.4 + two parts, each tested alone and together, and a
chained test that resets every name to the truth every 2 minutes:

- a goalkeeper filter: a keeper far from his learned area is removed from the candidates;
- zone partners: each player's partners are learned per zone of the pitch.

**11. Run V5.** It takes about 1.5 minutes and writes:
- `reid/results/v5_summary.json`, `v5_tables.md` and `v5_tuning_grid.csv`;
- the plots in `reid/plots/v5/`;
- `reid/results/v5_switch_events.json`: the 4 checks at the presentation's three events, written
  by the second command.

```powershell
python -m reid.v5.evaluate
```

```powershell
python -m reid.v5.switch_events
```

Unit tests (the slow checks need `REID_SLOW=1`):

```powershell
python -m pytest reid/tests/test_reid_v5.py
```

| File | What it does |
| --- | --- |
| `v5/model.py` | The goalkeeper filter, the zone-partner model and clue, and one replay for independent, chained and segment-reset modes. |
| `v5/evaluate.py` | Validation tuning, all rows, confidence intervals, significance, scenarios and the stable chained metric. |
| `v5/plots.py` | The five plots, Blind's zone partners and the worked examples. |
| `v5/switch_events.py` | The 4 switch checks for the three slide events, for V4.4 and V5. |
| `tests/test_reid_v5.py` | Unit tests for V5. |

## Run B: re-checking names over time, injected errors, and which evidence works best

[REPORT_RECHECK.md](REPORT_RECHECK.md) covers:
- BASE = V4.4 + the goalkeeper filter (89.4 % independent top-1);
- the re-checks R1–R4 built on BASE, using evidence E1–E9 collected over a few seconds;
- a chained test with names reset to the truth every 2 minutes, from 4 start offsets;
- the paper test with injected name errors;
- which evidence works best ("each alone" and "all minus one").

**12. Run B.** On 16 cores it takes about an hour. It tunes everything on validation, then runs the
test part once. It writes:
- `reid/results/recheck_summary.json`, `recheck_injection.json`, `recheck_evidence.json` and
  `recheck_tuning_rows.json`;
- the plots in `reid/plots/recheck/`.

The two optional arguments are files for the tuning result and the raw test results. With them,
summaries and plots can be rebuilt without running the test again.

```powershell
python -m reid.recheck.evaluate
```

Unit tests (the slow checks need `REID_SLOW=1`):

```powershell
python -m pytest reid/tests/test_reid_recheck.py
```

| File | What it does |
| --- | --- |
| `recheck/learn.py` | Everything learned from training frames: heatmaps, company lift, zone partners for E9, movement fingerprints for E8, role slots, keeper areas. |
| `recheck/engine.py` | BASE naming at the entry, the evidence E1–E9 collected every 5 frames, the re-checks R0–R4, and segment-reset chained runs. |
| `recheck/tune.py` | Validation tuning: R1's window and weights, the E8 and E9 options, R2's own weights and margin, and R3 and R4. |
| `recheck/trials.py` | The injected-error paper test (parallel), and the parallel chained runs. |
| `recheck/evaluate.py` | The BASE check, the test run, summaries, and the evidence study. |
| `recheck/plots.py` | The six plots and the worked examples. |
| `tests/test_reid_recheck.py` | Unit tests for Run B. |

## Wrong-name detector: a standalone re-check test

[REPORT_DETECTOR.md](REPORT_DETECTOR.md) answers one question: with all names correct except ONE
injected wrong name, how often and how fast does a check every second notice it, and how many false
alarms does it raise? It covers the four methods D1–D4 and the clues E2–E9, with breakdowns by
distance, role pair, crowding and team.

**13. Run the detector.** It takes about 10 minutes. It tunes on validation, runs the test part
once, and writes:
- `reid/results/detector_summary.json` and `detector_evidence.json`;
- the plots in `reid/plots/detector/`.

```powershell
python -m reid.detector.evaluate
```

```powershell
python -m pytest reid/tests/test_reid_detector.py
```

| File | What it does |
| --- | --- |
| `detector/cache.py` | The clues of every on-screen player for every team name, once per second, using only the past. |
| `detector/detect.py` | The methods D1–D4, the injected-error trials, false alarms, and the summaries. |
| `detector/evaluate.py` | Validation tuning, the test run, the breakdowns, the clue study and the worked examples. |
| `detector/plots.py` | The six plots. |
| `tests/test_reid_detector.py` | Unit tests for the detector. |

## Detector v2: the learned formation as a clue (E10)

[REPORT_DETECTOR2.md](REPORT_DETECTOR2.md) adds V4.3's learned formation as a clue, relearned from
the first 60 % of the half:
- **E10a:** each player's line and lane;
- **E10b:** the stable left/right and ahead/behind order of teammates.

It compares D3-old, D3-clean (E2 + E7), D3 + E10, D2 + E10 and E10 alone, and shows each clue
alone on all four tests.

**14. Run detector v2.** It takes about 30 minutes. It writes
`reid/results/detector2_summary.json` and the plots in `reid/plots/detector2/`.

```powershell
python -m reid.detector2.evaluate2
```

```powershell
python -m pytest reid/tests/test_reid_detector2.py
```

| File | What it does |
| --- | --- |
| `detector2/formation.py` | E10: line and lane, the pairwise order learned from training, and the stable-pair filter. |
| `detector2/cache2.py` | The detector's clue tables plus each player's seen line/lane and each pair's order over the window. |
| `detector2/detect2.py` | D1–D4 with E10 (D2 also compares the two players' order). |
| `detector2/evaluate2.py` | Tuning, the test run, the clue-alone table, the stability table and the examples. |
| `detector2/plots2.py` | The six plots. |
| `tests/test_reid_detector2.py` | Unit tests for detector v2. |

## Files

| File | What it does |
| --- | --- |
| `data.py` | Loads the export. Builds the **test view**, which shows only players inside the camera, with anonymous track numbers and no names, shirts, slots or IDs. Also builds the separate **answer key**. |
| `model.py` | The pitch grid, the heatmaps, the quick-match rule, `predict_reentry` (the heatmap model), the baselines and the pipeline. |
| `replay.py` | Walks the match frame by frame and calls a predictor on every re-entry, using only the past. |
| `evaluate.py` | Runs every method in both team settings, scores them and writes the tables. |
| `plots.py` | The report plots. |
| `tests/test_reid.py` | Unit tests. |
