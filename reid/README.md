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

## Files

| File | What it does |
| --- | --- |
| `data.py` | Loads the export. Builds the **test view**, which shows only players inside the camera, with anonymous track numbers and no names, shirts, slots or IDs. Also builds the separate **answer key**. |
| `model.py` | The pitch grid, the heatmaps, the quick-match rule, `predict_reentry` (the heatmap model), the baselines and the pipeline. |
| `replay.py` | Walks the match frame by frame and calls a predictor on every re-entry, using only the past. |
| `evaluate.py` | Runs every method in both team settings, scores them and writes the tables. |
| `plots.py` | The report plots. |
| `tests/test_reid.py` | Unit tests. |
