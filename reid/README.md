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

Requirements: the packages in `requirements-export.txt` (numpy, pyarrow, matplotlib). No new
dependencies.

## Files

| File | What it does |
| --- | --- |
| `data.py` | Loads the export. Builds the **test view**, which shows only players inside the camera, with anonymous track numbers and no names, shirts, slots or IDs. Also builds the separate **answer key**. |
| `model.py` | The pitch grid, the heatmaps, the quick-match rule, `predict_reentry` (the heatmap model), the baselines and the pipeline. |
| `replay.py` | Walks the match frame by frame and calls a predictor on every re-entry, using only the past. |
| `evaluate.py` | Runs every method in both team settings, scores them and writes the tables. |
| `plots.py` | The report plots. |
| `tests/test_reid.py` | Unit tests. |
