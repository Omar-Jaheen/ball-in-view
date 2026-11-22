# Camera export files: what they are and how to generate them

The export files are **not stored in this repository**. They are large (a period-1 `players.csv` is
about 262 MB), derived from licensed PFF FC tracking data, and git-ignored under `exports/`. This file is in the repository instead. Anyone with
the same match data can regenerate them exactly with the steps below. Detailed column-by-column
reference: [docs/export_camera.md](docs/export_camera.md).

## 1. Prerequisites

* Python 3.10+ (tested with 3.14) and Git.
* Node.js 20.19+ or 22.12+, only if you want to run the web app or the frontend agreement check.
* About 40 MB free disk for a period-1 export without CSV, about 320 MB with `--csv`
  (a whole-match export is roughly twice that).

```powershell
git clone https://github.com/Omar-Jaheen/ball-in-view.git
Set-Location ball-in-view
git checkout zeyad/player-camera-export
python -m pip install -r requirements-export.txt
```

`requirements-export.txt` installs numpy, pandas, pyarrow and matplotlib. The replay app itself needs
only the Python standard library.

## 2. Put the match data in the data folder

Create a folder named `World Cup 2022 Data` in the repository root (next to `README.md`) and put the
PFF `FIFA World Cup 2022` folder inside it. For match 3812 (Senegal vs Netherlands, 21 Nov 2022) these
four files are needed, with exactly these names:

```text
ball-in-view/
└── World Cup 2022 Data/
    └── FIFA World Cup 2022/
        ├── Metadata/3812.json
        ├── Rosters/3812.json
        ├── Event Data/3812.json             (used by the web app's event markers)
        └── Tracking Data/3812.jsonl.bz2     (about 48.5 MB, keep it compressed)
```

Alternatives:

* The three supplied ZIP archives (`FIFA World Cup 2022-…-001.zip`, `-002.zip`, `-003.zip`) can be put
  directly in `World Cup 2022 Data/` instead of the extracted folder. They are read without extracting.
* The full dataset (all 64 matches) can stay where it is; point to it with `--data-dir`, for example
  `--data-dir "Z:\GP\Task 2 - match sim\data\raw"`, or set `$env:SOCCER_DATA_DIR`.

`World Cup 2022 Data/` is git-ignored. Never commit it.

Check that the data is found:

```powershell
python -c "from app.data_source import Dataset; print([(m['id'], m['homeTeam'], m['awayTeam'], m['trackingAvailable']) for m in Dataset().list_matches()])"
```

Expected: `[('3812', 'Senegal', 'Netherlands', True)]`.

## 3. Generate the export

First half of match 3812 (what this branch was validated on):

```powershell
python -m app.export_camera --match 3812 --period 1
```

It takes about 75 s on a laptop and streams the tracking file once (low memory). The same, plus CSV
copies of the two tables (about 95 s):

```powershell
python -m app.export_camera --match 3812 --period 1 --csv
```

Other ranges: `--period 2`, `--period all` (default, whole match), `--start-ms 141000 --end-ms 200000`
(PFF `videoTimeMs`), and `--out-dir D:\somewhere` to write outside the repository. Each run replaces
the previous export of that match. Progress, runtime and file sizes are printed.

## 4. The files you get (`exports/3812/`)

| File | Size (3812, period 1) | What it is |
| --- | --- | --- |
| `players.parquet` | 16.9 MB | **Main table.** One row per (frame, player): match/frame/time columns, `player_slot`, team, jersey, name, starter, `x`, `y` (metres), `pos_source`, `pff_real_cam_visibility`, `in_synthetic_cam` (1 in / 0 out / empty = unknown), `camera_held`, `app_player_id`, `initial_app_player_id`, `dup_rank`. 1,909,336 rows. |
| `players.csv` | 262 MB | Same table as CSV (only with `--csv`). |
| `frames.parquet` | 5.1 MB | One row per source frame: times, ball, whether the camera is held, the synthetic-camera triangle corners, players in view per team. 86,276 rows. |
| `frames.csv` | 16.4 MB | Same as CSV (only with `--csv`). |
| `arrays.npz` | 14.9 MB | Dense numpy arrays: `positions[slot, frame, 2]`, `in_synthetic_cam[slot, frame]` (-1 unknown), frame times, slot→player info, camera triangles. |
| `initial_players.csv` | 2.3 KB | One row per player: the app's initial ID (1–22 for the starters) and initial position at the player's first appearance in the match. |
| `export.json` | 21 KB | Slot table, match info, pitch size, coordinate convention, summary counts, warnings, tool version and git commit. |

Key conventions:

* "In camera" means the app's **synthetic** camera triangle (tip 0.25 m outside the middle of the bottom
  touchline, 60° field of view, aimed at the ball; held at the last ball during ball gaps).
  `pff_real_cam_visibility` is PFF's unrelated flag about the real broadcast.
* Coordinates: metres, origin at the pitch centre, `x` along the touchlines (−52.5 … 52.5), `y` along
  the end lines (−34 … 34) for the 105 × 68 m pitch.
* Players are identified by `player_slot` (home starters 0–10, away starters 11–21, substitutes from
  22 in order of appearance), not by the app's changing ID.
* Join tables on `frame_index` (timestamps and `frame_num` repeat in the source).
* Use `dup_rank == 0` for one row per player (the source lists every player twice in a few frames).

Loading:

```python
import numpy as np
import pandas as pd

players = pd.read_parquet("exports/3812/players.parquet", dtype_backend="numpy_nullable")
players = players[players.dup_rank == 0]
frames = pd.read_parquet("exports/3812/frames.parquet")
initial = pd.read_csv("exports/3812/initial_players.csv")

arrays = np.load("exports/3812/arrays.npz")
positions = arrays["positions"]           # [n_slots, n_frames, 2]
in_cam = arrays["in_synthetic_cam"]       # [n_slots, n_frames], 1 / 0 / -1
sabaly = positions[9]                     # one array per player
```

## 5. Check you reproduced it

Your `exports/3812/export.json` → `summary` should show, for 3812 period 1:

| Value | Expected |
| --- | --- |
| `frames_exported` | 86276 |
| `player_rows` | 1909336 |
| `n_slots` | 22 |
| `per_team.home.pct_in_view` / `per_team.away.pct_in_view` | 63.78 / 63.24 |
| `pct_unknown` | 0.0 |
| `pct_estimated` | 52.29 |
| `pct_frames_camera_held` | 41.95 |
| `camera_reentries_total` = `app_id_changes_total` | 2240 |
| `duplicate_player_rows` | 11264 |
| `repeated_timestamp_frames` | 480 |

`initial_players.csv` should list the 22 starters with `initial_app_player_id` 1–22 at
`initial_frame_index` 0.

Then compare the export with the running app (needs Node.js for the frontend geometry part; add
`--no-node` without it):

```powershell
python -m app.export_check --match 3812 --samples 250
```

Expected last line: `PASS: 0 mismatches`.

Optional picture of one frame, drawn only from the export:

```powershell
python -m app.export_plot --match 3812 --frame-index 36445
```

## 6. See it in the web app (optional)

```powershell
Set-Location services/web
npm.cmd install
npm.cmd run build
Set-Location ../..
python -m app.server
```

Open `http://127.0.0.1:8000`, choose the match, and use the **Export check** panel beside the pitch:
pick a player and press play. The panel shows the file's values next to the app's own (position,
in/out, app ID, initial ID and position) with ✓/✗ and a "frames checked / mismatches" counter. Without
an export it shows the command from step 3.

## 7. Tests

```powershell
python -m unittest discover -s tests -v
Set-Location services/web
npm.cmd test
```
