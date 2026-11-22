# Ball in View

**Which players would a TV camera see?** Ball in View takes real player and ball tracking data
(PFF FC, FIFA World Cup 2022), places a simulated broadcast camera beside the pitch that follows the
ball, and works out, frame by frame, which players are inside its view.

It has two parts:

1. **A 2D match replay** in the browser: players and ball move on a top-down pitch, the camera's view is
   drawn as a triangle, players inside it glow and players outside are dimmed.
2. **An export tool** that writes the same result for every frame and every player of a match to
   files (Parquet, CSV, NumPy) for the next analysis stage, plus an **Export check** panel in the replay
   to confirm the files match what the app shows.

Everything runs locally. Nothing is uploaded, and the match data is never committed to this repository.

```text
PFF tracking data ──► app/data_source.py ──► 2D replay (services/web)  ──► Export check panel
 (World Cup 2022 Data/)   normalise frames,                                   ▲
                          camera triangle,  ──► app/export_camera.py ──► exports/<match>/ files
                          in/out, player IDs
```

## The synthetic camera

* **Position:** a fixed point 0.25 m outside the middle of the bottom touchline.
* **View:** a 60° field of view, always aimed at the ball.
* **Ball gaps:** when the tracking data has no ball, the camera stays where it last was ("held"). It
  never guesses a ball position.
* **In view:** a player is in view when their position is inside the triangle. The result has three
  states: in, out, or unknown (no ball seen yet, or no player position).
* **Player IDs:** at kick-off the 22 players get IDs 1–22. Each time a player comes back into the
  camera's view after leaving it, they get a new ID. The export also keeps a fixed key per player
  (team, shirt number and a slot number), so the changing IDs never get mixed up.

This is a simulated camera. It is not PFF's own information about the real broadcast, which the data
also contains (`VISIBLE` / `ESTIMATED`) and which the export keeps in a separate column.

## Quick start

Requirements: Python 3.10+, Node.js 20.19+ (or 22.12+), and the match data.

**1. Get the code.**

```powershell
git clone https://github.com/Omar-Jaheen/ball-in-view.git
Set-Location ball-in-view
```

**2. Put the match data in place.** Create a `World Cup 2022 Data` folder next to this README and put
PFF's `FIFA World Cup 2022` folder in it (or the three supplied ZIP files). For match 3812, Senegal vs
Netherlands:

```text
World Cup 2022 Data/
└── FIFA World Cup 2022/
    ├── Metadata/3812.json
    ├── Rosters/3812.json
    ├── Event Data/3812.json
    └── Tracking Data/3812.jsonl.bz2
```

To use data stored elsewhere, set `$env:SOCCER_DATA_DIR` or pass `--data-dir` (for example
`--data-dir "Z:\GP\Task 2 - match sim\data\raw"` for all 64 matches).

**3. Install and build.**

```powershell
python -m pip install -r requirements-export.txt
Set-Location services/web
npm.cmd install
npm.cmd run build
Set-Location ../..
```

`requirements-export.txt` (numpy, pandas, pyarrow, matplotlib) is needed for the export and the
Export check panel. The replay alone needs only the Python standard library.

**4. Start the app.**

```powershell
python -m app.server
```

Open `http://127.0.0.1:8000` and choose a match. Press Ctrl+C in the terminal to stop it. If port
8000 is busy, use `python -m app.server --port 8001`.

## Reviewing the export

The export files are not in the repository (they are large and come from licensed data). You
generate them yourself, then check them in the app. [EXPORTS.md](EXPORTS.md) is the full guide: what
each file contains, the expected numbers, and how to load the files in Python. The short version:

**1. Create the export** for the first half of match 3812 (about 75 seconds):

```powershell
python -m app.export_camera --match 3812 --period 1
```

The files appear in `exports/3812/`: `players.parquet` (the main table, one row per frame and player),
`frames.parquet`, `arrays.npz`, `initial_players.csv` and `export.json`. Add `--csv` for CSV copies of
the tables (`players.csv` is about 262 MB).

**2. Compare the numbers.** Open `exports/3812/export.json` and compare its `summary` with the table in
[EXPORTS.md, section 5](EXPORTS.md#5-check-you-reproduced-it). For example, 86,276 frames, 22 players,
and 63.78 % / 63.24 % of player rows in view for Senegal / Netherlands.

**3. Run the automatic check.** It replays random frames through the app and compares every player
with the files:

```powershell
python -m app.export_check --match 3812 --samples 250
```

The last line should be `PASS: 0 mismatches`.

**4. Check it by eye in the app.** Restart `python -m app.server`, open the app, and choose
*Senegal vs Netherlands*. The **Export check** panel beside the pitch (below it on narrow screens):

1. **Choose a player** from the list (grouped by team, showing each player's slot, shirt number and
   name). A dashed ring marks them on the pitch.
2. **Press Play.** For the frame on screen, the panel shows the value **from the file** next to the
   value **from the app**: position, in/out of the camera, the current ID, and the initial ID and
   initial position. Each comparison gets ✓ or ✗.
3. **Watch the counter** "frames checked · mismatches". It should stay at 0 mismatches. **Next mismatch**
   jumps to the next frame that differs, if any; **Reset** clears the counter.
4. **Try a few players:** a starter from each team, and one with many camera re-entries (the list shows
   the count). Their current ID changes as they re-enter the view; the initial ID stays the same.

If no export exists for the chosen match, the panel says so and shows the command from step 1.

**5. Optional picture** of one frame drawn only from the files, to compare with the app at the same
moment:

```powershell
python -m app.export_plot --match 3812 --frame-index 36445
```

## Project layout

| Path | What it is |
| --- | --- |
| `app/data_source.py` | Reads the PFF files, streams one match's frames, computes the camera triangle, in/out and player IDs. |
| `app/server.py` | Local HTTP API and static file server for the replay. |
| `app/export_camera.py` | The export tool. |
| `app/export_check.py`, `app/export_plot.py` | Agreement check against the app, and a PNG of one exported frame. |
| `app/export_store.py` | Serves export files to the Export check panel (read only). |
| `services/web/` | The replay frontend (TypeScript + Vite). |
| `tests/`, `services/web/tests/` | Python and frontend tests. |
| [EXPORTS.md](EXPORTS.md) | The export files and how to regenerate and check them. |
| [docs/export_camera.md](docs/export_camera.md) | Full export reference: every column, coordinates, known data limits. |
| `World Cup 2022 Data/`, `exports/` | Your local data and exports (git-ignored). |

## Data notes

* **Coordinates:** metres from the pitch centre. `x` runs along the touchlines and `y` along the end
  lines, for a 105 × 68 m pitch taken from each match's metadata. Values outside the pitch are kept
  as they are.
* **Positions:** the app uses PFF's smoothed positions. A missing position stays missing; the app never
  fills it in.
* **What the replay draws:** it moves players smoothly between frames for display, so the glow on
  screen can differ briefly near the triangle's edges. The export and the Export check panel use the
  exact source frames.
* **Ball gaps:** in match 3812 the ball is missing in about 42 % of first-half frames, so the camera is
  often held. Some frames repeat a timestamp, and a few list every player twice. All of these are kept
  and explained in [docs/export_camera.md](docs/export_camera.md#known-limits-and-data-notes).
* **Performance:** only the selected match is read, in batches of up to 1,200 frames. Seeking backwards
  re-reads the compressed file from the start, so it can take a few seconds.

## Development

Run the frontend with live reload (two terminals):

```powershell
python -m app.server
```

```powershell
Set-Location services/web
npm.cmd run dev
```

Then open the URL Vite prints (normally `http://localhost:5173`). It forwards `/api` to the Python
server on port 8000.

Tests:

```powershell
python -m unittest discover -s tests -v
Set-Location services/web
npm.cmd test
npm.cmd run build
```

### Local API

| Route | Returns |
| --- | --- |
| `GET /api/health` | `{"ok": true}` |
| `GET /api/matches` | Matches found in the data folder |
| `GET /api/matches/{id}` | Teams, roster, pitch size |
| `GET /api/matches/{id}/events` | Event markers for the timeline |
| `GET /api/matches/{id}/frames?atMs=…&limit=…` | Frames from a time (seek), up to 1,200 |
| `GET /api/matches/{id}/frames?atIndex=…&limit=…` | Frames from a source frame index (continue) |
| `GET /api/matches/{id}/export` | Export summary and player slots (`404 export_missing` if none) |
| `GET /api/matches/{id}/export/frames?slot=…&fromIndex=…&count=…` | Exported rows for one player |

The server listens on `127.0.0.1` only. The project is local-only; cloud deployment is out of scope.
