# Synthetic-camera export

`app.export_camera` writes, for **every tracking frame and every player** of one match, the player's
position and whether they are inside the app's **synthetic camera** triangle. It is the input for the
next analysis stage, so it is exact, reproducible and quick to load with pandas/numpy.

> **"In camera" always means the app's SYNTHETIC camera** (the triangle drawn on the 2D pitch), never
> PFF's real broadcast camera. PFF's own flag about the real broadcast is exported separately as
> `pff_real_cam_visibility` and has nothing to do with the triangle.

## How it works

The exporter drives the app's own `FrameStream` (`app/data_source.py`) row by row:

* `FrameStream._read_next_row()` + `FrameStream._ingest_row()` — the same code path playback uses
  (`_append_next` now just calls those two; behaviour is unchanged). That gives the app's
  normalisation, held ball, and changing player IDs.
* For each frame, the triangle is `_camera_triangle(stream.latest_ball, pitch)` and each player's flag
  is `_point_in_triangle(position, triangle)`: exactly the call `_assign_player_ids` makes.
* No interpolation, smoothing or filling is added. A missing position stays `NaN`. Every source frame
  is kept, including repeated timestamps, and is keyed by the app's source `frame_index`.

The BZip2 stream is read once, in order. Exports of a sub-range (`--period`, `--start-ms`) still
stream from the start of the match so held ball and re-entry state are the same as in the app; the
stream stops as soon as the range is passed.

## Install and run

```powershell
python -m pip install -r requirements-export.txt   # numpy, pandas, pyarrow, matplotlib
python -m app.export_camera --match 3812 --period 1
```

Options:

| Option | Meaning |
| --- | --- |
| `--match ID` | Numeric match ID (required). |
| `--data-dir PATH` | Dataset folder or its parent; default `SOCCER_DATA_DIR` or the bundled `World Cup 2022 Data`. All 64 matches: `--data-dir "Z:\GP\Task 2 - match sim\data\raw"`. |
| `--period 1\|2\|3\|4\|all` | Default `all` (whole match). |
| `--start-ms`, `--end-ms` | Keep frames with `videoTimeMs` in this range (inclusive). Combine with `--period` freely. |
| `--csv` | Also write `players.csv` / `frames.csv` (meant for small ranges). |
| `--out-dir PATH` | Export root (default `exports/`). Files go to `<out-dir>/<match_id>/`. |

The tool prints progress (frames, video time, frames/s), runtime and file sizes. Files are written as
`*.partial` and renamed when complete, so a crash never leaves a half-written export that looks valid.
Each run replaces the previous export for that match.

Companion tools:

```powershell
python -m app.export_check --match 3812 --samples 250     # agreement with the running app (0 mismatches expected)
python -m app.export_plot --match 3812 --frame-index 36445 # PNG of one frame, drawn only from the export
```

`exports/` is git-ignored. Never commit exports or data.

## Output files (`exports/<match_id>/`)

### `players.parquet` — one row per (frame, player entry)

| Column | Type | Meaning |
| --- | --- | --- |
| `match_id` | int32 | |
| `frame_index` | int32 | Source frame index (0 = first line of the tracking file). The app's lookup key. |
| `frame_num` | int32 | PFF `frameNum` (can repeat; see limits). |
| `period` | int8 | |
| `time_ms` | float64 | PFF `videoTimeMs` (can repeat). |
| `period_elapsed_s` | float64 | PFF `periodElapsedTime`. |
| `game_clock_s` | float64 | PFF `periodGameClockTime`. |
| `player_slot` | int16 | Fixed slot, see below. |
| `dup_rank` | int8 | 0 normally; 1 for the second copy when the source lists a jersey twice in a frame. Filter `dup_rank == 0` for one row per player. |
| `team` | category | `home` / `away`. |
| `team_name` | category | |
| `jersey` | int16 | |
| `player_name` | category | Roster nickname (or name). |
| `starter` | bool | From the roster's `started`. |
| `x`, `y` | float32 | Metres (see coordinates). `NaN` = no position in the source. |
| `pos_source` | category | Field the app took the position from: `smoothed` (`homePlayersSmoothed`/`awayPlayersSmoothed`), `raw` (the app's fallback to `homePlayers`/`awayPlayers`), or `none`. |
| `pff_real_cam_visibility` | category | PFF's own flag for the REAL broadcast: `VISIBLE` (player seen on the broadcast video) or `ESTIMATED` (PFF estimated the position). Unrelated to the synthetic camera. |
| `in_synthetic_cam` | int8, nullable | `1` inside the triangle, `0` outside, **null = unknown** (no ball seen yet so no camera, or no player position). |
| `camera_held` | bool | The frame has no ball; the camera is held at the last tracked ball (as in the app). |
| `app_player_id` | int32 | The app's changing playerId (for reference; changes on every camera re-entry). |
| `initial_app_player_id` | int32 | The app's playerId at the player's first appearance in the match (1–22 for the starters, first-frame order, home then away). Fixed for the player; same as `initial_players.csv`. |

Rows exist only for players listed in that frame (players on the pitch). Load the nullable flag with:

```python
import pandas as pd
players = pd.read_parquet("exports/3812/players.parquet", dtype_backend="numpy_nullable")
players = players[players.dup_rank == 0]
```

### `frames.parquet` — one row per source frame

`match_id, frame_index, frame_num, period, time_ms, period_elapsed_s, game_clock_s`, then:

| Column | Meaning |
| --- | --- |
| `ball_x`, `ball_y`, `ball_tracked` | This frame's own ball (`NaN` / false in a gap). |
| `ball_source` | `smoothed`, `raw`, or `none` (which field the app used). |
| `camera_available` | False until the first ball of the match (then everything is unknown). |
| `camera_held` | Ball gap; camera kept at the last ball. |
| `camera_ball_x`, `camera_ball_y` | The ball the camera actually aims at (held value during gaps). |
| `cam_tip_*`, `cam_left_*`, `cam_right_*` | Triangle corners (float64, metres). Left/right are as seen from the camera. `NaN` when no camera. |
| `n_players_home/away` | Player entries listed in the frame. |
| `n_in_view_home/away`, `n_unknown_home/away` | Per-team counts of `in_synthetic_cam` = 1 / unknown. |

### `initial_players.csv` — one row per slot

The app's initial ID and initial position for each player: the values at the player's **first
appearance in the match** (frame 0 for the starters), taken from the start of the stream even when the
export covers a later range.

`match_id, player_slot, team, team_name, jersey, player_name, starter, initial_app_player_id,
initial_frame_index, initial_time_ms, initial_period, initial_x, initial_y, initial_pos_source,
initial_in_synthetic_cam, initial_pff_real_cam_visibility`

For 3812 the 22 starters have initial IDs 1–22 at frame 0 (IDs follow the order players are listed in
the first frame, so they are not in slot order: Sabaly = 1, Bergwijn = 22). Substitutes, when the
range includes them, get the next IDs at their first frame.

### `arrays.npz` — dense arrays for fast loading

```python
import numpy as np
a = np.load("exports/3812/arrays.npz")
pos = a["positions"]            # float32 [n_slots, n_frames, 2]; NaN = absent or no position
cam = a["in_synthetic_cam"]     # int8    [n_slots, n_frames]; 1 in, 0 out, -1 unknown/absent
one_player = pos[slot]          # [n_frames, 2]
```

| Key | Shape / dtype | Meaning |
| --- | --- | --- |
| `positions` | `[S, F, 2]` float32 | x, y per slot and frame. |
| `in_synthetic_cam` | `[S, F]` int8 | -1 also when the player is not on the pitch; use `pos_source >= 0` to tell. |
| `pos_source` | `[S, F]` int8 | -1 not on pitch, 0 none, 1 smoothed, 2 raw (`pos_source_labels`). |
| `app_player_id` | `[S, F]` int32 | -1 when not on pitch. |
| `frame_index`, `frame_num`, `time_ms`, `period`, `period_elapsed_s`, `game_clock_s` | `[F]` | Frame axis. `frame_num`/`period` use -1 for missing. |
| `camera_held`, `camera_available` | `[F]` bool | |
| `ball` | `[F, 2]` float32 | Frame's own ball (NaN in gaps). |
| `camera_triangle` | `[F, 3, 2]` float64 | Tip, left, right. |
| `slot_team`, `slot_team_name`, `slot_jersey`, `slot_player_name`, `slot_starter` | `[S]` | Slot → player. |
| `slot_initial_app_player_id`, `slot_initial_frame_index` | `[S]` int32 | Initial app ID and the frame it was assigned. |
| `slot_initial_position` | `[S, 2]` float32 | Position at first appearance. |

When the source lists a jersey twice in one frame, the npz keeps the first copy (`dup_rank == 0`).

### `export.json`

Match info, pitch size, coordinate convention, synthetic-camera definition, the slot table (with
per-slot rows, first/last frame, frames in view, camera entries/re-entries and app-ID changes), summary
counts, warnings, tool version and the git commit (with a `dirty` flag), runtime and file sizes.

## Player slots

Players are keyed by **(team side, jersey)**, never by the app's changing playerId.

* Slots `0..10`: home starters, `11..21`: away starters (roster `started == true`), each team sorted
  by jersey number.
* Everyone else (substitutes, or a tracked jersey not in the roster) gets the next slot (`22, 23, …`)
  **in order of first appearance in the tracking stream**, home before away within one frame. Because
  the stream is always read from the start, a period-1 export's slots are a prefix of the full match's.
* Unused substitutes get no slot.
* If a roster does not list exactly 11 starters per team, starters are still numbered sequentially and
  a warning is recorded in `export.json`.

## Coordinates

Metres, origin at the pitch centre. `x` runs along the touchlines (pitch length, left to right,
−length/2 … +length/2); `y` runs along the end lines (pitch width, bottom to top, −width/2 … +width/2).
Pitch size comes from each match's stadium metadata (3812: 105 × 68 m). Out-of-bounds values are not
clamped. Positions are PFF's **smoothed** tracks (the ones the app shows), with the app's raw fallback
reported in `pos_source`.

Synthetic camera: tip at `(0, −width/2 − 0.25)`, 60° field of view, aimed at the frame's ball (or the
held ball). Points on an edge (within 1e‑8) count as inside, as in the app.

## Export check panel in the web app

With an export present, the replay shows an **Export check** panel beside the pitch:

1. Choose a player by slot. The player gets a dashed ring on the pitch.
2. For the source frame nearest to what is on screen (the app interpolates between frames for display;
   the panel names the `frame_index` it uses), it shows **FROM FILE** (read from `arrays.npz` through
   `GET /api/matches/{id}/export/frames`, never recomputed) beside **FROM APP** (the app's own
   un-interpolated frame and its `geometry.ts` triangle aimed at the frame's ball or held ball), with
   ✓/✗ for position (within 1 cm) and in/out. Two extra rows show the player's **initial ID** and
   **initial x, y** from the file next to the app's own (recorded from the app's frames while they
   arrive from frame 0; "n/a" for a player first seen after a seek).
3. A running "frames checked / mismatches" counter, a **Next mismatch** button (searches the buffered
   frames ahead) and **Reset**.
4. Without an export the panel says so and shows the command to create it. Nothing else in the app
   changes.

API (served by `python -m app.server`, `--export-dir` to change the root):

* `GET /api/matches/{id}/export` → slot table and range; `404 export_missing` (with `command`) if none.
* `GET /api/matches/{id}/export/frames?slot=S&fromIndex=N&count=C` (C ≤ 3000) or `?slot=S&frameIndex=N`
  → rows for that slot; `400 invalid_slot` / `invalid_query` on bad input.

## Results for match 3812, period 1

| Check | Result |
| --- | --- |
| Frames | 86,276 (frame_index 0–86,275), metadata fps 29.97, median Δt 33.367 ms |
| Repeated timestamps | 480 (kept) |
| Slots | 22 (no substitutions in period 1) |
| Player rows | 1,909,336 (incl. 11,264 duplicate-entry rows, `dup_rank = 1`) |
| In synthetic camera | Senegal 63.78 %, Netherlands 63.24 % of player rows |
| Unknown | 0.00 % (first frame has a ball; no missing player positions) |
| `pff_real_cam_visibility = ESTIMATED` | 52.29 % |
| Camera held (ball gap) | 41.95 % of frames |
| Camera re-entries | 2,240 total (63–117 per player) = 2,240 app-ID changes, equal for every slot |
| Agreement with app (`export_check`, 250 random + 10 duplicate frames, 5,962 player rows, 99 held frames) | 0 position, 0 app-ID, 0 in/out mismatches (Python geometry and `geometry.ts`) |
| Export check panel, ~2 min of play each | Sabaly 3,738 / 0, van Dijk 3,390 / 0, Bergwijn 3,467 / 0 (frames checked / mismatches) |
| Runtime / sizes | 73 s; players.parquet 16.9 MB, frames.parquet 5.1 MB, arrays.npz 14.9 MB, initial_players.csv 2.3 KB |

Full match (all periods): 185,746 frames, 30 slots (8 substitutes), 153 s, 36.0 + 10.3 + 31.3 MB.

## Known limits and data notes

* **The on-screen glow is not frame-exact.** The browser draws interpolated positions and eases the
  camera angle toward the ball over time. The export (and the panel's FROM APP column) follows the
  app's per-source-frame rule that also drives playerId changes. Near the triangle edges the drawn glow
  can briefly differ.
* **Raw `balls` is never used by the app.** In PFF data `balls` is a list, and `normalize_frame` only
  reads a single point object, so when `ballsSmoothed` is missing the app treats the ball as missing and
  holds the camera. In 3812 period 1, 12,938 frames (15 %) have a raw ball that the app ignores; the
  camera is held on 41.95 % of frames. The export reproduces this exactly (`ball_source` is
  `smoothed`/`none`; `frames_raw_ball_list_ignored` is in `export.json`). Changing it would change the
  app.
* **Duplicate bursts.** 32 bursts of 16 consecutive frames share one `frame_num`/`videoTimeMs`, and in
  those frames PFF lists every jersey twice with slightly different positions (up to 0.27 m). Both
  copies always had the same in/out flag and app ID. The long table keeps both (`dup_rank`), the npz
  keeps the first.
* **Substitution overlap.** A substitute appears ~30 frames (~1 s) before the replaced player
  disappears, so a team briefly has 12 entries.
* **Seeking in the panel.** After a seek into a ball gap, the browser cannot know the held ball until
  it sees one, so the panel shows "n/a" for in/out and does not count it.
* `time_ms` and `frame_num` repeat; always join on `frame_index`.
