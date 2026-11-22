# Ball in View

A local browser-based 2D match replay for exploring player and ball tracking data. It loads match metadata to populate the selector, then streams only the selected match's BZip2 JSONL tracking data in bounded frame batches. Nothing is uploaded; there are no cloud services or tracking APIs. The currently included dataset is the 2022 World Cup archive; the interface is not limited to that competition.

## Run locally

Requirements: Python 3.10+ and Node.js 20.19+ (or 22.12+).

From the workspace root, install the frontend dependencies once:

```powershell
Set-Location services/web
npm.cmd install
```

Open two terminals in the workspace root:

```powershell
python -m app.server
```

```powershell
Set-Location services/web
npm.cmd run dev
```

Open the localhost URL printed by Vite (normally `http://localhost:5173`). The Vite development server proxies `/api` requests to the Python service on `127.0.0.1:8000`.

For a single local server after building:

```powershell
Set-Location services/web
npm.cmd run build
Set-Location ../..
python -m app.server
```

Then open `http://127.0.0.1:8000`. Press Ctrl+C in the terminal running the Python service to stop it.

## Data location

By default, the service looks for the supplied `World Cup 2022 Data` folder beside this README. It accepts either:

- the extracted `FIFA World Cup 2022` directory, or
- the three supplied `FIFA World Cup 2022-…-001.zip` / `-002.zip` / `-003.zip` archives.

If both extracted files and archives are present, extracted files take precedence. ZIP entries are opened directly; tracking streams are not extracted to a second copy. To point elsewhere, set `SOCCER_DATA_DIR` to the dataset's parent directory or to the extracted `FIFA World Cup 2022` directory, or pass `--data-dir`:

```powershell
$env:SOCCER_DATA_DIR = "D:\datasets\World Cup 2022 Data"
python -m app.server
```

The path is configurable and no user-specific absolute path is embedded in the app.

## Data and playback notes

- The selector is built from the supplied match metadata. Tracking availability is checked independently; a missing file produces an explicit error instead of simulated positions.
- The service reads only the selected match's metadata, roster, event file, and BZip2 stream. It returns at most 1,200 frames per request and keeps a bounded 6,000-frame rolling window in memory. Sequential batches use source frame indexes (not timestamps), so repeated video timestamps are preserved. BZip2 does not support cheap arbitrary seeking, so a backward seek outside the current window replays/decompresses the selected stream from its beginning; it never decompresses other matches.
- The supplied tracking specification defines the pitch origin at its center, x along the touchlines (left-to-right), y along the end lines (bottom-to-top), and units in metres. The app maps x to the 105 m pitch length and y to its 68 m width using each match's stadium metadata; out-of-bounds source observations are not clamped.
- Event markers use event `startTime`, which was checked against tracking `videoTimeMs` at the opening, middle, and closing portions of a match. `eventTime` can differ, so it is not used for marker positioning.
- Playback interpolates player and ball coordinates between adjacent valid source frames for smooth display. It does not invent a position across a missing coordinate; during a ball-data gap, the last tracked ball and camera view are held and marked stale.
- The camera triangle has a fixed tip at the midpoint just outside the bottom touchline and a symmetric 60-degree field of view aimed at the ball. Players inside the triangle glow; players outside it are dimmed.
- Player IDs are assigned in first-frame order, home team then away team (normally IDs 1–22). IDs remain visible when players leave the camera view. A player's first camera entry gets a three-second entry glow without changing their initial ID; each later re-entry gets the same glow and a new increasing ID. Players first appearing later in the tracking stream receive the next available ID. The service derives these transitions from the source frames, so seeking reconstructs IDs from the start of the selected match.
- The interface supports dark and light themes. The theme toggle follows the operating-system preference initially and remembers the user's selection on this device. Player shirt numbers use a high-contrast outline, and tracking IDs appear in larger badges for readability on dark or light kits.

## Synthetic-camera export

`app.export_camera` writes, for every tracking frame and every player of one match, the player's position and whether they are inside the app's synthetic camera triangle (Parquet, NPZ, JSON and an `initial_players.csv` with each player's initial app ID and position, under `exports/<match_id>/`, git-ignored). It reuses the app's own frame stream and geometry, so it agrees with what the app computes. It needs the optional packages in `requirements-export.txt`:

```powershell
python -m pip install -r requirements-export.txt
python -m app.export_camera --match 3812 --period 1
python -m app.export_check --match 3812 --samples 250
```

When an export exists, the replay shows an **Export check** panel beside the pitch that compares the file's values with the app's for a chosen player, frame by frame. Without an export, the panel shows the command to create one, and the rest of the app is unchanged (the app itself still needs only the Python standard library). The export files are not committed; [EXPORTS.md](EXPORTS.md) describes each file and how to regenerate them step by step, starting from putting the match data in the data folder. See [docs/export_camera.md](docs/export_camera.md) for formats, columns, the coordinate convention and known data limits.

## Validation

```powershell
python -m unittest discover -s tests -v
Set-Location services/web
npm.cmd test
npm.cmd run build
```

The Python tests cover match lookup, JSONL frame parsing, archive-only reads, camera-entry ID transitions, seek reconstruction, and missing tracking behavior. Frontend tests cover camera geometry/classification, interpolation, and playback/seek state. The export tests (skipped if numpy/pandas/pyarrow are missing) cover slot assignment with a substitute, the three `in_synthetic_cam` states, missing positions, the held camera, repeated timestamps, and the export API routes; frontend tests also cover the Export check comparison helpers.

## Local API

- `GET /api/health`
- `GET /api/matches`
- `GET /api/matches/{matchId}`
- `GET /api/matches/{matchId}/events`
- `GET /api/matches/{matchId}/frames?atMs={videoTimeMs}&limit={1..1200}` (seek)
- `GET /api/matches/{matchId}/frames?atMs={videoTimeMs}&atIndex={nextFrameIndex}&limit={1..1200}` (continue without dropping duplicate timestamps)
- `GET /api/matches/{matchId}/export` (camera export summary and slot table; `404 export_missing` if not created)
- `GET /api/matches/{matchId}/export/frames?slot={slot}&fromIndex={frameIndex}&count={1..3000}` (exported rows for one player, read from `arrays.npz`)

The server binds to loopback (`127.0.0.1`) by default. This project is local-only; Azure deployment and cloud services are out of scope.
