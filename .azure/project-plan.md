# World Cup 2022 2D Match Simulator

## Status

Approved by the user for implementation.

## Goal

Build a browser-based simulator for exploring 2022 FIFA World Cup matches. A user selects a match, plays or scrubs its tracking timeline, and watches the ball and players move on a 2D pitch.

## Existing data

The workspace contains a `World Cup 2022 Data` directory with three split ZIP archives and extracted match data. The archives include event JSON, roster JSON, metadata, and per-match tracking streams stored as `.jsonl.bz2`. A sample tracking row contains timestamps, period/frame information, home and away player coordinates, and ball coordinates. The tracking files are large, so the app must load only the selected match and must not bundle or eagerly parse all archives in the browser.

Use the provided files as the source of truth. Validate match IDs, coordinate orientation/scale, tracking coverage, and event-to-tracking timing before relying on them. Display a clear error or unavailable-data state for missing or incompatible data; do not invent positions.

## Experience and requirements

- Provide a match selector populated from the available World Cup 2022 match data.
- For the selected match, show a top-down 2D pitch, both teams' player markers, and the tracked ball.
- Provide play/pause, a time readout, and a seekable timeline; show match events on the timeline when event data can be aligned reliably.
- Draw a directional triangle that follows the ball and points along its movement. Its area is one-third of the pitch area. Use the latest valid ball movement direction when the current frame has no usable direction.
- Players inside the triangle are visibly glowing; players outside it are dimmed. Keep team identity legible in both states.
- Load and process only data for the selected match. Surface loading, parse, and data-availability errors clearly.
- Make the controls and visualization usable at desktop and narrower browser widths.

## Technical direction

- Create a local browser application; no cloud services or external tracking APIs are required.
- Use a typed frontend and a small local data service that can read the existing split ZIP files and stream-decompress the selected match's BZip2 JSONL tracking data. Resolve data paths relative to the workspace or through a documented local configuration; do not hardcode the current user's absolute path.
- Keep match/event/player metadata lookup separate from frame playback. Avoid returning or retaining an entire match's uncompressed tracking stream when a bounded or incremental response can serve playback.
- Follow the formats and coordinate conventions in the supplied dataset/specifications rather than assuming a pitch scale.

## Out of scope

- Reproducing broadcast video or providing a video stream.
- Cloud deployment, user accounts, or editing the source match data.
- Filling gaps in source tracking data with synthetic player or ball positions.

## Acceptance criteria

1. The app starts locally in a browser using documented commands.
2. The match selector lists available matches from the supplied data.
3. Selecting a match loads its actual tracking data and renders the pitch, players, and ball.
4. Play/pause and seeking update the visualization at the corresponding tracking time.
5. The triangle follows the ball, maintains the specified one-third-pitch area, and orients to ball movement; player markers inside it glow and markers outside it are dimmed.
6. Missing or malformed data produces a visible, actionable error rather than a blank or fabricated simulation.
7. Focused tests cover data parsing/match lookup, triangle geometry and point-in-triangle classification, and playback state/seek behavior.
