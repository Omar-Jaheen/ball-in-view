# reid presentation + simulator (local only)

A one-page presentation website and an interactive simulator for the V1 → V2 → V3 → V4.4 work. Everything runs **offline on
this laptop**. There is no internet, no CDN and no external library: just plain HTML, CSS and
JavaScript.

> **Licensed PFF data.** `reid/site/data/` holds player positions from PFF tracking data. It is
> git-ignored. Never upload, publish or host it, and never share the folder.

## Start it (one command)

From the repository root (`D:\ball-in-view`):

```powershell
python -m reid.site.serve
```

- The first run builds the data (about 1 minute), starts a local server and opens the page in
  your browser.
- The server only listens on `127.0.0.1`, so other computers cannot reach it.
- Stop it with **Ctrl+C**.

Options:

- `--rebuild`: rebuild the data first, for example after re-running the V1/V2/V3 evaluations.
- `--port 8765`: choose a port. If it is busy, the next free one is used.
- `--no-browser`: don't open the browser.

**Opening the file directly.** The page is `D:/ball-in-view/reid/site/index.html`. Once the data
has been built (by running the command above once), you can also double-click that file to open it
in Chrome, without the server. The server is still the most reliable way.

You can also build the data on its own with `python -m reid.site.build_data`. It needs the export
in `exports/3812/` (see `reid/README.md`) and the result files in `reid/results/`.

## The page (`index.html`)

One scrolling web page with two tabs at the top:

- **Presentation**: the story, top to bottom.
  - Last week's sections: problem, setup, fair testing, V1 (short), V2 (short), V3 (in full),
    progress, how V3 works (flow chart), what V3 still gets wrong, last week's plan.
  - New this week (V4.4 only): camera fix · V4.4 idea · training (learned formation, partner
    network, Diallo's company table) · how V4.4 works (training and re-entry flow charts, then the
    same flow chart with a real test event's numbers) · results (accuracy with 95 % confidence
    intervals, accuracy by time away) · what it does well · what it can't do yet · next.
  - The switches: "When do partners get a say?" (time gate → near-tie → agreement → crowd) and a
    table of three Netherlands events (Aké 33:27, Gakpo vs Dumfries 39:10, Gakpo vs Janssen 34:05),
    with V5's numbers and V4.4's below them (from `reid/results/v5_switch_events.json`).
  - V5 (latest): the goalkeeper filter, zone partners (Blind's picture), results with CIs and the
    stable chained metric (from `reid/results/v5_summary.json`; shown only when those files exist).
    The simulator itself still runs V1–V4.4.
  - Then lessons and the glossary (new words: role, lane, line, structural partner, company,
    confidence interval, time gate).
  - The hero numbers and everything from "camera fix" on are on the **fixed camera** (831 test
    re-entries). Last week's slides keep last week's frozen-camera numbers.
  - The menu next to the tabs jumps to a section and shows where you are.
- **Simulator**: the full simulator inside the page. The buttons "Open the simulator", "Tour: V4.4
  in 6 examples" and "Full tour (last week)" open it in that tab.
  Leaving the tab pauses playback.

Every number on the page is read from `reid/results/*.json` when the page loads; none is typed in
by hand. Each chart or number has a "What this means" line. `index.html#simulator` and
`index.html#simulator-tour` open the page straight on the simulator.

## The simulator (`sim.html`, also in the Simulator tab)

It tells one story per re-entry, following the same flowchart as the presentation's
"How V4.4 works" slide. V4.4 is the default version.

### Top bar

| Control | What it does |
| --- | --- |
| Full match / Tour | switch between the two modes |
| Compare with V3 | also show V3's answer: in the headline, the counter and the last step |
| What the system sees / Truth (key T) | system: players in the camera with the names the system gave them (red ring = wrong name); truth: every player where he really is |
| Counter (top right) | re-entries so far in the test part, and how many V4.4 got right |

Below the pitch: ▶ / ⏸ (Space), speed, ⏮ re-entry / re-entry ⏭ (← →), next mistake (M),
auto-pause, and the timeline (green = right, red = wrong).

### Flowchart mode (V4.4)

When the simulator stops at a re-entry:

- Everyone else turns small and grey. Only the players who matter are drawn big, with their
  names: the newcomer (★), the top 2–3 candidates (exit point, running arrow, predicted spot,
  circle) and the partners on screen whose votes the partner clue uses (line to the entry).
- A strip of 9 boxes appears under the pitch: Player enters → Candidates → Quick match → V3 score
  → Partner clue → Switches → Total → Group naming → Name.
- **Next step ▶** (key N) lights up one box at a time and fills it with this event's numbers.
  The pitch then shows only what that box uses. ◀ back (Backspace) goes back, Esc returns to the
  overview, and clicking a box jumps to it.
- The side panel gives a one-line headline (for example "33:27 · Netherlands · V4.4 said Aké ✓")
  and one plain sentence per step. Steps that don't apply say so in one line ("alone: not
  needed", "not needed: the quick match decided").
- Partner clue: only the candidates' structural partners vote (in V5: zone partners); other
  nearby players stay grey. Each vote is listed as lift and raw share, for example "1.10× · near
  him 90 % vs usually 81 %", with the zone of the company table it comes from (the entry's zone).
- Switches: the 4 checks of "When do partners get a say?" as a checklist, in order, each with ✓/✗
  and one reason (for example "✗ Agreement: Mendy → Gakpo (1.10×), Janssen no opinion (0.97 < 1),
  Sarr → Dumfries (1.55×)"). Checks after the one that stops are "not reached".
- Total: a small bar per candidate, its length relative to the best total.

All numbers come from `data/sim_data.js`, which `build_data.py` fills from the V4.4 code
(`reid/v44/model.py`). Nothing is re-decided in the browser.

### Advanced (collapsed, at the bottom of the side panel)

- Version V1 / V2 / V3 / V4.4 (keys 1–4). With V1–V3 the flowchart is hidden and the panel shows
  that version's short explanation.
- Overlays: circles, all candidates, heatmaps (top 2), training part (all off by default
  except circles).
- Every version's answer for this re-entry (cards) and the full numbers table.
- Find re-entries (filters) and the player picker with his stays in the camera.
- Which tour (V4.4 in 6 examples / Full tour from last week), ☆ bookmark (B), and the list of
  highlights and My highlights.

### Tour mode

Two tours, switched with the buttons at the top of the tour panel:

- **V4.4 in 6 examples** (the default): quick match · the exit point decides (he kept running) ·
  partners help (a near-tie flipped) · the safety gate (Aké vs de Jong) · group entry · still
  fails (long absence). Each starts about 5 s before the entry, plays, and opens the
  flowchart at step 1 (Player enters). Example 3 is the Gakpo event at 34:05 (the slide's
  flowchart event); example 4 is Aké at 33:27.
- **Full tour (last week)**: last week's highlights (see below), re-picked on the fixed camera
  with the same rules. `sim.html#mode=tour&old=1` opens it directly.

Last week's tour:

- There are 14 categories of real test events, chosen by fixed rules (see `NOTES.md`).
- Each highlight starts about 5 s before the entry at normal speed, with the player highlighted. It
  pauses at the entry and opens the explanation.
- The cards show the V1 / V2 / V3 / V4.4 answers side by side. Click a card to switch to that version.
- Buttons: **previous**, **replay**, **next** (or ← →). The bar at the top shows where you are
  (e.g. 6 / 17).
- **All highlights + My highlights** lists every highlight and your bookmarks.
  - Bookmarks live only in this browser (local storage).
  - ✕ removes one.

## Files

| File | What it is |
| --- | --- |
| `serve.py` | the one-command local server |
| `build_data.py` | builds `data/sim_data.js` and `data/summaries.js` by running the V1/V2/V3 and V4.4 code on the fixed-camera export, adding the explanation numbers, checking them against the reports and picking the highlights, the 6 tour examples and the flow-chart event |
| `img/` | three scenario pictures cropped from `reid/plots/v4_4/4_top3_scenario_examples.png` |
| `index.html`, `page.css`, `page.js` | the one-page presentation and the Simulator tab |
| `sim.html`, `sim.css`, `sim.js` | the simulator |
| `common.css` | shared colours and fonts |
| `NOTES.md` | choices made, highlight rules, checks |
| `data/` | generated, git-ignored, licensed: never share |
