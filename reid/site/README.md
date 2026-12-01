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

### Top bar

| Control | What it does |
| --- | --- |
| Full match / Tour | switch between the two modes |
| Version V1 / V2 / V3 / V4.4 (keys 1, 2, 3, 4) | which version decides the re-entries: the timeline marks, the names on the pitch, the counter and the explanation all follow it |
| View: What the system sees / Truth (key T) | see below |
| Overlays: circles / all candidates / heatmaps (top 2) | what is drawn at a re-entry |
| Counter (top right) | re-entries so far in the test part, and how many the selected version got right |

The two views:

- **What the system sees:** only the players inside the camera, numbered with the name the system
  gave them. A red ring means a wrong name. Players outside the camera appear as faded markers at
  the point where they were last seen.
- **Truth:** every player at his real position. Bright means inside the camera, faded means
  outside.

### Full match mode

| Control | What it does |
| --- | --- |
| ▶ / ⏸ (Space) | play / pause |
| 0.5× 1× 2× 4× 8× | playback speed |
| ⏮ re-entry / re-entry ⏭ (← →) | jump to the previous / next re-entry (only the ones that match the filters) |
| next mistake (M) | next re-entry the selected version got wrong |
| auto-pause | stop at every re-entry and explain it |
| training part | also show the first 70 % of the half (5 frames per second, for context) |
| ☆ bookmark (B) | save this moment (or the re-entry you are on) to **My highlights** |
| Timeline | click or drag to move. Marks are re-entries: green = right, red = wrong for the selected version |
| Find re-entries | filter by rule, time away, right/wrong, camera held, group entry, "V2 wrong but V3 right" |
| Player (or click a player on the pitch) | draws his 10 s trail, shows his stays in the camera on a strip, and lists his re-entries (click one to jump there) |
| Frozen camera badge | shown when the camera is held at that moment |

At a re-entry, the right-hand panel shows:

- who was predicted and the truth, right or wrong;
- which rule decided;
- a plain-English explanation built from the stored numbers;
- every version's answer;
- a table of all candidates with their numbers: time away, speed (V3), distance, circle radius,
  closeness, heatmap value, weight w, score and probability.

On the pitch, the re-entry overlays are:

- the entry point (star);
- each candidate's exit point (square);
- for V3, the running arrow and the predicted point;
- the reach circles: for V1, the dashed quick-match circle;
- the team centre (V3);
- the heatmaps of the top 2 candidates. For V3 these are the relative heatmaps, placed on the team
  centre.

### Step-by-step explanation (V4.4)

At any paused re-entry with **V4.4** selected (in the tour or in Full match), press **Explain step
by step ▶** in the right-hand panel (with V1–V3 selected the button says "See how V4.4 decides
this"). Then **Next step ▶** (key N) reveals one step at a time, for the top 2–3 candidates only:

1. **What we know from training:** each candidate's role (line and lane), usual partners and
   direct opponents; on the pitch, a ◆ at his usual spot in the team's shape around the team centre.
2. **What we measure now:** exit point, running arrow, predicted spot, reach circle; a table of
   time away, distance, circle, closeness and V3 score.
3. **What the partners say:** the on-screen partners within 20 m, with lines to the entry (thick =
   votes for, dashed = against); each candidate's partner clue and centred clue; ON/OFF badges for
   the time gate, the near-tie, agreement and crowd.
4. **Decision:** V3 score + partner term = total for each candidate, V4.4's name, ✓/✗ against the
   truth, and one plain sentence.

◀ back goes one step back; ✕ close (or Esc) or pressing play returns to the normal view.

### Tour mode

Two tours, switched with the buttons at the top of the tour panel:

- **V4.4 in 6 examples** (the default): quick match · the exit point decides (he kept running) ·
  partners help (a near-tie flipped) · the safety gate (Aké vs de Jong) · group entry · still
  fails (long absence). Each starts about 5 s before the entry, plays, and pauses at the re-entry
  with V4.4 selected. Then use "Explain step by step".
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
