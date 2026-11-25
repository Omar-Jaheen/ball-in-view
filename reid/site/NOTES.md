# Notes: choices, highlight rules and checks

The site was built while you were away. Where something was unclear, I picked the simplest sensible
option and wrote it down here.

## Choices made

1. **Branch and folder.**
   - The work is on the local branch `zeyad/reid-site`, made from `zeyad/reid-v3`.
   - Everything is in `reid/site/`. Nothing in `app/`, `services/web/` or `tests/` was touched,
     and nothing in V1–V3 changed.
   - `reid/site/.gitignore` keeps `data/` out of git, because it contains licensed PFF positions.
2. **One command:** `python -m reid.site.serve`.
   - It builds the data if it is missing and serves the `reid/` folder, so the page can show the
     existing plots in `reid/plots/` without copying them.
   - It listens on 127.0.0.1 only and opens the browser.
3. **No libraries:** plain HTML, CSS and JS, with canvas for the pitch and SVG for the charts and
   the flow chart. It works offline.
4. **The data is loaded as `.js` files** (`window.SIM = …`), not fetched as JSON, so the pages
   also open straight from disk if the server is not running.
5. **Your name at the top of the page:** "Zeyad Khaled", taken from the git user name. Change it in
   `index.html` if needed.
6. **Layout (changed on request): one scrolling page with two tabs**, Presentation and Simulator.
   - The simulator runs inside the page (an iframe of `sim.html`), so both share the same code.
     Leaving the tab pauses playback.
   - **V1 and V2 are cut to the essentials:** idea, why V1 failed, V2's three fixes in one line
     each, the chained-mode finding, and the headline numbers vs last seen.
   - **V3 keeps its full detail:** both fixes with real examples, the analogy, the heatmap plot,
     the results table, neighbour mix-ups, time away and honest notes.
   - The old V1/V2 plots, examples and the ablation plot were dropped from the page; they are
     still in the reports.
7. **Numbers on the page** are filled in from `reid/results/results.json`, `v2_summary.json` and
   `v3_summary.json` when the page loads (`{{path}}` placeholders in `index.html`). A missing
   number would show as `??`; there are none. A few facts come from elsewhere:
   - The camera-frozen share (42 % of frames) and the share of test re-entries during a frozen
     camera (11.4 %) are computed from the export by `build_data.py`. They match `REPORT.md`.
   - The "0 mismatches" check (250 random + 10 repeated frames, 5,962 player rows) is quoted from
     `docs/export_camera.md`.
   - The half, train and test lengths in minutes are computed from the export's timestamps.
8. **Decisions are never recomputed in the browser.**
   - `build_data.py` calls `reid.v3.evaluate.run()`, which runs V1 and V2 with their own code and
     V3 with V3's code.
   - It then adds an explanation for each candidate (distance, circle, closeness, heatmap value,
     w, score, probability), using the same model functions.
   - It stops with an error if the explanation's winner differs from the real decision. That never
     happens: there are 0 mismatches over 709 events × 3 versions.
9. **Rule labels:**
   - *only candidate* = exactly one candidate.
   - *quick match: one fit* and *quick match: closest of 2+*. V1's rule only fires with exactly one
     fit; with 2+ fits V1 goes to the heatmap.
   - *score* = the model (for V1: the heatmap).
   - *group matching* = the event is in a group of 2+ same-team newcomers and the Hungarian step
     changed this player's own best answer. When the group step keeps his own answer, the label
     shows the rule that produced that answer.
10. **"Normalised probability"** = the candidates' scores shared out so they add up to 100 %. When
    the quick match decides, the real ranking just puts that player first, and the table still
    shows the score-based probabilities for context.
11. **For V1, "closeness" and "w" do not exist.**
    - V1 uses the heatmap alone (w = 1 in the stored data, shown as "–").
    - The V1 "circle" is the quick-match circle (3 m + 8 m/s × t, at most 25 m). It is drawn
      dashed, and only when the player left less than 3 s ago.
12. **"What the system sees":**
    - A player in the camera is labelled with the name the selected version gave him when he
      entered. The red ring means that name was wrong.
    - Scoring is independent (the system is told the truth afterwards). But a stay that started
      with a wrong guess keeps showing the wrong name until he leaves, because that shows best what
      the version decided.
    - Stays that began before the test part show the true name.
13. **Frames:** the test part is at 10 frames per second, plus every event frame and the frame
    before it. The training part is at 5 frames per second, for context only. The file is about
    6 MB.
14. **Heatmaps on the pitch:**
    - 5 m cells, built on frames 0–70 %.
    - For V1/V2 the absolute heatmap; for V3 the relative heatmap (relative in x and y), drawn
      around the team centre at that moment.
    - Only the top 2 candidates are drawn, in violet and orange.
15. **Circles drawn:** by default for the top 3 candidates, plus the truth and the guess. Tick "all
    candidates" to draw every one.
16. **Tour playback:** the tour switches to the "Truth" view so you can watch the player run out
    and back in. You can switch back with the View buttons.
17. **Speeds:** 0.5×, 1×, 2×, 4× and 8× (0.5× added on request).
18. **Look and wording (changed on request):**
    - The page has a dark top band with the five headline numbers.
    - Sections are numbered and sit on alternating backgrounds.
    - Every plot is a full-width framed figure with a title and a "What this means" line. Click a
      plot to see it full screen (Esc closes).
    - All the text was rewritten in plain words: no "top-1", "p-value" or symbols outside the
      formula box, and every term is explained where it first appears.
19. **Bookmarks** are stored in the browser's local storage, only on this laptop. If storage is
    blocked, the page still works but bookmarks are not kept.

## How each highlight was picked (deterministic rules)

All highlights are test re-entries in setting (a), team known. The earliest event that matches the
rule is taken, and an event is never used twice. "Right/wrong" is top-1.

| # | Category | Rule | Event(s) found |
| ---: | --- | --- | --- |
| 1 | Flicker | true player away < 0.5 s, V3 decided by the quick match, all versions right, 3+ candidates | van Dijk, 33:44 |
| 2 | Only one candidate | exactly one candidate | E. Mendy (GK), 34:24 |
| 3 | Quick match, one fit | V3 rule = quick match one fit, away 1–2 s, exit < 5 m from the entry, 3+ candidates, all right | Janssen, 34:37 |
| 4 | Quick match, 2+ fit | V2 rule = closest of 2+ fits, V1 wrong, V2 and V3 right (Aké/Gakpo preferred; none of those matched, so the earliest); **plus** the V2 report's Aké/Gakpo case (see below) | Sabaly, 35:30; Aké, 33:38 |
| 5 | Distance beats the heatmap | V1 wrong via the heatmap, V2 right via the score, V1's guess left > 20 m away, truth < 15 m (Diatta/Cissé preferred: found) | Diatta, 33:49 |
| 6 | Fix A | the REPORT_V3 / plot v3/7 example, found by the same rule as the plot | Gakpo, 37:49 |
| 7 | Fix B | the REPORT_V3 / plot v3/7 example, found by the same rule as the plot | Berghuis, 33:27 |
| 8 | Neighbour pair | V2's guess is the truth's pair partner, V3 right. Pairs tried in order: Sabaly/Koulibaly, Blind/de Jong, Koulibaly/Cissé, Kouyaté/N. Mendy, Gakpo/Dumfries | Koulibaly (V2 said Sabaly), 37:45 |
| 9 | Group entry | group of 3+ same-team newcomers, V1 repeated a name in that group, V2 and V3 right for this player | Dia (group of 6), 34:04 |
| 10 | Long absence | away > 60 s, single entry, 3+ candidates (two events) | Koulibaly, 39:06 (68 s); Sabaly, 40:55 (64 s) |
| 11 | 20–30 s, several in reach | away 20–30 s, V3 wrong, 2+ candidates within their circle, single entry | Gakpo, 34:05 |
| 12 | Frozen camera | camera held, V3 wrong, single entry | Diallo, 33:32 |
| 13 | Everyone wrong | V1, V2, V3 and last seen all wrong, single entry; the longest absence first | Koulibaly (94 s), 41:25 |
| 14 | Last seen wrong, V3 right | last seen wrong, V3 right by the score, single entry, away > 10 s | de Jong, 33:31 |

Every category has at least one real event, so none had to be marked "none found". The tour code
still shows a "none found" note if a category ever comes back empty after a rebuild.

**The Aké/Gakpo case (highlight 4).**

- This is the V2 report's example: Aké left 1.2 m from the entry 1.2 s earlier.
- With V1's 8 m/s quick match, 3 players fit, so V1 asked the heatmap, which said Gakpo.
- With V2's realistic 2 m/s, only Aké still fits. So for V2 and V3 this event is "quick match, one
  fit", not "closest of 2+". The narration says exactly that.
- Because of this, the strict "closest of 2+" rule picked a different event (Sabaly), and the
  Aké case is added as the second event of the category.

## Checks done

1. **The simulator's accuracy equals the reports.** Over the same 709 events, V1 is 56.0, V2 is
   81.2 and V3 is 87.6. `build_data.py` refuses to write the data if these differ from
   `reid/results/*.json`.
2. **The explanations match the real decisions:** 0 mismatches over 709 × 3 (see choice 8).
3. **"V2 wrong but V3 right"** filter: 73 events. This matches the significance count in
   `v3_summary.json`.
4. **Spot checks** (explanation panel vs the reports):

   | Event | Simulator | Report |
   | --- | --- | --- |
   | Gakpo, 37:49 (fix A) | left 3.4 s ago at 3.4 m/s; exit 6.6 m from the entry; predicted point 5.1 m; Dumfries 9.6 m; V2 said Dumfries because the heatmap tipped it | REPORT_V3 §1 |
   | Berghuis, 33:27 (fix B) | away 17 s; entry −3 m along and −23 m across from the team centre; V2 said Janssen; V3 right via the relative heatmap | REPORT_V3 §1 |
   | Diatta, 33:49 | V1 said Cissé, whose exit was 38 m away; Diatta left 4.8 m away, 4.5 s earlier | REPORT_V2 ("5 m, 4 s; Cissé 38 m") |
   | Aké, 33:38 | 1.2 m, 1.2 s; V1 had 3 fits and said Gakpo | REPORT_V2 fix 2 |
   | Janssen, 34:37 | the quick-match circle and distance in the sentence equal the table values | — |

5. **Offline:** there are no external URLs in the site files. Tested in the Chromium-based app
   browser at 1366×768 (laptop), 1600×900 and 1920×1080 (projector). The page uses large fonts
   (21 px body, 44 px headings) and stacks columns on narrow screens.
6. **Every number placeholder was filled**, with no `??` and no console errors.

## Open points

- During a live demo, the tour plays in real time. If the browser tab is in the background, the
  browser slows down its animation, so keep the tab in front.
- The "what the system sees" naming follows independent scoring (choice 12). It is not the chained
  mode from the V2 report.
