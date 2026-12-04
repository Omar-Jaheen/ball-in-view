"""Plots for the wrong-name detector (reid/plots/detector/)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

from ..plots import INK, INK_2, SURFACE, draw_pitch
from .cache import EVIDENCE, SCORED

COL = {"D1": "#2a78d6", "D2": "#eda100", "D3": "#7b2cbf", "D4": "#c2255c"}
MNAME = {"D1": "D1 does his name fit?", "D2": "D2 swap check", "D3": "D3 whole team", "D4": "D4 be patient"}
CLUE = {"e2": "E2 role over time", "e3": "E3 structural partners", "e4": "E4 departure memory", "e6": "E6 empty slot",
        "e7": "E7 goalkeeper filter", "e8": "E8 movement fingerprint", "e9": "E9 zone partners"}
TEAM_COL = {"home": "#2a78d6", "away": "#eb6834"}


def _save(fig, out: Path, name: str, dpi=140) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    p = out / name
    fig.savefig(p, dpi=dpi)
    plt.close(fig)
    return p


def _nm(m, s):
    parts = m.slots[s].name.split()
    return " ".join(parts[-2:]) if len(parts) >= 2 and parts[-2].lower() in ("de", "van", "der", "den") else parts[-1]


def plot_idea(out):
    fig, ax = plt.subplots(figsize=(13, 4.2), facecolor=SURFACE)
    ax.axis("off")
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 4.2)
    boxes = [(0.2, "1. All names are true", "every player on screen\nhas his real name"),
             (3.4, "2. One wrong name", 'e.g. Blind is shown\nas "Bergwijn"'),
             (6.6, "3. Check every second", '"does his name fit what\nhe did in the last L s?"'),
             (9.8, "4. Caught or not", "flagged (and the right\nname given back), or not")]
    for x, t, s in boxes:
        ax.add_patch(plt.Rectangle((x, 1.2), 2.9, 2.4, fc="#f3f2ef", ec=INK_2, lw=1.5))
        ax.text(x + 1.45, 3.2, t, ha="center", fontsize=12.5, fontweight="bold")
        ax.text(x + 1.45, 2.1, s, ha="center", va="center", fontsize=11)
    for x in (3.1, 6.3, 9.5):
        ax.add_patch(FancyArrowPatch((x, 2.4), (x + 0.3, 2.4), arrowstyle="-|>", mutation_scale=18, color=INK))
    for i, (x, c) in enumerate(((7.0, "#eb6834"), (7.9, "#eb6834"), (8.8, "#eb6834"))):
        ax.scatter(x, 0.6, s=260, c=c, edgecolors="white", zorder=3)
    ax.text(7.9, 0.95, '"Bergwijn"?', ha="center", fontsize=10, color="#d03b3b", fontweight="bold")
    ax.text(10.2, 0.6, "✓ caught at 4 s\n✗ or still wrong after 60 s", fontsize=10.5, va="center")
    ax.text(0.2, 0.6, "A trial: 60 s, a new one every 5 s, 5 random seeds.\nThe detector never changes a name; it only flags and proposes.", fontsize=10.5, va="center")
    return _save(fig, out, "0_what_we_test.png")


def plot_over_time(S, out):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), facecolor=SURFACE, sharey=True)
    for ax, cond, title in ((axes[0], "A_near", "A: two nearby teammates swapped"), (axes[1], "B_near", "B: a nearby off-screen teammate's name given")):
        for meth, x in S["test"].items():
            r = x[cond]
            if r.get("n"):
                ax.plot(range(len(r["curve"])), r["curve"], color=COL[meth], lw=2.5, label=f"{MNAME[meth]} ({r['detected_10s']} % by 10 s)")
        n = next(iter(S["test"].values()))[cond].get("n", 0)
        ax.set_title(f"{title} (n = {n} trials)", fontsize=11.5, loc="left")
        ax.set_xlabel("seconds after the wrong name was put in")
        ax.legend(frameon=True, framealpha=0.95, fontsize=9.5, loc="upper right", bbox_to_anchor=(1.0, 0.75))
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(0, 60)
    axes[0].set_ylabel("% of wrong names detected\n(flag held for 2 checks)")
    fig.suptitle("Test part, each method at its tuned setting (≤ 1 false alarm a minute on validation)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    return _save(fig, out, "1_detected_vs_time.png")


def plot_tradeoff(S, out):
    fig, ax = plt.subplots(figsize=(9.5, 5.5), facecolor=SURFACE)
    for meth, pts in S["test_margin_sweep"].items():
        pts = sorted(pts, key=lambda p: p["fa_per_min"])
        ax.plot([p["fa_per_min"] for p in pts], [p["target"] for p in pts], "-o", color=COL[meth], lw=2, ms=4, label=MNAME[meth])
        for p in pts:
            if p["chosen"]:
                ax.scatter(p["fa_per_min"], p["target"], s=200, facecolors="none", edgecolors=COL[meth], lw=2.5, zorder=5)
    ax.axvline(1.0, color=INK_2, ls="--", lw=1)
    ax.text(1.05, 2, "1 false alarm a minute", fontsize=9, color=INK_2, rotation=90, va="bottom")
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(left=0)
    ax.set_xticks([0, 0.5, 1, 2, 5, 10, 20, 50], ["0", "0.5", "1", "2", "5", "10", "20", "50"])
    ax.set_xlabel("false alarms per minute (whole screen, all names true)")
    ax.set_ylabel("% of wrong names detected within 10 s\n(mean of A/B, nearby/random)")
    ax.set_title("Catches vs false alarms (test part; points = margins; circles = the setting chosen on validation)", fontsize=11, loc="left")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, out, "2_tradeoff_catches_vs_false_alarms.png")


def plot_breakdown(S, out):
    B = S["breakdown_best"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor=SURFACE)
    for ax, key, title in ((axes[0], "distance", "by distance between the two players"), (axes[1], "role_pair", "by role pair")):
        cats = [c for c in B["A"][key] if B["A"][key][c].get("n")]
        cats_b = [c for c in B["B"][key] if B["B"][key][c].get("n")]
        allc = cats + [c for c in cats_b if c not in cats]
        x = np.arange(len(allc))
        for j, (kind, col) in enumerate((("A", "#7b2cbf"), ("B", "#0f8b8d"))):
            vals = [B[kind][key].get(c, {}).get("detected_10s") for c in allc]
            ns = [B[kind][key].get(c, {}).get("n", 0) for c in allc]
            labelled = False
            for xi, v, n in zip(x, vals, ns):
                if v is None:
                    continue
                ax.bar(xi + (j - 0.5) * 0.38, v, width=0.38, color=col, label=None if labelled else f"type {kind}")
                labelled = True
                ax.text(xi + (j - 0.5) * 0.38, v + 1, f"n={n}", ha="center", fontsize=8)
        ax.set_xticks(x, allc, fontsize=9.5)
        ax.set_ylabel("% detected within 10 s")
        ax.set_title(f"{S['best_on_validation']}: {title}", loc="left", fontsize=11.5)
        h, l = ax.get_legend_handles_labels()
        seen = {}
        for hh, ll in zip(h, l):
            seen.setdefault(ll, hh)
        ax.legend(seen.values(), seen.keys(), frameon=False)
        ax.set_ylim(0, max(10, ax.get_ylim()[1]) * 1.1)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, out, "3_detected_by_distance_and_role.png")


def plot_clues(E, best, out):
    rows = [k for k in EVIDENCE if k in E["rows"]]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), facecolor=SURFACE)
    for ax, key, title in ((axes[0], "drop_A_near", "% detected by 10 s, A nearby"), (axes[1], "drop_B_near", "% detected by 10 s, B nearby"),
                           (axes[2], "fa_change", "false alarms a minute\n(+ = more false alarms without it)")):
        y = np.arange(len(rows))[::-1]
        for yy, k in zip(y, rows):
            v = E["rows"][k][key]
            good = v > 0 if key != "fa_change" else v > 0
            ax.barh(yy, v, color="#0f8b8d" if good else "#d03b3b", height=0.6)
            ax.text(v, yy, f" {v:+.1f}" if key != "fa_change" else f" {v:+.2f}", va="center", fontsize=9)
        ax.axvline(0, color=INK_2, lw=1)
        ax.set_yticks(y, [CLUE[k] for k in rows], fontsize=9.5)
        ax.set_title(f"Removed:\n{title}", fontsize=10.5, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"What each clue adds inside {best} (positive = the method is better with it)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    return _save(fig, out, "4_what_each_clue_adds.png")


def examples(out, cfg):
    m, checks = out["m"], out["checks"]
    items = []
    for ex in out["examples"]:
        r = ex["res"]
        if r is None or not r.get("trace"):
            items.append({"title": ex["title"], "found": False})
            continue
        last = r["trace"][-1] if r.get("trace") else None
        k_show = r["detected"] if r["detected"] is not None else (last["k"] if last else 1)
        step = next((s for s in r["trace"] if s["k"] == k_show), last)
        c = checks[r["start"] + step["k"]]
        tc = c.teams[r["team"]]
        P = tc.P[cfg.L]
        w = np.array([dict(cfg.w).get(k, 0.0) for k in SCORED])
        aff_tracks = [tr for tr in step["trs"] if step["cur"][step["trs"].index(tr)] != step["truth"][step["trs"].index(tr)]]
        clues = []
        for tr in aff_tracks:
            i = tc.trs.index(tr)
            wrong, true = step["cur"][i], tc.truth[i]
            contrib = {SCORED[j]: round(float(w[j] * (P[i, true, j] - P[i, wrong, j])), 2) for j in range(len(SCORED)) if w[j]}
            clues.append({"player": _nm(m, tc.names[true]), "shown_as": _nm(m, tc.names[wrong]), "clue_true_minus_wrong": contrib,
                          "proposal": None if step["conf"].get(tr, -1) < 0 else _nm(m, tc.names[step["conf"][tr]])})
        items.append({"title": ex["title"], "found": True, "team": r["team"], "detected_s": r["detected"], "corrected_s": r["corrected"], "left": r["left"],
                      "clock": None, "clues": clues, "_draw": (c, tc, step, aff_tracks)})
    return items


def plot_examples(items, m, view_t0, best, out):
    fig, axes = plt.subplots(1, 3, figsize=(20, 6.4), facecolor=SURFACE)
    for ax, it in zip(axes, items):
        draw_pitch(ax)
        ax.set_xlim(-56, 56)
        ax.set_ylim(-40, 37)
        if not it["found"]:
            ax.set_title(f"{it['title']}\n(no fitting moment found)", loc="left")
            continue
        c, tc, step, aff = it["_draw"]
        for team, t2 in c.teams.items():
            ax.scatter(t2.xy[:, 0], t2.xy[:, 1], s=60, c=TEAM_COL[team], alpha=0.35, edgecolors="white", zorder=3)
        for tr in aff:
            i = tc.trs.index(tr)
            x, y = tc.xy[i]
            ax.scatter(x, y, s=260, c=TEAM_COL[it["team"]], edgecolors="#d03b3b", linewidths=3, zorder=5)
            cl = next(cc for cc in it["clues"] if cc["player"] == _nm(m, tc.names[tc.truth[i]]))
            ax.annotate(f'shown as "{cl["shown_as"]}"\nreally {cl["player"]}', (x, y), xytext=(12, -34 if y > 20 else 12), textcoords="offset points", fontsize=10.5,
                        fontweight="bold", color="#d03b3b")
        status = (f"detected after {it['detected_s']} s" if it["detected_s"] is not None else
                  ("player left the picture before it was caught" if it["left"] else "not detected in 60 s"))
        if it["corrected_s"] is not None:
            status += f", right name given back after {it['corrected_s']} s"
        lines = []
        for cl in it["clues"]:
            fired = ", ".join(f"{k.upper()} {v:+.1f}" for k, v in sorted(cl["clue_true_minus_wrong"].items(), key=lambda kv: -abs(kv[1])) if abs(v) >= 0.05)
            lines.append(f"{cl['player']} (shown as {cl['shown_as']}): {fired or 'no clue fired'}")
        ax.set_title(f"{it['title']}\n{status}", loc="left", fontsize=11.5)
        ax.text(-55, -38.5, "\n".join(lines), fontsize=8.8, va="bottom", color=INK)
    fig.suptitle(f"Worked examples ({best}, Netherlands, test part). Clue values = evidence for the real name minus the shown name (positive = points to the truth).",
                 x=0.01, ha="left", fontsize=11.5)
    fig.tight_layout()
    return _save(fig, out, "5_worked_examples.png")


def make_all(out, S, outdir):
    best = out["best"]
    cfg = out["T"]["chosen"][best]
    paths = [plot_idea(outdir), plot_over_time(S, outdir), plot_tradeoff(S, outdir), plot_breakdown(S, outdir), plot_clues(out["clues"], best, outdir)]
    items = examples(out, cfg)
    paths.append(plot_examples(items, out["m"], 0.0, best, outdir))
    for p in paths:
        print(f"wrote {p}")
    t0 = float(out["m"].time_s[0])
    for it in items:
        if it.get("found"):
            c = it["_draw"][0]
            sec = c.t - t0
            it["clock"] = f"{int(sec // 60)}:{int(sec % 60):02d}"
        it.pop("_draw", None)
    return items
