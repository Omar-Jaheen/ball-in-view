"""Plots for detector v2 (reid/plots/detector2/)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ..plots import INK, INK_2, SURFACE, draw_pitch
from ..detector.detect import CONDS
from .detect2 import EXP

COL = {"D3-old": "#9a9893", "D3-clean": "#2a78d6", "D3 + E10": "#c2255c", "D2 + E10": "#eda100", "E10 alone (D3)": "#7b2cbf", "E10 alone (D2)": "#0f8b8d"}
ORDER = tuple(COL)
CLUE = {"e2": "E2 role over time", "e3": "E3 partners", "e4": "E4 memory", "e6": "E6 empty slot", "e7": "E7 keeper filter",
        "e8": "E8 fingerprint", "e9": "E9 zone partners", "e10": "E10 formation"}
TEST = {"A_near": "A nearby swap", "A_rand": "A random swap", "B_near": "B nearby wrong name", "B_rand": "B random wrong name"}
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


def plot_over_time(S, out):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), facecolor=SURFACE, sharey=True)
    for ax, cond in ((axes[0], "A_near"), (axes[1], "B_near")):
        for name in ORDER:
            r = S["test"][name][cond]
            ax.plot(range(len(r["curve"])), r["curve"], color=COL[name], lw=2.4, label=f"{name} ({r['detected_10s']} % by 10 s)")
        ax.set_title(f"{TEST[cond]} (n = {S['test']['D3-old'][cond]['n']} trials)", loc="left", fontsize=12)
        ax.set_xlabel("seconds after the wrong name was put in")
        ax.set_xlim(0, 60)
        ax.legend(frameon=True, framealpha=0.95, fontsize=9, loc="upper right", bbox_to_anchor=(1.0, 0.8))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("% of wrong names detected\n(flag held for 2 checks)")
    fig.suptitle("Test part, each method at its tuned setting (<= 1 false alarm a minute on validation)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    return _save(fig, out, "1_detected_vs_time.png")


def plot_tradeoff(S, out):
    fig, ax = plt.subplots(figsize=(10, 5.8), facecolor=SURFACE)
    for name in ORDER:
        pts = sorted(S["test_margin_sweep"][name], key=lambda p: p["fa_per_min"])
        ax.plot([p["fa_per_min"] for p in pts], [p["target"] for p in pts], "-o", color=COL[name], lw=2, ms=3.5, label=name)
        for p in pts:
            if p["chosen"]:
                ax.scatter(p["fa_per_min"], p["target"], s=190, facecolors="none", edgecolors=COL[name], lw=2.5, zorder=5)
    ax.axvline(1.0, color=INK_2, ls="--", lw=1)
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlim(left=0)
    ax.set_xticks([0, 0.5, 1, 2, 5, 10, 20, 50], ["0", "0.5", "1", "2", "5", "10", "20", "50"])
    ax.set_xlabel("false alarms per minute (whole screen, all names true)")
    ax.set_ylabel("% of wrong names detected within 10 s\n(mean of the four tests)")
    ax.set_title("Catches vs false alarms (test part; points = margins; circles = chosen on validation)", loc="left", fontsize=11.5)
    ax.legend(frameon=False, fontsize=9.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, out, "2_tradeoff_catches_vs_false_alarms.png")


def plot_alone(S, out):
    A = S["clue_alone_d3"]
    clues = list(A)
    fig, ax = plt.subplots(figsize=(15, 5.6), facecolor=SURFACE)
    x = np.arange(len(clues))
    cols = {"A_near": "#7b2cbf", "A_rand": "#c9b8ee", "B_near": "#0f8b8d", "B_rand": "#9fd6d6"}
    for j, c in enumerate(CONDS):
        vals = [A[k][c]["detected_10s"] for k in clues]
        ax.bar(x + (j - 1.5) * 0.2, vals, width=0.2, color=cols[c], label=TEST[c])
        for xi, v in zip(x, vals):
            if v >= 1:
                ax.text(xi + (j - 1.5) * 0.2, v + 0.8, f"{v:.0f}", ha="center", fontsize=7.5)
    ax.set_xticks(x, [f"{CLUE[k]}\n{A[k]['fa_per_min']:.2f} false alarms/min" for k in clues], fontsize=9)
    ax.set_ylabel("% detected within 10 s")
    ax.set_title("Each clue alone inside D3 (D3-clean's window and margin), on all four tests (test part)", loc="left", fontsize=12)
    ax.legend(frameon=False, ncol=4)
    ax.set_ylim(0, max(10, ax.get_ylim()[1] * 1.12))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, out, "3_each_clue_alone.png")


def plot_distance(S, out):
    B = S["breakdown_best"]
    cats = [c for c in B["A"]["distance"] if B["A"]["distance"][c].get("n")]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), facecolor=SURFACE)
    for ax, key, cats_ in ((axes[0], "distance", cats), (axes[1], "role_pair", list(B["A"]["role_pair"]))):
        x = np.arange(len(cats_))
        for j, (kind, col) in enumerate((("A", "#7b2cbf"), ("B", "#0f8b8d"))):
            vals = [B[kind][key].get(c, {}).get("detected_10s") or 0 for c in cats_]
            ns = [B[kind][key].get(c, {}).get("n", 0) for c in cats_]
            ax.bar(x + (j - 0.5) * 0.38, vals, width=0.38, color=col, label=f"type {kind}")
            for xi, v, n in zip(x, vals, ns):
                ax.text(xi + (j - 0.5) * 0.38, v + 1, f"n={n}", ha="center", fontsize=8)
        ax.set_xticks(x, cats_)
        ax.set_ylabel("% detected within 10 s")
        ax.set_title(f"{S['best_on_validation']}: by {'distance between the two players' if key == 'distance' else 'role pair'}", loc="left")
        ax.legend(frameon=False)
        ax.set_ylim(0, max(10, ax.get_ylim()[1] * 1.1))
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return _save(fig, out, "4_by_distance_and_role.png")


def plot_backline(out_, S, out):
    F, m = out_["F"], out_["m"]
    sl = lambda part: next(s.slot for s in m.slots if part in s.name)  # noqa: E731
    who = [sl("Aké"), sl("van Dijk"), sl("De Ligt")]
    fig, ax = plt.subplots(figsize=(10, 6.5), facecolor=SURFACE)
    # attacking direction = up; the team's left = left of the picture
    pos = {s: (-F.left[s], F.fwd[s]) for s in who}
    for s in who:
        ax.scatter(*pos[s], s=900, c="#eb6834", edgecolors="white", lw=2, zorder=3)
        ax.text(pos[s][0], pos[s][1] - 2.2, _nm(m, s), ha="center", va="top", fontsize=13, fontweight="bold")
    lines = []
    for n_, (i, j) in enumerate(((0, 1), (1, 2), (0, 2)), start=1):
        a, b = who[i], who[j]
        pa, pb = np.array(pos[a]), np.array(pos[b])
        mid = (pa + pb) / 2
        ax.plot(*zip(pa, pb), color=INK_2, lw=1.5, zorder=1)
        ax.text(mid[0], mid[1], str(n_), ha="center", va="center", fontsize=10, fontweight="bold",
                bbox=dict(boxstyle="circle", fc="white", ec=INK_2), zorder=4)
        lines.append(f"{n_}. {_nm(m, a)} left of {_nm(m, b)}: {100 * F.p_left[a, b]:.0f} %;  {_nm(m, a)} ahead of {_nm(m, b)}: "
                     f"{100 * F.p_ahead[a, b]:.0f} %  ({int(F.together[a, b])} frames together)")
    ax.text(0.0, -0.02, "\n".join(lines), transform=ax.transAxes, fontsize=10.5, va="top", ha="left")
    ax.annotate("", (0, max(p[1] for p in pos.values()) + 9), (0, max(p[1] for p in pos.values()) + 3), arrowprops=dict(arrowstyle="-|>", color=INK))
    ax.text(0.5, max(p[1] for p in pos.values()) + 6, "attacking direction", fontsize=10, color=INK)
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    ax.set_xlim(min(xs) - 12, max(xs) + 12)
    ax.set_ylim(min(ys) - 6, max(ys) + 12)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Netherlands back line: usual places (median, relative to the team centre) and how often each order holds\n"
                 "(training, first 60 % of the half; a pair is 'stable' on an axis when the order holds >= 80 % of the time)", loc="left", fontsize=11)
    fig.tight_layout()
    return _save(fig, out, "6_backline_pairwise_order.png")


def plot_examples(out_, cfg_thr, S, out):
    m, checks = out_["m"], out_["checks"]
    items = []
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.6), facecolor=SURFACE)
    exs = out_["examples"]
    # (a) the swap
    ax = axes[0]
    draw_pitch(ax)
    ax.set_xlim(-56, 56)
    ax.set_ylim(-40, 37)
    r = exs[0]["res"]
    if r and r.get("trace"):
        k_show = r["detected"] if r["detected"] is not None else r["trace"][-1]["k"]
        step = next(s for s in r["trace"] if s["k"] == k_show)
        c = checks[r["start"] + step["k"]]
        for team, tc in c.teams.items():
            ax.scatter(tc.xy[:, 0], tc.xy[:, 1], s=55, c=TEAM_COL[team], alpha=0.35, edgecolors="white", zorder=3)
        tc = c.teams[r["team"]]
        for i, tr in enumerate(tc.trs):
            if step["cur"][i] != tc.truth[i]:
                x, y = tc.xy[i]
                ax.scatter(x, y, s=260, c=TEAM_COL[r["team"]], edgecolors="#d03b3b", lw=3, zorder=5)
                ax.annotate(f'shown as "{_nm(m, tc.names[step["cur"][i]])}"\nreally {_nm(m, tc.names[tc.truth[i]])}', (x, y),
                            xytext=(12, -34 if y > 20 else 12), textcoords="offset points", fontsize=10.5, fontweight="bold", color="#d03b3b")
        status = f"detected after {r['detected']} s" if r["detected"] is not None else ("left the picture before it was caught" if r["left"] else "not detected in 60 s")
        if r["corrected"] is not None:
            status += f", right names given back after {r['corrected']} s"
        ax.set_title(f"Aké and van Dijk swapped (D3 + E10)\n{status}", loc="left", fontsize=11.5)
        sec = c.t - float(m.time_s[0])
        items.append({"title": "Aké and van Dijk swapped", "clock": f"{int(sec // 60)}:{int(sec % 60):02d}", "detected_s": r["detected"],
                      "corrected_s": r["corrected"], "left": r["left"], "seconds_watched": len(r["trace"])})
    else:
        ax.set_title("Aké and van Dijk swapped\n(no fitting moment found)", loc="left")
    # (b) a false alarm on two defenders
    ax = axes[1]
    draw_pitch(ax)
    ax.set_xlim(-56, 56)
    ax.set_ylim(-40, 37)
    w = exs[1]["res"]
    if w:
        c = checks[w["check"]]
        tc = c.teams["away"]
        for team, t2 in c.teams.items():
            ax.scatter(t2.xy[:, 0], t2.xy[:, 1], s=55, c=TEAM_COL[team], alpha=0.35, edgecolors="white", zorder=3)
        i = tc.trs.index(w["track"])
        x, y = tc.xy[i]
        ax.scatter(x, y, s=260, c=TEAM_COL["away"], edgecolors="#d03b3b", lw=3, zorder=5)
        ax.annotate(f'{_nm(m, w["truth"])} (correct name)\nflagged: "looks like {_nm(m, w["proposed"])}"', (x, y), xytext=(12, -34 if y > 20 else 12),
                    textcoords="offset points", fontsize=10.5, fontweight="bold", color="#d03b3b")
        if w["proposed"] in [tc.names[t] for t in tc.truth]:
            j = [tc.names[t] for t in tc.truth].index(w["proposed"])
            ax.scatter(*tc.xy[j], s=200, c=TEAM_COL["away"], edgecolors=INK, lw=2, zorder=5)
            ax.annotate(_nm(m, w["proposed"]), tuple(tc.xy[j]), xytext=(10, 10), textcoords="offset points", fontsize=10.5, fontweight="bold")
        sec = c.t - float(m.time_s[0])
        what = "two defenders out of their usual order" if w.get("defenders") else "a player out of his usual order"
        ax.set_title(f"A false alarm by E10 alone ({int(sec // 60)}:{int(sec % 60):02d})\nall names correct, but {what}", loc="left", fontsize=11.5)
        items.append({"title": "False alarm by E10 alone", "defenders": w.get("defenders"), "clock": f"{int(sec // 60)}:{int(sec % 60):02d}", "player": _nm(m, w["truth"]),
                      "looked_like": _nm(m, w["proposed"])})
    else:
        ax.set_title("A false alarm on two defenders\n(none found)", loc="left")
    fig.suptitle("Worked examples (Netherlands, test part). Red ring = the flagged player.", x=0.01, ha="left", fontsize=11.5)
    fig.tight_layout()
    _save(fig, out, "5_worked_examples.png")
    return items


def make_all(out_, S, outdir):
    paths = [plot_over_time(S, outdir), plot_tradeoff(S, outdir), plot_alone(S, outdir), plot_distance(S, outdir), plot_backline(out_, S, outdir)]
    items = plot_examples(out_, None, S, outdir)
    for p in paths + [outdir / "5_worked_examples.png"]:
        print(f"wrote {p}")
    return items
