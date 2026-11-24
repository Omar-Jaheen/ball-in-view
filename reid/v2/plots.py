"""V1 vs V2 plots (same style as V1). Called from ``python -m reid.v2.evaluate``."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from ..plots import BAD, BLUES, GOOD, INK, INK_2, RANDOM, SURFACE, _short, draw_pitch
from .evaluate import V2Run, acc, truth_away
from .replay import METHODS

COLOR = {
    "random": RANDOM,
    "last_seen": "#2a78d6",
    "v1": "#eb6834",
    "v2": "#1baf7a",
    "fix1": "#eda100",
    "fix2": "#e87ba4",
    "fix3": "#6250d6",
}
NAME = {
    "random": "Random",
    "last_seen": "Last seen",
    "v1": "V1",
    "v2": "V2",
    "fix1": "V1 + fix 1\n(distance first)",
    "fix2": "V1 + fix 2\n(quick match)",
    "fix3": "V1 + fix 3\n(groups)",
}


def _res(run_: V2Run, k: str, mode: str = "independent", setting: str = "a"):
    return run_.logs[(setting, mode, k)].results


def _save(fig, out: Path, name: str, dpi=140) -> Path:
    path = out / name
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def _bar_labels(ax, bars, fmt="{:.1f}"):
    for b in bars:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1, fmt.format(h), ha="center", va="bottom", fontsize=9, color=INK)


# --------------------------------------------------------------------------- 1 headline bars


def plot_headline(run_: V2Run, s: dict, out: Path) -> Path:
    a = s["settings"]["a"]
    methods = ("random", "last_seen", "v1", "v2")
    groups = (("All re-entries", a["all"], a["events"]), (f"Hard re-entries\n(V1's quick match undecided)", a["hard_v1"], a["hard_v1"]["n"]))
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(groups))
    w = 0.2
    for i, k in enumerate(methods):
        vals = [g[1][k]["top1"] for g in groups]
        bars = ax.bar(x + (i - 1.5) * w, vals, w * 0.92, color=COLOR[k], label=NAME[k])
        _bar_labels(ax, bars)
    ax.set_xticks(x, [f"{t}\n(n = {n})" for t, _, n in groups])
    ax.set_ylabel("top-1 accuracy (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper right", ncol=4)
    ax.set_title("V2 vs V1: who is the player coming back into the camera? (team known)")
    fig.tight_layout()
    return _save(fig, out, "1_v1_vs_v2_top1.png")


# --------------------------------------------------------------------------- 2 time away


def plot_time_away(run_: V2Run, out: Path) -> Path:
    edges = [0, 0.5, 1, 2, 3, 5, 10, 20, 30, 60, 1e9]
    names = ["<0.5", "0.5-1", "1-2", "2-3", "3-5", "5-10", "10-20", "20-30", "30-60", ">60"]
    away = {r.event.track: truth_away(r) for r in _res(run_, "v1")}
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(names))
    for k, style in (("random", "--"), ("last_seen", "-"), ("v1", "-"), ("v2", "-")):
        res = _res(run_, k)
        ys = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            g = [r for r in res if lo <= away[r.event.track] < hi]
            ys.append(100 * acc(g, 1) if g else np.nan)
        ax.plot(x, ys, ls=style, lw=2.4 if k == "v2" else 2, marker=None if k == "random" else "o", ms=6, color=COLOR[k], label=NAME[k])
    for xi, (lo, hi) in zip(x, zip(edges[:-1], edges[1:])):
        n = sum(1 for a in away.values() if lo <= a < hi)
        ax.text(xi, 2, f"n={n}", ha="center", fontsize=8, color=INK_2)
    ax.axvspan(7.5, 9.5, color="#f0efec", zorder=0)
    ax.text(8.5, 97, "> 30 s away", ha="center", va="top", fontsize=9, color=INK_2)
    ax.set_xticks(x, names)
    ax.set_xlabel("time away from the camera before re-entering (s)")
    ax.set_ylabel("top-1 accuracy (%)")
    ax.set_ylim(0, 102)
    ax.legend(loc="lower left", ncol=4, bbox_to_anchor=(0, 0.06))
    ax.set_title("Accuracy vs time away (team known)")
    fig.tight_layout()
    return _save(fig, out, "2_accuracy_vs_time_away.png")


# --------------------------------------------------------------------------- 3 ablation


def plot_ablation(s: dict, out: Path) -> Path:
    a = s["settings"]["a"]
    methods = ("v1", "fix1", "fix2", "fix3", "v2")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, (key, title) in zip(axes, (("all", f"All re-entries (n = {a['events']})"), ("hard_v1", f"Hard re-entries (n = {a['hard_v1']['n']})"))):
        vals = [a[key][k]["top1"] for k in methods]
        bars = ax.bar(range(len(methods)), vals, 0.66, color=[COLOR[k] for k in methods])
        base = vals[0]
        for b, v in zip(bars, vals):
            delta = "" if b is bars[0] else f"\n({v - base:+.1f})"
            ax.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.1f}{delta}", ha="center", va="bottom", fontsize=9)
        ls = a[key]["last_seen"]["top1"]
        ax.axhline(ls, color=COLOR["last_seen"], ls="--", lw=1.4)
        ax.text(-0.45, ls + 1, f"last seen {ls:.1f}", ha="left", fontsize=8, color=COLOR["last_seen"])
        ax.set_xticks(range(len(methods)), [NAME[k] for k in methods])
        ax.set_title(title)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("top-1 accuracy (%)")
    fig.suptitle("Which fix gives the gain? Each fix added to V1 on its own (points vs V1 in brackets)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, out, "3_ablation_fixes.png")


# --------------------------------------------------------------------------- 4 tuning


def plot_tuning(run_: V2Run, out: Path) -> Path:
    rows = run_.tuning_rows
    chosen = run_.params.as_dict()
    params = (("speed", "speed (m/s)"), ("w_max", "heatmap weight w_max"), ("t_half", "t_half (s)"), ("a", "radius at zero time, a (m)"))
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2), sharey=True)
    base = run_.validation_baselines
    for ax, (key, label) in zip(axes, params):
        values = sorted({r[key] for r in rows})
        best = [100 * max(r["top1"] for r in rows if r[key] == v) for v in values]
        # the chosen setting with only this one value changed
        others = {k: v for k, v in chosen.items() if k != key}
        line = [100 * next(r["top1"] for r in rows if r[key] == v and all(r[k] == others[k] for k in others)) for v in values]
        ax.plot(values, best, color=COLOR["v2"], lw=2, marker="o", label="V2, best of the other settings")
        ax.plot(values, line, color=COLOR["v2"], lw=1.4, ls=":", marker="s", ms=4, label="V2, other settings as chosen")
        ax.axvline(chosen[key], color=INK_2, lw=1, ls="--")
        ax.axhline(100 * base["last_seen"], color=COLOR["last_seen"], lw=1.2, ls="--", label="last seen")
        ax.axhline(100 * base["v1"], color=COLOR["v1"], lw=1.2, ls="--", label="V1")
        ax.set_xlabel(label)
        ax.set_title(f"chosen {key} = {chosen[key]:g}", fontsize=10)
    axes[0].set_ylabel("validation top-1 (%)")
    axes[0].set_ylim(50, 85)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9)
    fig.suptitle(f"Tuning on validation only ({run_.validation_events} re-entries, {len(rows)} settings tried)", fontweight="bold")
    fig.tight_layout(rect=(0, 0.08, 1, 0.92))
    return _save(fig, out, "4_validation_tuning.png")


# --------------------------------------------------------------------------- 5 confusion


def plot_confusion(run_: V2Run, out: Path) -> Path:
    m = run_.match
    S = m.n_slots
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    for ax, k in zip(axes, ("v1", "v2")):
        res = _res(run_, k)
        mat = np.zeros((S, S))
        for r in res:
            if r.guess is not None:
                mat[r.truth, r.guess] += 1
        rows = mat.sum(axis=1, keepdims=True)
        share = np.divide(mat, rows, out=np.zeros_like(mat), where=rows > 0)
        ax.imshow(share, cmap=BLUES, vmin=0, vmax=1)
        labels = [_short(sl) for sl in m.slots]
        ax.set_xticks(range(S), labels, rotation=90, fontsize=7)
        ax.set_yticks(range(S), labels, fontsize=7)
        ax.grid(False)
        for i in range(S):
            for j in range(S):
                if mat[i, j] > 0:
                    ax.text(j, i, int(mat[i, j]), ha="center", va="center", fontsize=6, color=SURFACE if share[i, j] > 0.5 else INK)
        home = sum(1 for sl in m.slots if sl.team == "home")
        ax.axhline(home - 0.5, color=INK_2, lw=1)
        ax.axvline(home - 0.5, color=INK_2, lw=1)
        ax.set_xlabel("guessed")
        ax.set_ylabel("true player")
        ax.set_title(f"{NAME[k]}, team known, all events: top-1 {100 * acc(res, 1):.1f}%", fontsize=10)
    fig.suptitle("Who gets mistaken for whom, V1 vs V2 (numbers = events; colour = share of that player's events)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, out, "5_confusion_v1_vs_v2.png", dpi=130)


# --------------------------------------------------------------------------- 6 entry map


def plot_entry_map(run_: V2Run, out: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4))
    for ax, k in zip(axes, ("v1", "v2")):
        draw_pitch(ax)
        res = _res(run_, k)
        for decided, marker, size in ((True, "o", 26), (False, "^", 30)):
            for ok, color in ((True, GOOD), (False, BAD)):
                pts = [r.event.entry_xy for r in res if r.decided == decided and r.correct == ok]
                if pts:
                    xy = np.array(pts)
                    ax.scatter(xy[:, 0], xy[:, 1], s=size, marker=marker, c=color, edgecolors=SURFACE, linewidths=0.8, alpha=0.85, zorder=3,
                               label=f"{'right' if ok else 'wrong'}, {'quick match' if decided else 'model'} ({len(pts)})")
        ax.set_title(f"{NAME[k]}: top-1 {100 * acc(res, 1):.1f}%")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=8, handletextpad=0.3)
    fig.suptitle("Every test re-entry at its entry point, team known (green = right, red = wrong)", fontweight="bold")
    fig.text(0.5, 0.005, "Circle = decided by the quick match; triangle = decided by the model. The camera sits below the bottom touchline.", ha="center", color=INK_2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    return _save(fig, out, "6_entry_points_v1_vs_v2.png", dpi=130)


# --------------------------------------------------------------------------- 7 chained


def plot_chained(run_: V2Run, out: Path, window: int = 50) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    t0 = float(run_.match.time_s[run_.split])
    for k in ("last_seen", "v1", "v2"):
        log_ = run_.logs[("a", "chained", k)]
        res = sorted(log_.results, key=lambda r: (r.event.frame, r.event.track))
        ok = np.array([r.correct for r in res], dtype=float)
        tt = np.array([(r.event.t - t0) / 60 for r in res])
        roll = np.convolve(ok, np.ones(window) / window, mode="valid") * 100
        axes[0].plot(tt[window - 1:], roll, color=COLOR[k], lw=2, label=f"{NAME[k]} chained")
        ind = np.array([r.correct for r in sorted(_res(run_, k), key=lambda r: (r.event.frame, r.event.track))], dtype=float)
        axes[0].plot(tt[window - 1:], np.convolve(ind, np.ones(window) / window, mode="valid") * 100, color=COLOR[k], lw=1, ls=":", alpha=0.8)
        nm = np.array(log_.naming, dtype=float)
        smooth = 20  # 20 samples x 30 frames = about 20 s
        wrong = np.convolve(nm[:, 2], np.ones(smooth), mode="valid")
        shown = np.convolve(nm[:, 1], np.ones(smooth), mode="valid")
        axes[1].plot((nm[smooth - 1:, 0] - t0) / 60, 100 * wrong / np.maximum(shown, 1), color=COLOR[k], lw=1.8, label=NAME[k])
    axes[0].set_title(f"Rolling top-1 over the last {window} re-entries\n(solid = chained, dotted = independent)", fontsize=10)
    axes[0].set_ylabel("top-1 accuracy (%)")
    axes[0].set_ylim(0, 100)
    axes[1].set_title("On-screen players with a wrong name (chained, ~20 s smoothing)", fontsize=10)
    axes[1].set_ylabel("% of on-screen players misnamed")
    axes[1].set_ylim(0, 100)
    for ax in axes:
        ax.set_xlabel("minutes into the test part")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9)
    fig.suptitle("Chained mode: the system keeps its own names, so one mistake spreads", fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 0.92))
    return _save(fig, out, "7_chained_over_time.png")


# --------------------------------------------------------------------------- 8 examples


def _examples(run_: V2Run):
    by = {k: {r.event.track: r for r in _res(run_, k)} for k in ("v1", "fix1", "fix2", "fix3", "v2", "last_seen")}
    ctx = run_.ctx
    tracks = [r.event.track for r in _res(run_, "v1")]
    used = set()

    def pick(label, pred):
        for tr in tracks:
            if tr in used:
                continue
            if pred(tr):
                used.add(tr)
                return label, tr
        return None

    def v1_wrong_v2_right(tr):
        return not by["v1"][tr].correct and by["v2"][tr].correct

    def v2_alone(tr):  # V2's answer without the group step
        ev = by["v2"][tr].event
        return METHODS["v2"].rank(ev, ctx)[0][0][0]

    picks = [
        pick("Fix 1: distance first", lambda tr: v1_wrong_v2_right(tr) and by["fix1"][tr].correct and not by["v2"][tr].decided and truth_away(by["v1"][tr]) < 10 and len(by["v1"][tr].event.candidates) >= 4),
        pick("Fix 1: long absence", lambda tr: v1_wrong_v2_right(tr) and by["fix1"][tr].correct and truth_away(by["v1"][tr]) > 30 and not by["last_seen"][tr].correct),
        pick("Fix 2: closest of 2+ quick-match fits", lambda tr: v1_wrong_v2_right(tr) and by["fix2"][tr].correct and by["v2"][tr].decided
             and sum(1 for c in by["v2"][tr].event.candidates if c.time_away(by["v2"][tr].event.t) <= run_.params.T) >= 2),
        pick("Fix 3: group entry", lambda tr: v1_wrong_v2_right(tr) and by["v2"][tr].group_size >= 2 and v2_alone(tr) != by["v2"][tr].truth),
        pick("V2 still wrong: long absence", lambda tr: not by["v2"][tr].correct and truth_away(by["v2"][tr]) > 20 and len(by["v2"][tr].event.candidates) >= 4),
        pick("V2 still wrong: camera held", lambda tr: not by["v2"][tr].correct and by["v2"][tr].event.camera_held and len(by["v2"][tr].event.candidates) >= 3),
    ]
    return [p for p in picks if p is not None], by


def _reason(label: str, r, by, run_: V2Run) -> str:
    m = run_.match
    ev = r.event
    tr = ev.track
    tc = next(c for c in ev.candidates if c.slot == r.truth)
    away, dist = tc.time_away(ev.t), tc.distance(ev.entry_xy)
    v1g = by["v1"][tr].guess
    if label.startswith("Fix 1: distance"):
        gc = next(c for c in ev.candidates if c.slot == v1g)
        return f"V1's heatmap preferred {_short(m.slots[v1g])} (exit {gc.distance(ev.entry_xy):.0f} m away); V2 trusts the {dist:.0f} m exit of {_short(m.slots[r.truth])}, away {away:.0f} s."
    if label.startswith("Fix 1: long"):
        return f"Away {away:.0f} s, exit {dist:.0f} m off: closest exit is wrong, but the heatmap (now a helper) tips it to the truth."
    if label.startswith("Fix 2"):
        return f"2+ players fit the quick match; V1 sent it to the heatmap ({_short(m.slots[v1g])}), V2 takes the closest exit ({dist:.1f} m, {away:.1f} s)."
    if label.startswith("Fix 3"):
        alone = METHODS["v2"].rank(ev, run_.ctx)[0][0][0]
        return f"{r.group_size} teammates entered together; alone V2 would also say {_short(m.slots[alone])}; the joint assignment gives each a different name."
    g = r.guess
    gc = next(c for c in ev.candidates if c.slot == g)
    held = " Camera held." if ev.camera_held else ""
    return (f"Truth: exit {dist:.0f} m off after {away:.0f} s. {_short(m.slots[g])}: exit {gc.distance(ev.entry_xy):.0f} m off after "
            f"{gc.time_away(ev.t):.0f} s, about as reachable, and the heatmap tipped it.{held}")


def plot_examples(run_: V2Run, out: Path) -> Path:
    m = run_.match
    picks, by = _examples(run_)
    model = run_.ctx.models[run_.params.cell]
    rows = math.ceil(len(picks) / 2)
    fig, axes = plt.subplots(rows, 2, figsize=(14, 5 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (label, tr) in zip(axes, picks):
        r = by["v2"][tr]
        ev = r.event
        draw_pitch(ax)
        p = model.prob(r.guess)
        g = model.grid
        ax.imshow(p.T, origin="lower", extent=(-52.5, -52.5 + g.nx * g.cell, -34, -34 + g.ny * g.cell), cmap=BLUES, alpha=0.45, zorder=0)
        if m.camera_triangle is not None:
            ax.add_patch(Polygon(m.camera_triangle[ev.frame], closed=True, fc="#eda100", alpha=0.10, ec="#c98500", lw=1, zorder=1))
        v1g = by["v1"][tr].guess
        for c in ev.candidates:
            if c.exit_xy is None:
                continue
            is_t, is_g, is_v1 = c.slot == r.truth, c.slot == r.guess, c.slot == v1g
            color = GOOD if is_t else (BAD if (is_g or is_v1) else INK_2)
            ax.scatter(*c.exit_xy, s=55 if (is_t or is_g or is_v1) else 22, c=color, marker="s", edgecolors=SURFACE, zorder=4)
            tag = " V2" if is_g else ""
            tag += " V1" if is_v1 else ""
            ax.annotate(f"{m.slots[c.slot].jersey} ({c.time_away(ev.t):.0f}s){tag}", c.exit_xy, xytext=(4, 4), textcoords="offset points", fontsize=7.5, color=color)
            if is_t:
                ax.annotate("", ev.entry_xy, c.exit_xy, arrowprops=dict(arrowstyle="->", color=GOOD, lw=1.4), zorder=3)
        if r.group_size >= 2:  # show the other newcomers of the group
            others = [x for x in by["v2"].values() if x.event.frame == ev.frame and x.event.team == ev.team and x.event.track != tr]
            for o in others:
                ax.scatter(*o.event.entry_xy, s=110, marker="*", c=INK_2, edgecolors=SURFACE, zorder=5)
        ax.scatter(*ev.entry_xy, s=200, marker="*", c=INK, edgecolors=SURFACE, zorder=6)
        v1v = "right" if by["v1"][tr].correct else "wrong"
        v2v = "right" if r.correct else "wrong"
        ax.set_title(f"{label}\nTruth {_short(m.slots[r.truth])}. V1 {v1v} ({_short(m.slots[v1g])}), V2 {v2v} ({_short(m.slots[r.guess])})", fontsize=10)
        ax.text(0, -38.5, _reason(label, r, by, run_), ha="center", va="top", fontsize=8, color=INK_2, wrap=True)
    for ax in axes[len(picks):]:
        ax.axis("off")
    fig.suptitle(
        "Example re-entries (team known). Big star = entry point (small grey stars = teammates entering on the same frame).\n"
        "Squares = candidates' exit points (green = truth, red = a wrong guess), label = shirt (seconds away). Blue = V2's guess's heatmap.",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, out, "8_example_events.png", dpi=115)


def make_all(run_: V2Run, s: dict, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    return [
        plot_headline(run_, s, out),
        plot_time_away(run_, out),
        plot_ablation(s, out),
        plot_tuning(run_, out),
        plot_confusion(run_, out),
        plot_entry_map(run_, out),
        plot_chained(run_, out),
        plot_examples(run_, out),
    ]
