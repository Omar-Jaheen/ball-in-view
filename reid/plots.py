"""Plots for the reid v1 report. Called from ``python -m reid.evaluate``."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Polygon, Rectangle  # noqa: E402

from .evaluate import (  # noqa: E402
    AWAY_BUCKETS,
    MAIN_CELL,
    MAIN_T,
    Run,
    accuracy,
    guess,
    is_hard,
    pitch_zone,
    ranking_for,
    time_away,
    triangle_edge,
    truth_candidate,
)

# Reference palette (dataviz skill), light mode.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
SERIES = {"last_seen": "#2a78d6", "heatmap": "#eb6834", "combined": "#1baf7a", "pipe_combined": "#6250d6", "pipe_heatmap": "#e87ba4"}
RANDOM = "#9a9893"
GOOD = "#0ca30c"
BAD = "#d03b3b"
TEAM = {"home": "#2a78d6", "away": "#eb6834"}
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
)
LABELS = {
    "random": "Random",
    "quick": "Quick match only",
    "last_seen": "Last seen",
    "heatmap": "Heatmap",
    "combined": "Combined",
    "pipe_heatmap": "Quick match + heatmap",
    "pipe_combined": "Quick match + combined",
}

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK_2,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "text.color": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
    }
)


def draw_pitch(ax, length=105.0, width=68.0, color="#b9b8b2"):
    L, W = length / 2, width / 2
    kw = dict(color=color, lw=0.8, zorder=1)
    ax.plot([-L, L, L, -L, -L], [-W, -W, W, W, -W], **kw)
    ax.plot([0, 0], [-W, W], **kw)
    ax.add_patch(plt.Circle((0, 0), 9.15, fill=False, **kw))
    for s in (-1, 1):
        ax.add_patch(Rectangle((s * L - (16.5 if s > 0 else 0), -20.16), 16.5, 40.32, fill=False, **kw))
        ax.add_patch(Rectangle((s * L - (5.5 if s > 0 else 0), -9.16), 5.5, 18.32, fill=False, **kw))
    ax.set_xlim(-L - 3, L + 3)
    ax.set_ylim(-W - 3, W + 3)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(False)


def _short(slot) -> str:
    return f"{slot.jersey} {slot.name.split()[-1]}"


# --------------------------------------------------------------------------- 1 heatmaps


def plot_heatmaps(run_: Run, out: Path) -> Path:
    m = run_.match
    model = run_.models[3.0]
    want = [("GK", "goalkeeper"), ("CB", "centre-back"), ("W", "winger"), ("CF", "striker")]
    picks = []
    used = set()
    for code, label in want:
        for s in m.slots:
            pos = s.position
            hit = pos == "GK" if code == "GK" else (pos.endswith("CB") if code == "CB" else (pos in ("LW", "RW") if code == "W" else pos == "CF"))
            if hit and s.slot not in used:
                picks.append((s, label))
                used.add(s.slot)
                break
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))
    for ax, (s, label) in zip(axes.flat, picks):
        draw_pitch(ax)
        p = model.prob(s.slot)
        g = model.grid
        ax.imshow(
            p.T,
            origin="lower",
            extent=(-m.pitch_length / 2, -m.pitch_length / 2 + g.nx * g.cell, -m.pitch_width / 2, -m.pitch_width / 2 + g.ny * g.cell),
            cmap=BLUES,
            interpolation="nearest",
            zorder=0,
        )
        n = int(model.frames_per_slot[s.slot])
        ax.set_title(f"{_short(s)} ({m.slots[s.slot].team}, {s.position}, {label})\n{n:,} in-camera training frames, 3 m cells", fontsize=9.5)
    fig.suptitle("Where the camera saw each player during training (darker = more often)", fontweight="bold")
    fig.text(0.5, 0.01, "In-camera positions only, first 70% of period 1. The camera sits below the bottom touchline.", ha="center", color=INK_2, fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    path = out / "1_heatmaps_4_players.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- 2 entry map


def plot_entry_map(run_: Run, out: Path) -> Path:
    m = run_.match
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4))
    for ax, setting, title in zip(axes, ("a", "b"), ("(a) team known", "(b) team unknown")):
        draw_pitch(ax)
        res = run_.results[setting]
        for decided, marker, size in ((True, "o", 26), (False, "^", 30)):
            for ok, color in ((True, GOOD), (False, BAD)):
                pts = [r.event.entry_xy for r in res if (not is_hard(r)) == decided and (guess(r, "pipe_heatmap") == r.truth) == ok]
                if pts:
                    xy = np.array(pts)
                    ax.scatter(xy[:, 0], xy[:, 1], s=size, marker=marker, c=color, edgecolors=SURFACE, linewidths=0.8, alpha=0.85, zorder=3,
                               label=f"{'right' if ok else 'wrong'}, {'quick match' if decided else 'heatmap model'} ({len(pts)})")
        acc = accuracy(res, "pipe_heatmap", 1)
        ax.set_title(f"{title}: quick match + heatmap, top-1 {100 * acc:.1f}%")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=8, handletextpad=0.3)
    fig.suptitle("Every test re-entry, at the point where the player came back into the camera", fontweight="bold")
    fig.text(0.5, 0.005, "Circle = decided by the quick match; triangle = decided by the heatmap. The camera sits below the bottom touchline.", ha="center", color=INK_2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    path = out / "2_entry_points_map.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- 3 accuracy curves


CURVE_METHODS = ("last_seen", "heatmap", "combined", "pipe_combined")


def plot_accuracy_curves(run_: Run, out: Path) -> list[Path]:
    paths = []
    # vs time away, finer bins (log-spaced)
    edges = [0, 0.5, 1, 2, 3, 5, 10, 20, 30, 60, 1e9]
    names = ["<0.5", "0.5-1", "1-2", "2-3", "3-5", "5-10", "10-20", "20-30", "30-60", ">60"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, setting, title in zip(axes, ("a", "b"), ("(a) team known", "(b) team unknown")):
        res = run_.results[setting]
        away = np.array([time_away(r) for r in res])
        groups = [[r for r, a in zip(res, away) if lo <= a < hi] for lo, hi in zip(edges[:-1], edges[1:])]
        x = np.arange(len(names))
        ax.plot(x, [100 * accuracy(g, "random", 1) if g else np.nan for g in groups], color=RANDOM, lw=1.5, ls="--", label="Random")
        for k in CURVE_METHODS:
            ax.plot(x, [100 * accuracy(g, k, 1) if g else np.nan for g in groups], color=SERIES[k], lw=2, marker="o", ms=5, label=LABELS[k])
        for xi, g in zip(x, groups):
            ax.text(xi, 1, f"n={len(g)}", ha="center", fontsize=7, color=INK_2)
        ax.set_xticks(x, names)
        ax.set_xlabel("time away from the camera (s)")
        ax.set_title(title)
        ax.set_ylim(0, 105)
    axes[0].set_ylabel("top-1 accuracy (%)")
    axes[1].legend(loc="upper right", fontsize=8)
    fig.suptitle("Accuracy vs how long the player was out of the camera", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = out / "3a_accuracy_vs_time_away.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    paths.append(path)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, setting, title in zip(axes, ("a", "b"), ("(a) team known", "(b) team unknown")):
        res = run_.results[setting]
        ns = sorted({len(r.event.candidates) for r in res})
        groups = [[r for r in res if len(r.event.candidates) == n] for n in ns]
        ax.plot(ns, [100 * accuracy(g, "random", 1) for g in groups], color=RANDOM, lw=1.5, ls="--", label="Random")
        for k in CURVE_METHODS:
            ax.plot(ns, [100 * accuracy(g, k, 1) for g in groups], color=SERIES[k], lw=2, marker="o", ms=5, label=LABELS[k])
        for n, g in zip(ns, groups):
            ax.text(n, 1, f"{len(g)}", ha="center", fontsize=7, color=INK_2)
        ax.set_xlabel("number of candidates (players out of the camera); small numbers = events")
        ax.set_title(title)
        ax.set_ylim(0, 105)
    axes[0].set_ylabel("top-1 accuracy (%)")
    axes[1].legend(loc="upper right", fontsize=8)
    fig.suptitle("Accuracy vs number of candidates", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = out / "3b_accuracy_vs_candidates.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    paths.append(path)
    return paths


# --------------------------------------------------------------------------- 4 confusion


def plot_confusion(run_: Run, out: Path) -> Path:
    m = run_.match
    S = m.n_slots
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    for ax, (setting, method, title) in zip(
        axes, (("a", "heatmap", "(a) team known, heatmap, hard events"), ("b", "pipe_heatmap", "(b) team unknown, quick match + heatmap, all events"))
    ):
        res = run_.results[setting]
        if method == "heatmap":
            res = [r for r in res if is_hard(r)]
        mat = np.zeros((S, S))
        for r in res:
            g = guess(r, method)
            if g is not None:
                mat[r.truth, g] += 1
        rows = mat.sum(axis=1, keepdims=True)
        share = np.divide(mat, rows, out=np.zeros_like(mat), where=rows > 0)
        ax.imshow(share, cmap=BLUES, vmin=0, vmax=1)
        labels = [_short(s) for s in m.slots]
        ax.set_xticks(range(S), labels, rotation=90, fontsize=7)
        ax.set_yticks(range(S), labels, fontsize=7)
        ax.grid(False)
        for i in range(S):
            for j in range(S):
                if mat[i, j] > 0:
                    ax.text(j, i, int(mat[i, j]), ha="center", va="center", fontsize=6, color=SURFACE if share[i, j] > 0.5 else INK)
        home = sum(1 for s in m.slots if s.team == "home")
        ax.axhline(home - 0.5, color=INK_2, lw=1)
        ax.axvline(home - 0.5, color=INK_2, lw=1)
        ax.set_xlabel("guessed")
        ax.set_ylabel("true player")
        ax.set_title(title, fontsize=10)
    fig.suptitle("Who gets mistaken for whom (numbers = events; colour = share of that player's events)", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path = out / "4_confusion.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- 5 zones


def plot_zones(run_: Run, out: Path) -> Path:
    tri = run_.match.camera_triangle
    res = run_.results["a"]
    groupings = [
        ("pitch zone", lambda r: pitch_zone(*r.event.entry_xy)),
        ("triangle edge", lambda r: triangle_edge(r.event.entry_xy, tri[r.event.frame])),
        ("camera", lambda r: "held" if r.event.camera_held else "moving"),
    ]
    methods = ("last_seen", "heatmap", "combined", "pipe_combined")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True, gridspec_kw={"width_ratios": [4, 2, 2]})
    for ax, (name, fn) in zip(axes, groupings):
        groups: dict = {}
        for r in res:
            groups.setdefault(fn(r), []).append(r)
        keys = sorted(groups)
        x = np.arange(len(keys))
        w = 0.2
        for i, k in enumerate(methods):
            vals = [100 * accuracy(groups[g], k, 1) for g in keys]
            ax.bar(x + (i - 1.5) * w, vals, w * 0.9, color=SERIES[k], label=LABELS[k])
        ax.set_xticks(x, [f"{g}\n(n={len(groups[g])})" for g in keys])
        ax.set_title(f"by {name}")
        ax.set_ylim(0, 105)
    axes[0].set_ylabel("top-1 accuracy (%)")
    axes[-1].legend(loc="upper right", fontsize=8)
    fig.suptitle("Accuracy by where and how the player came back in, (a) team known", fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    path = out / "5_accuracy_by_zone.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- 6 examples


def _pick_examples(res):
    """Two quick-match events (one right, one wrong) and four model events (two right, two wrong)."""
    used: set[int] = set()

    def first(pred):
        hit = next((r for r in res if r.event.track not in used and pred(r)), None)
        if hit is not None:
            used.add(hit.event.track)
        return hit

    picks = [
        ("quick match right", first(lambda r: not is_hard(r) and guess(r, "pipe_heatmap") == r.truth and len(r.event.candidates) >= 4)),
        ("quick match wrong", first(lambda r: not is_hard(r) and guess(r, "pipe_heatmap") != r.truth)),
        ("heatmap right, long absence", first(lambda r: is_hard(r) and guess(r, "pipe_heatmap") == r.truth and time_away(r) > 30 and len(r.event.candidates) >= 4)),
        ("heatmap wrong, last seen right", first(lambda r: is_hard(r) and guess(r, "pipe_heatmap") != r.truth and guess(r, "last_seen") == r.truth and time_away(r) < 3)),
        ("heatmap wrong, camera held", first(lambda r: is_hard(r) and guess(r, "pipe_heatmap") != r.truth and r.event.camera_held)),
        ("everything wrong", first(lambda r: is_hard(r) and all(guess(r, k) != r.truth for k in ("pipe_heatmap", "last_seen", "combined")) and len(r.event.candidates) >= 4)),
    ]
    return [(label, r) for label, r in picks if r is not None]


def explain(r, m, model) -> str:
    tc = truth_candidate(r)
    away = time_away(r)
    d_truth = tc.distance(r.event.entry_xy)
    g = guess(r, "pipe_heatmap")
    name_t = _short(m.slots[r.truth])
    if not is_hard(r):
        if g == r.truth:
            return f"{name_t} left {away:.1f} s ago {d_truth:.1f} m away; he was the only one who fits."
        return f"Only {_short(m.slots[g])} fit the rule; the true player {name_t} had been away {away:.1f} s / {d_truth:.0f} m (too far)."
    p_t = model.prob_at(r.truth, r.event.entry_xy)
    p_g = model.prob_at(g, r.event.entry_xy)
    near = min(r.event.candidates, key=lambda c: c.distance(r.event.entry_xy))
    if g == r.truth:
        others = [model.prob_at(c.slot, r.event.entry_xy) for c in r.event.candidates if c.slot != r.truth]
        ratio = p_t / max(max(others, default=p_t), 1e-12)
        return f"Away {away:.0f} s, exit {d_truth:.0f} m off, but this cell is his area ({ratio:.1f}x the next candidate)."
    held = " Camera held." if r.event.camera_held else ""
    return (
        f"Guess {_short(m.slots[g])}: heatmap {p_g / max(p_t, 1e-12):.1f}x higher here. "
        f"Truth away {away:.1f} s, exit {d_truth:.1f} m off; nearest exit: {_short(m.slots[near.slot])}.{held}"
    )


def plot_examples(run_: Run, out: Path) -> Path:
    m = run_.match
    res = run_.results["a"]
    model = run_.models[MAIN_CELL]
    picks = _pick_examples(res)
    fig, axes = plt.subplots(3, 2, figsize=(14, 15))
    for ax, (label, r) in zip(axes.flat, picks):
        draw_pitch(ax)
        g = guess(r, "pipe_heatmap")
        p = model.prob(g)
        grid = model.grid
        ax.imshow(p.T, origin="lower", extent=(-52.5, -52.5 + grid.nx * grid.cell, -34, -34 + grid.ny * grid.cell), cmap=BLUES, alpha=0.6, zorder=0)
        if m.camera_triangle is not None:
            ax.add_patch(Polygon(m.camera_triangle[r.event.frame], closed=True, fc="#eda100", alpha=0.10, ec="#c98500", lw=1, zorder=1))
        ranking = dict(ranking_for(r, "heatmap"))
        for c in r.event.candidates:
            if c.exit_xy is None:
                continue
            is_t, is_g = c.slot == r.truth, c.slot == g
            color = GOOD if is_t else (BAD if is_g else INK_2)
            ax.scatter(*c.exit_xy, s=50 if (is_t or is_g) else 22, c=color, marker="s", edgecolors=SURFACE, zorder=4)
            ax.annotate(f"{m.slots[c.slot].jersey} ({c.time_away(r.event.t):.0f}s, p={ranking.get(c.slot, 0):.2f})", c.exit_xy, xytext=(4, 4), textcoords="offset points", fontsize=7, color=color)
            if is_t:
                ax.annotate("", r.event.entry_xy, c.exit_xy, arrowprops=dict(arrowstyle="->", color=GOOD, lw=1.4), zorder=3)
        ax.scatter(*r.event.entry_xy, s=180, marker="*", c=INK, edgecolors=SURFACE, zorder=5)
        verdict = "RIGHT" if g == r.truth else "WRONG"
        ax.set_title(f"{label}: {verdict}. Truth {_short(m.slots[r.truth])}, guess {_short(m.slots[g])}", fontsize=10)
        ax.text(0, -38.5, explain(r, m, model), ha="center", va="top", fontsize=8, color=INK_2, wrap=True)
    for ax in axes.flat[len(picks):]:
        ax.axis("off")
    fig.suptitle(
        "Example re-entries, (a) team known. Star = entry point. Squares = candidates' exit points (green = truth, red = guess),\n"
        "label = shirt (seconds away, heatmap probability). Blue = the guessed player's heatmap; yellow = camera view.",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = out / "6_example_events.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- 7 training data


def plot_training_frames(run_: Run, out: Path) -> Path:
    m = run_.match
    model = run_.models[MAIN_CELL]
    frames = model.frames_per_slot
    split_frames = run_.split
    order = np.argsort(frames)
    fig, ax = plt.subplots(figsize=(10, 6.4))
    y = np.arange(len(order))
    ax.barh(y, [frames[s] for s in order], color=[TEAM[m.slots[s].team] for s in order], height=0.7)
    ax.set_yticks(y, [f"{_short(m.slots[s])} ({m.slots[s].position})" for s in order], fontsize=8)
    for yi, s in zip(y, order):
        ax.text(frames[s] + 300, yi, f"{int(frames[s]):,} ({100 * frames[s] / split_frames:.0f}%)", va="center", fontsize=7, color=INK_2)
    ax.set_xlabel(f"in-camera frames in training (out of {split_frames:,})")
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(color=TEAM["home"], label="Senegal (home)"), Patch(color=TEAM["away"], label="Netherlands (away)")], loc="lower right")
    ax.set_title("How much training data each player has")
    ax.set_xlim(0, frames.max() * 1.18)
    fig.tight_layout()
    path = out / "7_training_frames_per_player.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- 8 edge cases


def plot_time_away_hist(run_: Run, out: Path) -> Path:
    res = run_.results["a"]
    away = np.array([time_away(r) for r in res])
    fig, ax = plt.subplots(figsize=(10, 4))
    bins = np.logspace(math.log10(max(away.min(), 0.02)), math.log10(away.max() + 1), 40)
    ax.hist(away, bins=bins, color=SERIES["last_seen"], edgecolor=SURFACE, linewidth=1)
    ax.set_xscale("log")
    for v, label in ((0.5, "0.5 s (flicker)"), (MAIN_T, f"T = {MAIN_T:g} s"), (30, "30 s")):
        ax.axvline(v, color=INK_2, ls="--", lw=1)
        ax.text(v, ax.get_ylim()[1] * 0.95, " " + label, fontsize=8, color=INK_2, va="top")
    ax.set_xlabel("time away from the camera before re-entering (s, log scale)")
    ax.set_ylabel("test re-entries")
    ax.set_title(f"How long players were out before coming back ({len(res)} test re-entries)")
    fig.tight_layout()
    path = out / "8_time_away_histogram.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def make_all(run_: Run, summary: dict, out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    paths = [plot_heatmaps(run_, out), plot_entry_map(run_, out)]
    paths += plot_accuracy_curves(run_, out)
    paths += [plot_confusion(run_, out), plot_zones(run_, out), plot_examples(run_, out), plot_training_frames(run_, out), plot_time_away_hist(run_, out)]
    return paths
